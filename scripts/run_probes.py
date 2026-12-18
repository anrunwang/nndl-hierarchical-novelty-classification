"""S1 linear probes on cached features, with one autoencoder per backbone, and cached-feature rotations.

For each backbone: cache pretrained features; fit the novelty model (5-fold OOF + EVT) on the 72-class
training features once (it does not depend on the head); train probes for weight decay x seed; pick
the weight decay by selection score A; then for each rotation train a 48-class probe and its own
novelty model on that rotation's training images only.

uv run python scripts/run_probes.py [--backbones sup_vit_b16 clip_vit_b16 dinov2_vit_b14] [--no-wandb]
"""
import argparse
import json
import time

import numpy as np
import torch

from nndl import paths
from nndl.autoencoder import AEConfig
from nndl.backbones import BACKBONE_SPECS, build_backbone
from nndl.classes import load_classes
from nndl.data import read_train_table
from nndl.evaluate import evaluate_main, evaluate_rotation, predict
from nndl.evt import NoveltyModel, fit_novelty, with_thresholds
from nndl.features import load_or_compute
from nndl.head import feature_stats
from nndl.seed import run_metadata, set_seed
from nndl.splits import known_space, load_splits
from nndl.tracking import history_logger
from nndl.train_classifier import ProbeConfig, train_probe

OUT = paths.ROOT / "outputs"
WDS = (1e-4, 1e-3, 1e-2)
SEEDS = (0, 1, 2)


def save_novelty(nov: NoveltyModel, path) -> None:
    """Autoencoder weights, standardisation, thresholds and OOF statistics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"enc": nov.enc.state_dict(), "dec": nov.dec.state_dict(), "mean": nov.mean.cpu(),
                "std": nov.std.cpu(), "tau0": nov.tau0, "tau_sub": nov.tau_sub, "stats": nov.stats,
                "y": nov.y, "p_u_super": nov.p_u_super, "p_u_sub": nov.p_u_sub, "frac": nov.frac}, path)


def log_run(use_wandb: bool, name: str, group: str, config: dict, metrics: dict, tags: list[str],
            nov: NoveltyModel | None = None, ae_history=None) -> None:
    """One W&B run with summary metrics. The novelty model is fitted before any run opens (it is shared by every
    probe of a backbone), so its recorded epoch curves are replayed here under ae/ and its last-epoch fold losses
    go in the summary."""
    if not use_wandb:
        return
    from nndl.tracking import start_run
    run = start_run(name, group, config, tags)
    if ae_history is not None:
        ae_history.replay(run, "ae/")
    run.summary.update({**metrics, **({f"ae/{k}": v for k, v in nov.fit_log.items()} if nov is not None else {})})
    run.finish()


def labels(table, files, space):
    return space.to_contig(table.loc[files, "subclass_index"].to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONE_SPECS))
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    set_seed(0)
    splits = load_splits(paths.DATA / "splits.json")
    sub2super = load_classes().sub2super
    table = read_train_table()
    meta = run_metadata(0, splits["hash"])
    results_path = OUT / "results" / "probes.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    for bb in args.backbones:
        t0 = time.time()
        cache = load_or_compute(lambda: build_backbone(bb), bb, "pretrained", splits["hash"], dev)
        space = known_space(splits, sub2super, "main")
        tr = cache.of(splits["train"]).to(dev)
        y = labels(table, splits["train"], space)
        mean, std = feature_stats(tr, np.arange(len(tr)))
        ae_hist = history_logger()
        nov = fit_novelty(tr, y, space, AEConfig(seed=0), p_u_super=0.28, p_u_sub=0.5, on_epoch_end=ae_hist)
        save_novelty(nov, OUT / "models" / f"probe_{bb}_main_novelty.pt")
        print(f"{bb}: novelty model in {time.time() - t0:.0f}s, tau0 {nov.tau0:.4f}", flush=True)

        runs = {}
        for wd in WDS:
            for seed in SEEDS:
                head = train_probe(tr, torch.as_tensor(y, device=dev), space.n,
                                   ProbeConfig(weight_decay=wd, seed=seed), mean, std)
                m, _ = evaluate_main(head, nov, cache, splits, space, table, dev)
                runs[(wd, seed)] = (head, m)
                cfg = {**meta, "backbone": bb, "method": "probe", "weight_decay": wd, "seed": seed,
                       "space": "main", "p_u_super": 0.28, "p_u_sub": 0.5}
                log_run(not args.no_wandb, f"probe_{bb}_wd{wd:g}_s{seed}", "probe", cfg, m,
                        [bb, "probe", f"seed{seed}"], nov, ae_hist)
                print(f"  wd {wd:g} seed {seed}: score_a {m['score_a']:.4f} score_b {m['score_b']:.4f} "
                      f"seen_a closed sub {m['seen_a/closed_sub_acc']:.3f} auroc_sub_ae_a {m['auroc_sub_ae_a']:.3f}",
                      flush=True)
        mean_score = {wd: float(np.mean([runs[(wd, s)][1]["score_a"] for s in SEEDS])) for wd in WDS}
        # The rule flags many seen images as novel-sub, so heads differ by an image or two and the
        # selection score often ties; break ties (within 1e-3) by closed-set sub accuracy on seen-val A.
        closed = {wd: float(np.mean([runs[(wd, s)][1]["seen_a/closed_sub_acc"] for s in SEEDS])) for wd in WDS}
        top = max(mean_score.values())
        best_wd = max((wd for wd in WDS if mean_score[wd] >= top - 1e-3), key=lambda wd: closed[wd])
        best = {k: [runs[(best_wd, s)][1][k] for s in SEEDS] for k in runs[(best_wd, 0)][1]}
        summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in best.items()}

        # Variants of the threshold settings on the best probe (seed 0): p_u_super 0.5, tail fractions.
        variants = {}
        head0 = runs[(best_wd, 0)][0]
        for tag, kw in {"p_u_super=0.5": {"p_u_super": 0.5}, "frac=0.05": {"frac": 0.05},
                        "frac=0.2": {"frac": 0.2}}.items():
            variants[tag], _ = evaluate_main(head0, with_thresholds(nov, space, **kw), cache, splits, space,
                                             table, dev)
        torch.save({"head": head0.state_dict(), "wd": best_wd}, OUT / "models" / f"probe_{bb}_main_head.pt")
        te = predict(head0, nov, cache.test, space, dev)
        np.savez_compressed(OUT / "models" / f"probe_{bb}_main_test.npz", p=te["p"], err=te["err"])

        # Rotations: each super-class held out, with its own probe and novelty model.
        rotation = {}
        for s in range(3):
            rspace = known_space(splits, sub2super, f"rotation:{s}")
            rfiles = splits["rotation"][str(s)]["train"]
            rtr = cache.of(rfiles).to(dev)
            ry = labels(table, rfiles, rspace)
            rmean, rstd = feature_stats(rtr, np.arange(len(rtr)))
            rae_hist = history_logger()
            rnov = fit_novelty(rtr, ry, rspace, AEConfig(seed=0), p_u_super=0.28, p_u_sub=0.5, on_epoch_end=rae_hist)
            save_novelty(rnov, OUT / "models" / f"probe_{bb}_rot{s}_novelty.pt")
            per_pu = {}
            for p_u in (0.28, 0.5):
                nov_pu = with_thresholds(rnov, rspace, p_u_super=p_u)
                ms = []
                for seed in SEEDS:
                    rhead = train_probe(rtr, torch.as_tensor(ry, device=dev), rspace.n,
                                        ProbeConfig(weight_decay=best_wd, seed=seed), rmean, rstd)
                    ms.append(evaluate_rotation(rhead, nov_pu, cache, splits, s, rspace, table, dev))
                per_pu[str(p_u)] = {k: {"mean": float(np.mean([m[k] for m in ms])),
                                        "std": float(np.std([m[k] for m in ms]))} for k in ms[0]}
                cfg = {**meta, "backbone": bb, "method": "probe", "weight_decay": best_wd,
                       "space": f"rotation:{s}", "p_u_super": p_u}
                log_run(not args.no_wandb, f"probe_{bb}_rot{s}_pu{p_u}", "rotation-probe", cfg,
                        {k: v["mean"] for k, v in per_pu[str(p_u)].items()}, [bb, "probe", f"rot{s}"], rnov, rae_hist)
            rotation[str(s)] = per_pu
            r = per_pu["0.28"]
            print(f"  rotation {s}: auroc AE {r['auroc']['mean']:.3f} MSP {r['auroc_msp']['mean']:.3f} "
                  f"detect {r['detection_rate']['mean']:.3f} false-novel {r['false_novel_rate']['mean']:.3f}",
                  flush=True)

        results[bb] = {"best_wd": best_wd, "mean_score_a_by_wd": {str(k): v for k, v in mean_score.items()},
                       "mean_closed_sub_a_by_wd": {str(k): v for k, v in closed.items()},
                       "selected_by": "score_a, ties within 1e-3 broken by seen_a/closed_sub_acc",
                       "runs": {f"wd{wd:g}_s{sd}": m for (wd, sd), (_, m) in runs.items()},
                       "main": summary, "variants_seed0": variants, "rotation": rotation,
                       "minutes": (time.time() - t0) / 60, **meta}
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(results, indent=1))
        print(f"{bb}: best wd {best_wd:g}, done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
