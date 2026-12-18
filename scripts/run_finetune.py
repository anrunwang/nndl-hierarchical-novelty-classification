"""One fine-tuning run (full FT or LP-FT), then features, autoencoder, thresholds and evaluation.

uv run python scripts/run_finetune.py --backbone sup_vit_b16 --method full --seed 0 [--backbone-lr 3e-5]
    [--aug [--jitter 1] [--gray 0.1]] [--dropout 0.5] [--epochs 10] [--space main|rotation:<s>|final]
    [--group s1-ft] [--resume]

The run directory outputs/runs/<name>/ holds last.pt (per-epoch checkpoint, for --resume), model.pt,
novelty.pt, results.json, and the logits/errors of every evaluated set. A finished run is skipped.
"""
import argparse
import json
import time

import numpy as np
import torch

from nndl import paths
from nndl.autoencoder import AEConfig
from nndl.backbones import build_backbone
from nndl.classes import NOVEL_SUB, NOVEL_SUPER, load_classes
from nndl.data import ImageSet, build_transform, make_loader, read_train_table
from nndl.evaluate import evaluate_main, evaluate_rotation, predict
from nndl.evt import fit_novelty, with_thresholds
from nndl.features import FeatureCache, compute_features, load_or_compute, test_files, train_files
from nndl.head import feature_stats
from nndl.seed import run_metadata, set_seed
from nndl.splits import known_space, load_splits
from nndl.submission import check_csv, write_csv
from nndl.train_classifier import (FinetuneConfig, ProbeConfig, finetune_model, lp_ft_model,
                                   train_finetune, train_probe)

OUT = paths.ROOT / "outputs"


def run_name(a) -> str:
    parts = [a.method, a.backbone, f"lr{a.backbone_lr:g}", f"s{a.seed}", f"e{a.epochs}"]
    if a.aug:
        parts.append("aug")
    if a.dropout:
        parts.append(f"do{a.dropout:g}")
    if a.jitter:
        parts.append(f"cj{a.jitter:g}")
    if a.gray:
        parts.append(f"gs{a.gray:g}")
    parts.append(a.space.replace(":", ""))
    return "_".join(parts)


def probe_wd(backbone: str) -> float:
    """Linear-probe weight decay chosen by run_probes.py, or the default 1e-3."""
    path = OUT / "results" / "probes.json"
    if path.exists():
        r = json.loads(path.read_text())
        if backbone in r:
            return float(r[backbone]["best_wd"])
    return 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--method", choices=["full", "lpft"], required=True)
    ap.add_argument("--backbone-lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--jitter", type=float, default=0.0,
                    help="colour jitter strength k (needs --aug): brightness 0.4k, saturation 0.7k, hue 0.015k")
    ap.add_argument("--gray", type=float, default=0.0, help="random greyscale probability (needs --aug)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--space", default="main")
    ap.add_argument("--group", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--grad-checkpointing", action="store_true", help="recompute activations in the backward pass")
    ap.add_argument("--p-u-super", type=float, default=None,
                    help="final space: super-class prior for the submission CSV, tuned on the main-space model")
    ap.add_argument("--p-u-sub", type=float, default=None, help="final space: sub-class prior for the submission CSV")
    ap.add_argument("--limit", type=int, default=0, help="debug: train on the first N images of each class")
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    name = run_name(a) + (f"_limit{a.limit}" if a.limit else "")
    rdir = OUT / "runs" / name
    if (rdir / "results.json").exists():
        print(f"{name}: already finished, skipping")
        return
    rdir.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    splits = load_splits(paths.DATA / "splits.json")
    sub2super = load_classes().sub2super
    table = read_train_table()
    space = known_space(splits, sub2super, a.space)
    if a.space == "main":
        files = splits["train"]
    elif a.space == "final":
        files = splits["final_train"]
    else:
        files = splits["rotation"][a.space.split(":")[1]]["train"]
    if a.limit:
        subs = table.loc[files, "subclass_index"].to_numpy()
        files = [f for c in np.unique(subs) for f in np.asarray(files)[subs == c][:a.limit].tolist()]
    y = space.to_contig(table.loc[files, "subclass_index"].to_numpy())

    # Head start: standardisation from the pretrained backbone's features on this run's training images.
    pre = load_or_compute(lambda: build_backbone(a.backbone), a.backbone, "pretrained", splits["hash"], dev)
    ptr = pre.of(files).to(dev)
    mean, std = feature_stats(ptr, np.arange(len(ptr)))
    cfg = FinetuneConfig(backbone_lr=a.backbone_lr, epochs=a.epochs, dropout=a.dropout, seed=a.seed,
                         head_lr_mult=10.0 if a.method == "full" else 1.0)
    extra = {}
    if a.method == "full":
        model = finetune_model(build_backbone(a.backbone), space.n, mean.cpu(), std.cpu(), a.dropout, a.seed)
    else:
        wd = probe_wd(a.backbone)
        probe = train_probe(ptr, torch.as_tensor(y, device=dev), space.n,
                            ProbeConfig(weight_decay=wd, seed=a.seed), mean, std).cpu()
        model = lp_ft_model(build_backbone(a.backbone), probe, a.dropout)
        extra["probe_weight_decay"] = wd
    if a.grad_checkpointing:  # same updates, less activation memory (for ViT-L at the shared batch size)
        model.backbone.set_grad_checkpointing(True)
    config = {**run_metadata(a.seed, splits["hash"]), **vars(a), **cfg.__dict__, **extra,
              "n_train": len(files), "n_classes": space.n}

    run = None
    if not a.no_wandb:
        from nndl.tracking import start_run
        group = a.group or f"s1-{a.method}"
        run = start_run(name, group, config, [a.backbone, a.method, f"seed{a.seed}", a.space],
                        id=name.replace(".", "p")[:120], resume="allow")

    # Closed-set seen-val accuracy per epoch, for monitoring only (the last epoch is always used).
    val_files = splits["seen_val_a"] + splits["seen_val_b"] if a.space != "final" else splits["final_holdout"]
    val_files = [f for f in val_files if table.loc[f, "subclass_index"] in set(space.known_subs)]
    val_y = space.to_contig(table.loc[val_files, "subclass_index"].to_numpy())
    val_loader = make_loader(ImageSet(val_files, paths.TRAIN_DIR, build_transform(a.backbone, False), table),
                             256, shuffle=False, seed=0, num_workers=a.workers)

    @torch.no_grad()
    def val_acc(m):
        m.eval()
        preds = []
        for x, _, _, _ in val_loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                preds.append(m(x.to(dev)).argmax(1).cpu())
        m.train()
        return float((torch.cat(preds).numpy() == val_y).mean())

    t0 = time.time()

    def on_epoch_end(epoch, stats):
        stats = {**stats, "val_closed_sub_acc": val_acc(model), "epoch": epoch,
                 "minutes": (time.time() - t0) / 60}
        print(f"{name} epoch {epoch}: " + " ".join(f"{k} {v:.4g}" for k, v in stats.items()), flush=True)
        if run is not None:
            run.log(stats, step=epoch)

    ds = ImageSet(files, paths.TRAIN_DIR, build_transform(a.backbone, a.aug, a.jitter, a.gray), table)
    loader = make_loader(ds, a.batch_size, shuffle=True, seed=a.seed, num_workers=a.workers)
    train_finetune(model, loader, space, cfg, dev, ckpt_path=rdir / "last.pt", resume=a.resume,
                   on_epoch_end=on_epoch_end)
    torch.save(model.state_dict(), rdir / "model.pt")
    train_minutes = (time.time() - t0) / 60

    # Features from the fine-tuned backbone, then a fresh autoencoder and thresholds on them.
    tr_f, te_f = compute_features(model.backbone, a.backbone, dev)
    cache = FeatureCache(tr_f, train_files(), te_f, test_files(),
                         {"backbone": a.backbone, "ckpt": name, "transform": "eval", "splits_hash": splits["hash"]})
    torch.save({"train": tr_f.half(), "test": te_f.half()}, rdir / "features_fp16.pt")
    head = model.head.cpu()
    ftr = cache.of(files).to(dev)
    ae_cb = None
    if run is not None:
        from nndl.tracking import epoch_logger
        ae_cb = epoch_logger(run, "ae/")  # own step axis (ae/step), after the fine-tuning epochs
    nov = fit_novelty(ftr, y, space, AEConfig(seed=a.seed), p_u_super=0.28, p_u_sub=0.5, on_epoch_end=ae_cb)
    torch.save({"enc": nov.enc.state_dict(), "dec": nov.dec.state_dict(), "mean": nov.mean.cpu(),
                "std": nov.std.cpu(), "tau0": nov.tau0, "tau_sub": nov.tau_sub, "stats": nov.stats,
                "y": nov.y}, rdir / "novelty.pt")

    results = {"name": name, "config": config, "train_minutes": train_minutes}
    if a.space == "main":
        results["main"], out = evaluate_main(head, nov, cache, splits, space, table, dev)
        results["main_p_u_super=0.5"], _ = evaluate_main(head, with_thresholds(nov, space, p_u_super=0.5),
                                                         cache, splits, space, table, dev)
        np.savez_compressed(rdir / "preds.npz", **{f"{k}_{f}": v[f] for k, v in out.items() for f in ("p", "err")})
    elif a.space.startswith("rotation"):
        s = int(a.space.split(":")[1])
        results["rotation"] = {str(p_u): evaluate_rotation(head, with_thresholds(nov, space, p_u_super=p_u), cache,
                                                           splits, s, space, table, dev) for p_u in (0.28, 0.5)}
    else:
        hold = splits["final_holdout"]
        o = predict(head, nov, cache.of(hold), space, dev)
        true_sup = table.loc[hold, "superclass_index"].to_numpy()
        true_sub = table.loc[hold, "subclass_index"].to_numpy()
        results["final_holdout"] = {"super_acc": float(np.mean(o["pred_sup"] == true_sup)),
                                    "sub_acc": float(np.mean(o["pred_sub"] == true_sub)),
                                    "false_novel_super": float(np.mean(o["pred_sup"] == NOVEL_SUPER)),
                                    "false_novel_sub": float(np.mean(o["pred_sub"] == NOVEL_SUB))}
        priors = [(0.28, 0.5, f"pu{0.28}"), (0.5, 0.5, f"pu{0.5}")]  # the guide's two, for reference
        if a.p_u_super is not None:  # the prior tuned on the recipe's main-space model (group A + rotations)
            sub = a.p_u_sub if a.p_u_sub is not None else 0.5
            priors.append((a.p_u_super, sub, f"tuned_pu{a.p_u_super:g}_sub{sub:g}"))
        for p_sup, p_sub, tag in priors:
            nv = with_thresholds(nov, space, p_u_super=p_sup, p_u_sub=p_sub)
            o = predict(head, nv, cache.of(hold), space, dev)
            te = predict(head, nv, cache.test, space, dev)
            csv = OUT / "submissions" / f"{name}_{tag}.csv"
            csv.parent.mkdir(parents=True, exist_ok=True)
            write_csv(cache.test_files, te["pred_sup"], te["pred_sub"], csv)
            # Holdout images are all known classes: the false-novel rates are the cost of each prior on known data.
            results[f"test_{tag}"] = {"csv": str(csv), "check": check_csv(csv, sub2super),
                                      "p_u_super": p_sup, "p_u_sub": p_sub, "tau0": float(nv.tau0),
                                      "holdout_super_acc": float(np.mean(o["pred_sup"] == true_sup)),
                                      "holdout_sub_acc": float(np.mean(o["pred_sub"] == true_sub)),
                                      "holdout_false_novel_super": float(np.mean(o["pred_sup"] == NOVEL_SUPER)),
                                      "holdout_false_novel_sub": float(np.mean(o["pred_sub"] == NOVEL_SUB)),
                                      "novel_super_share": float(np.mean(te["pred_sup"] == NOVEL_SUPER)),
                                      "novel_sub_share": float(np.mean(te["pred_sub"] == NOVEL_SUB))}
    te = predict(head, nov, cache.test, space, dev)
    np.savez_compressed(rdir / "test_preds.npz", p=te["p"], err=te["err"])
    results["total_minutes"] = (time.time() - t0) / 60
    (rdir / "results.json").write_text(json.dumps(results, indent=1, default=str))
    if run is not None:
        flat = {}
        for k, v in results.items():
            if isinstance(v, dict) and k != "config":
                for kk, vv in v.items():
                    if isinstance(vv, (int, float)):
                        flat[f"{k}/{kk}"] = vv
                    elif isinstance(vv, dict):
                        flat.update({f"{k}/{kk}/{x}": y for x, y in vv.items() if isinstance(y, (int, float))})
        run.summary.update({**flat, **{f"ae/{k}": v for k, v in nov.fit_log.items()}, "train_minutes": train_minutes})
        run.finish()
    print(f"{name}: done in {results['total_minutes']:.1f} min")


if __name__ == "__main__":
    main()
