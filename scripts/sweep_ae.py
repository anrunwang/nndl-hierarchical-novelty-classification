"""Autoencoder sweeps on saved features: loss weights and architecture. The head is kept; the novelty model is
retrained (main space and the recipe's rotation models) and the threshold sweep of src/nndl/tuning.py is run.

uv run python scripts/sweep_ae.py [--models lpft_clip_vit_b16 lpft_dinov2_vit_b14 probe_dinov2_vit_b14]
    [--variants base other_heavy ...] [--seed 0] [--top 2] [--no-wandb]

Loss-weight variants change (w_match, w_other, w_sibling) at the default architecture; architecture variants change
hidden width, code size and depth at the default weights (0.9, 0.05, 0.05). "base" is the guide's configuration,
retrained through this same code path, and belongs to both sweeps. Defaults in AEConfig are never changed.

--top K (with --seed 1) runs the K best variants of each sweep plus base, ranked on seed-0 rows by the mean of three
threshold-free group-A measures (novel sub-class AUROC on group A, and on the rotation models: held-out super-class
vs seen-val A, held-out super-class vs hidden group A breeds), averaged over the --top-from models. Group B never
enters a choice.

Every (model, variant, seed) gets one W&B run in group ae-sweep with the final autoencoders' epoch curves (ae/ for the
main model, ae_rot<s>/ for each rotation model) and summary metrics. Rows are appended to outputs/results/ae_sweep.csv
under a file lock, so several processes can run at once; finished (model, variant, seed) are skipped.
"""
import argparse
import fcntl
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

from nndl import paths
from nndl.autoencoder import AEConfig
from nndl.backbones import build_backbone
from nndl.classes import load_classes
from nndl.data import read_train_table
from nndl.evaluate import ae_errors, head_probs
from nndl.evt import fit_novelty
from nndl.features import load_or_compute
from nndl.head import LinearHead
from nndl.metrics import auroc
from nndl.seed import run_metadata
from nndl.splits import known_space, load_splits
from nndl.tuning import SETS, RunFeatures, labels, match_stats, rotation_data, summarize, sweep_rows

OUT = paths.ROOT / "outputs"
CSV = OUT / "results" / "ae_sweep.csv"
DEV = "cuda"
# name: (sweeps it belongs to, AEConfig overrides)
VARIANTS = {
    "base": (("loss", "arch"), {}),
    "other_heavy": (("loss",), {"w_match": 0.9, "w_other": 0.09, "w_sibling": 0.01}),
    "other_only": (("loss",), {"w_match": 0.9, "w_other": 0.1, "w_sibling": 0.0}),
    "strong_nm": (("loss",), {"w_match": 0.8, "w_other": 0.1, "w_sibling": 0.1}),
    "sibling_heavy": (("loss",), {"w_match": 0.9, "w_other": 0.01, "w_sibling": 0.09}),
    "h512_c64": (("arch",), {"hidden": 512, "code": 64}),
    "h256_c32": (("arch",), {"hidden": 256, "code": 32}),
    "h256_c128": (("arch",), {"hidden": 256, "code": 128}),
    "h512_c128": (("arch",), {"hidden": 512, "code": 128}),
    "h256_c64_l2": (("arch",), {"hidden": 256, "code": 64, "n_layers": 2}),
}
CHOICE_KEYS = ("auroc_sub_ae_a", "rot_auroc_a", "rot_auroc_hidden_vs_novel_a")
LPFT = ("lpft_clip_vit_b16", "lpft_dinov2_vit_b14")


@contextmanager
def csv_lock():
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV.with_suffix(".lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_csv() -> pd.DataFrame:
    return pd.read_csv(CSV) if CSV.exists() else pd.DataFrame(columns=["model", "variant", "seed"])


def append_rows(rows: list[dict]) -> None:
    with csv_lock():
        old = read_csv()
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(CSV, index=False)


def model_inputs(model, seed, splits, table, sub2super):
    """Main-space feature accessor, test features, head probabilities per set, (rotation, feature accessor) pairs.
    Fine-tuned models use the seed's main run and the seed-0 rotation run (only seed 0 has one); probes use the
    saved seed-0 head and all three rotations on the pretrained features."""
    space = known_space(splits, sub2super, "main")
    s_rot = splits["s1_rotation_super"]
    if model.startswith("probe_"):
        bb = model.removeprefix("probe_")
        cache = load_or_compute(lambda: build_backbone(bb), bb, "pretrained", splits["hash"], DEV)
        hd = torch.load(OUT / "models" / f"probe_{bb}_main_head.pt", weights_only=False)["head"]
        head = LinearHead(hd["mean"].numel(), space.n, hd["mean"], hd["std"])
        head.load_state_dict(hd)
        probs = {n: head_probs(head, cache.of(splits[n]), DEV) for n in SETS}
        return space, cache.of, cache.test, probs, [(s, cache.of) for s in range(3)]
    rdir = OUT / "runs" / f"{model}_lr3e-05_s{seed}_e10_main"
    feats = RunFeatures(rdir)
    z = np.load(rdir / "preds.npz")
    probs = {n: z[f"{n}_p"] for n in SETS}
    rot = RunFeatures(OUT / "runs" / f"{model}_lr3e-05_s0_e10_rotation{s_rot}")
    return space, feats.of, feats.test.float(), probs, [(s_rot, rot.of)]


def separation(nov, train_feats, y, space) -> dict:
    """Match vs non-match gap: out-of-fold medians and AUROCs, and the final model's error on its own training
    images relative to out-of-fold (a ratio well below 1 means it memorises its training set)."""
    st = nov.stats
    m = {f"oof_median_{k}": float(np.median(v)) for k, v in st.items()}
    for lvl in ("super", "sub"):
        a, b = st[f"{lvl}_match"], st[f"{lvl}_nm"]
        m[f"oof_auroc_{lvl}_match_vs_nm"] = auroc(np.r_[a, b], np.r_[np.zeros(len(a)), np.ones(len(b))])
        m[f"oof_gap_{lvl}"] = float(np.median(b) - np.median(a))
        m[f"oof_rel_gap_{lvl}"] = m[f"oof_gap_{lvl}"] / float(np.median(a))
    _, tr_sub = match_stats(ae_errors(nov, train_feats, space.n), y, space)
    m["train_median_sub_match"] = float(np.median(tr_sub))
    m["train_over_oof_sub_match"] = m["train_median_sub_match"] / float(np.median(st["sub_match"]))
    return m


def top_variants(k: int, models) -> list[str]:
    """The k best variants of each sweep on seed-0 rows (group-A threshold-free measures), plus base."""
    df = read_csv()
    df = df[(df.seed == 0) & df.model.isin(models)]
    per = df.groupby(["model", "variant"])[list(CHOICE_KEYS)].first().mean(axis=1).unstack("model").dropna()
    score = per.mean(axis=1)
    picked = ["base"]
    for sweep in ("loss", "arch"):
        names = [v for v in score.sort_values(ascending=False).index if sweep in VARIANTS[v][0]]
        picked += [v for v in names[:k] if v not in picked]
    print("choice score (seed 0, mean over " + ", ".join(models) + "):\n" + score.round(4).to_string(), flush=True)
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(LPFT))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top", type=int, default=0, help="run only the top-k variants of each sweep (plus base)")
    ap.add_argument("--top-from", nargs="+", default=list(LPFT))
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    splits = load_splits(paths.DATA / "splits.json")
    sub2super = load_classes().sub2super
    table = read_train_table()
    variants = top_variants(a.top, a.top_from) if a.top else a.variants
    print(f"variants: {variants}", flush=True)
    for model in a.models:
        space, feats_of, test_feats, probs, rot_feats = model_inputs(model, a.seed, splits, table, sub2super)
        y = space.to_contig(labels(table, splits["train"])[1])
        backbone = model.split("_", 1)[1]
        for v in variants:
            with csv_lock():
                old = read_csv()
            if (model, v, a.seed) in set(zip(old.model, old.variant, old.seed.astype(int))):
                continue
            t0 = time.time()
            sweeps, over = VARIANTS[v]
            cfg = AEConfig(seed=a.seed, **over)
            desc = {"hidden": cfg.hidden, "code": cfg.code, "n_layers": cfg.n_layers, "w_match": cfg.w_match,
                    "w_other": cfg.w_other, "w_sibling": cfg.w_sibling}
            run = None
            if not a.no_wandb:
                from nndl.tracking import epoch_logger, start_run
                name = f"ae_{model}_{v}_s{a.seed}"
                run = start_run(name, "ae-sweep",
                                {**run_metadata(a.seed, splits["hash"]), "model": model, "backbone": backbone,
                                 "variant": v, "sweeps": list(sweeps), "seed": a.seed, **desc,
                                 "epochs_stage1": cfg.epochs_stage1, "epochs_stage2": cfg.epochs_stage2},
                                [backbone, model.split("_")[0], v, f"hidden{cfg.hidden}", f"code{cfg.code}",
                                 f"n_layers{cfg.n_layers}", f"w{cfg.w_match:g}/{cfg.w_other:g}/{cfg.w_sibling:g}",
                                 *sweeps],
                                id=name.replace(".", "p"), resume="allow")
            train_feats = feats_of(splits["train"])
            nov = fit_novelty(train_feats.to(DEV), y, space, cfg,
                              on_epoch_end=epoch_logger(run, "ae/") if run else None)
            sets = {n: (probs[n], ae_errors(nov, feats_of(splits[n]), space.n), *labels(table, splits[n]))
                    for n in SETS}
            rots, rot_logs = [], {}
            for s, rof in rot_feats:
                rspace = known_space(splits, sub2super, f"rotation:{s}")
                rfiles = splits["rotation"][str(s)]["train"]
                rnov = fit_novelty(rof(rfiles).to(DEV), rspace.to_contig(labels(table, rfiles)[1]), rspace, cfg,
                                   on_epoch_end=epoch_logger(run, f"ae_rot{s}/") if run else None)
                rots.append(rotation_data(rnov, rspace, rof, splits, s, table))
                rot_logs.update({f"ae_rot{s}/{k}": val for k, val in rnov.fit_log.items()})
            sep = separation(nov, train_feats, y, space)
            rows = [{"model": model, "variant": v, "seed": a.seed, "sweeps": "+".join(sweeps), **desc, **sep, **r}
                    for r in sweep_rows(space, sets, nov, rots, ae_errors(nov, test_feats, space.n), calibs=("oof",))]
            minutes = (time.time() - t0) / 60
            if run is not None:
                one = pd.DataFrame(rows)
                summ = summarize(one, ["model"]).set_index("choice")
                flat = {k: rows[0][k] for k in rows[0] if k.startswith(("auroc_", "rot_auroc", "oof_", "train_"))}
                for choice in ("default", "tuned_sub", "tuned_p_u", "tuned_rate"):
                    if choice in summ.index:
                        r = summ.loc[choice]
                        flat.update({f"{choice}/{k}": r[k] for k in
                                     ("score_a", "score_b", "super_value", "p_u_sub", "test_novel_super_share",
                                      "hidden_a_super", "rot_detection") if k in r})
                        flat[f"{choice}/super_rule"] = r.super_rule
                        flat[f"{choice}/tau0"] = float(one[(one.super_rule == r.super_rule)
                                                           & (one.super_value == r.super_value)].tau0.iloc[0])
                run.summary.update({**flat, **{f"ae/{k}": val for k, val in nov.fit_log.items()}, **rot_logs,
                                    "minutes": minutes})
                run.finish()
            append_rows(rows)
            print(f"{model} {v} seed {a.seed}: {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
