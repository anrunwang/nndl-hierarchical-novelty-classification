"""Threshold sweep on every saved model: priors p_u_super and p_u_sub, and a held-out refit of the match tails.

uv run python scripts/sweep_thresholds.py [--glob '*_main'] [--tag colour] [--no-probes]

Nothing is retrained: heads, autoencoders and out-of-fold statistics are loaded, only tau0 and tau_sub change.
The calibrations, metrics and choice rules are described in src/nndl/tuning.py.
Writes outputs/results/threshold_sweep[_<tag>].csv and threshold_sweep[_<tag>]_summary.csv; a tag keeps a sweep over
a subset of runs from overwriting the full table.
"""
import argparse
import re

import numpy as np
import pandas as pd
import torch

from nndl import paths
from nndl.backbones import BACKBONE_SPECS, build_backbone
from nndl.classes import load_classes
from nndl.data import read_train_table
from nndl.evaluate import ae_errors, head_probs
from nndl.evt import load_novelty
from nndl.features import load_or_compute
from nndl.head import LinearHead
from nndl.splits import known_space, load_splits
from nndl.tuning import SETS, RunFeatures, labels, rotation_data, summarize, sweep_rows

OUT = paths.ROOT / "outputs"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def probe_models(splits, table, sub2super):
    """(recipe, seed, space, main sets, novelty, rotations, test errors) for each backbone's saved probe."""
    for bb in BACKBONE_SPECS:
        if not (OUT / "models" / f"probe_{bb}_main_novelty.pt").exists():
            continue
        space = known_space(splits, sub2super, "main")
        cache = load_or_compute(lambda: build_backbone(bb), bb, "pretrained", splits["hash"], DEV)
        nov = load_novelty(OUT / "models" / f"probe_{bb}_main_novelty.pt", space, DEV)
        hd = torch.load(OUT / "models" / f"probe_{bb}_main_head.pt", weights_only=False)["head"]
        head = LinearHead(hd["mean"].numel(), space.n, hd["mean"], hd["std"])
        head.load_state_dict(hd)
        sets = {}
        for name in SETS:
            f = cache.of(splits[name])
            sets[name] = (head_probs(head, f, DEV), ae_errors(nov, f, space.n), *labels(table, splits[name]))
        rots = []
        for s in range(3):
            rspace = known_space(splits, sub2super, f"rotation:{s}")
            rnov = load_novelty(OUT / "models" / f"probe_{bb}_rot{s}_novelty.pt", rspace, DEV)
            rots.append(rotation_data(rnov, rspace, cache.of, splits, s, table))
        test_err = np.load(OUT / "models" / f"probe_{bb}_main_test.npz")["err"]
        yield f"probe_{bb}", 0, space, sets, nov, rots, test_err, "probe rotations 0-2"


def finetuned_models(splits, table, sub2super, glob="*_main"):
    """The same for every finished main-space fine-tuning run, with its recipe's seed-0 rotation run."""
    space = known_space(splits, sub2super, "main")
    rot_cache = {}
    s_rot = splits["s1_rotation_super"]
    for rdir in sorted((OUT / "runs").glob(glob)):
        if not rdir.name.endswith("_main"):
            continue
        if not (rdir / "results.json").exists():
            continue
        name = rdir.name
        seed = int(re.search(r"_s(\d+)_", name).group(1))
        recipe = re.sub(r"_s\d+_", "_", name).removesuffix("_main")
        nov = load_novelty(rdir / "novelty.pt", space, DEV)
        z = np.load(rdir / "preds.npz")
        sets = {n: (z[f"{n}_p"], z[f"{n}_err"], *labels(table, splits[n])) for n in SETS}
        # The final recipe has fine-tuned runs for all three rotations (the guide); use every one that exists.
        own = [re.sub(r"_s\d+_", "_s0_", name).replace("_main", f"_rotation{s}") for s in range(3)]
        own = [r for r in own if (OUT / "runs" / r / "results.json").exists()]
        rname = re.sub(r"_s\d+_", "_s0_", name).replace("_main", f"_rotation{s_rot}")
        if len(own) > 1:
            rname = "+".join(own)
        elif not (OUT / "runs" / rname / "results.json").exists():
            # S2 recipes have no rotation run of their own: use the S1 (10-epoch, no aug/dropout) rotation run
            # of the same method and backbone for the detection side of bal_super.
            rname = re.sub(r"_e\d+.*$", f"_e10_rotation{s_rot}", re.sub(r"_s\d+_", "_s0_", name))
            if not (OUT / "runs" / rname / "results.json").exists():
                # LR variants: S1 has rotation runs only at the default backbone LR 3e-5; use that one.
                rname = re.sub(r"_lr[^_]+_", "_lr3e-05_", rname)
        if rname not in rot_cache:
            rot_cache[rname] = []
            for part in rname.split("+"):
                rd = OUT / "runs" / part
                if (rd / "results.json").exists():
                    s = int(re.search(r"_rotation(\d)$", part).group(1))
                    rspace = known_space(splits, sub2super, f"rotation:{s}")
                    rnov = load_novelty(rd / "novelty.pt", rspace, DEV)
                    rot_cache[rname].append(rotation_data(rnov, rspace, RunFeatures(rd).of, splits, s, table))
        yield recipe, seed, space, sets, nov, rot_cache[rname], np.load(rdir / "test_preds.npz")["err"], rname


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="*_main", help="run folders under outputs/runs to include")
    ap.add_argument("--tag", default="", help="suffix for the output CSVs")
    ap.add_argument("--no-probes", action="store_true")
    a = ap.parse_args()
    suffix = f"_{a.tag}" if a.tag else ""
    splits = load_splits(paths.DATA / "splits.json")
    sub2super = load_classes().sub2super
    table = read_train_table()
    rows = []
    gens = [lambda *x: finetuned_models(*x, glob=a.glob)] + ([] if a.no_probes else [probe_models])
    for gen in gens[::-1]:
        for recipe, seed, space, sets, nov, rots, test_err, rot_src in gen(splits, table, sub2super):
            rows += [{"recipe": recipe, "seed": seed, "rotation_source": rot_src, **r}
                     for r in sweep_rows(space, sets, nov, rots, test_err)]
            print(f"{recipe} seed {seed}: done", flush=True)
    df = pd.DataFrame(rows)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "results" / f"threshold_sweep{suffix}.csv", index=False)
    summ = summarize(df, ["recipe"])
    summ.to_csv(OUT / "results" / f"threshold_sweep{suffix}_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 200):
        print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
