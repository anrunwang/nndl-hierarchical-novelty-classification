"""Reconstruction errors of seen and unseen super-classes and sub-classes, on training and evaluation images.

uv run python scripts/recon_errors.py [--recipe lpft_dinov2_vit_b14_lr3e-05_e20_aug_do0.75_cj1_gs0.1] [--p-u-super 0.001]

For one recipe's saved models, the error of an image is its minimum autoencoder L1 error over all known classes
(the score tau0 thresholds). Groups:
  72-class models (main space, seeds pooled per model):
    training, seen classes: in-sample (final autoencoder on its own training images) and out-of-fold (the 5-fold
      errors the EVT tails are fitted to); evaluation: seen-val A+B (seen sub-classes), hidden A+B (unseen
      sub-classes of seen super-classes), test images.
  Rotation models (one super-class held out entirely): training in-sample / out-of-fold; evaluation: seen-val,
    unseen breeds of the two seen super-classes, the unseen super-class (all its images), test images.
  87-class final model: training in-sample / out-of-fold; evaluation: the known-class holdout, test images.
Unseen classes have no training images by construction. Errors live in each model's own standardised feature
space, so compare within a model; the ratio column divides each median by the same model's seen-evaluation median.
Percentiles are computed per model, then averaged over the models of a kind (2 seeds, 3 rotations).
Writes outputs/results/recon_errors.csv (copy to results/ for the report).
"""
import argparse

import numpy as np
import pandas as pd
import torch

from nndl import paths
from nndl.classes import load_classes
from nndl.data import read_train_table
from nndl.evaluate import ae_errors
from nndl.evt import load_novelty, with_thresholds
from nndl.splits import known_space, load_splits
from nndl.tuning import RunFeatures

OUT = paths.ROOT / "outputs"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
Q = (10, 25, 50, 75, 90)


def groups_for(rdir, space, files_train, eval_sets: dict, tau_p_u: float) -> list[dict]:
    """Per-group min errors for one saved model: training (in-sample, out-of-fold) and each evaluation set."""
    nov = load_novelty(rdir / "novelty.pt", space, DEV)
    feats = RunFeatures(rdir)
    tau0 = with_thresholds(nov, space, p_u_super=tau_p_u).tau0
    err = {("training", "seen classes, in-sample"): ae_errors(nov, feats.of(files_train), space.n).min(1),
           ("training", "seen classes, out-of-fold"): np.asarray(nov.stats["super_match"])}
    for name, files in eval_sets.items():
        err[("evaluation", name)] = ae_errors(nov, feats.of(files), space.n).min(1)
    err[("evaluation", "test images")] = np.load(rdir / "test_preds.npz")["err"].min(1)
    return [{"data": d, "group": g, "n": len(e), **{f"p{q}": float(np.percentile(e, q)) for q in Q},
             "above_tau0": float(np.mean(e > tau0)), "tau0": float(tau0)} for (d, g), e in err.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="lpft_dinov2_vit_b14_lr3e-05_e20_aug_do0.75_cj1_gs0.1")
    ap.add_argument("--p-u-super", type=float, default=0.001, help="prior for the tau0 column (the recipe's tuned)")
    a = ap.parse_args()
    splits = load_splits(paths.DATA / "splits.json")
    sub2super = load_classes().sub2super
    table = read_train_table()
    head, tail = a.recipe.split("_e", 1)  # run names put the seed before the epochs
    run = lambda seed, space: OUT / "runs" / f"{head}_s{seed}_e{tail}_{space}"
    rows = []

    main_space = known_space(splits, sub2super, "main")
    for seed in (0, 1):
        sets = {"seen sub-classes (seen-val A+B)": splits["seen_val_a"] + splits["seen_val_b"],
                "unseen sub-classes of seen super-classes (hidden A+B)": splits["hidden_a"] + splits["hidden_b"]}
        rows += [{"model": "72-class (2 seeds)", **r}
                 for r in groups_for(run(seed, "main"), main_space, splits["train"], sets, a.p_u_super)]

    for s in range(3):
        rot = splits["rotation"][str(s)]
        hid = [f for f in splits["hidden_a"] + splits["hidden_b"] if table.loc[f, "superclass_index"] != s]
        sets = {"seen sub-classes (seen-val)": rot["seen"],
                "unseen sub-classes of seen super-classes": hid,
                "unseen super-class (all its images)": rot["novel"]}
        rows += [{"model": "rotation (3 held-out super-classes)", **r}
                 for r in groups_for(run(0, f"rotation{s}"), known_space(splits, sub2super, f"rotation:{s}"),
                                     rot["train"], sets, a.p_u_super)]

    sets = {"seen sub-classes (holdout)": splits["final_holdout"]}
    rows += [{"model": "87-class final", **r}
             for r in groups_for(run(0, "final"), known_space(splits, sub2super, "final"), splits["final_train"],
                                 sets, a.p_u_super)]

    df = pd.DataFrame(rows)
    keys = ["model", "data", "group"]
    out = df.groupby(keys, sort=False).mean(numeric_only=True).reset_index()
    out["n_models"] = df.groupby(keys, sort=False).size().to_numpy()
    seen = out[out.group.str.startswith("seen sub-classes (")].set_index("model").p50
    out["median_over_seen_eval"] = out.p50 / out.model.map(seen)
    out.insert(0, "recipe", a.recipe)
    out["p_u_super"] = a.p_u_super
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "results" / "recon_errors.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(out.drop(columns=["recipe"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
