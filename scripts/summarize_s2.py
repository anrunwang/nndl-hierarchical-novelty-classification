"""Summarise S2 (LP-FT, augmentation x dropout) from the threshold sweep and the runs' results.json.

uv run python scripts/sweep_thresholds.py && uv run python scripts/summarize_s2.py [--markdown]

Per backbone and cell (mean over seeds): closed-set sub-class accuracy on seen-val A/B, threshold-free novel
sub-class AUROC (autoencoder and max-softmax) on A/B, scores at the default thresholds and at the tuned super-class
threshold under each rule (chosen on group A as in src/nndl/tuning.py; the rotation side uses the backbone's S1
LP-FT rotation run, since S2 cells have none), and the per-seed spread of the tuned score A.
Writes outputs/results/s2_summary.csv.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

from nndl import paths

OUT = paths.ROOT / "outputs"


def cell(recipe: str) -> tuple[str, str, int, bool, float]:
    m = re.match(r"(\w+?)_(\w+_vit_b\d+)_lr([\de.-]+)_e(\d+)(_aug)?(?:_do([\d.]+))?$", recipe)
    method, bb, lr, ep, aug, do = m.groups()
    return method, bb, int(ep), bool(aug), float(do or 0), float(lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", action="store_true")
    a = ap.parse_args()
    summ = pd.read_csv(OUT / "results" / "threshold_sweep_summary.csv")
    rows_all = pd.read_csv(OUT / "results" / "threshold_sweep.csv")
    summ = summ[(summ.calib == "oof") & summ.recipe.str.startswith("lpft") & summ.recipe.str.contains("_e20")]
    closed = {}
    for f in (OUT / "runs").glob("lpft_*_e20*_main/results.json"):
        r = json.loads(f.read_text())
        recipe = re.sub(r"_s\d+_", "_", r["name"]).removesuffix("_main")
        closed.setdefault(recipe, []).append((r["main"]["seen_a/closed_sub_acc"], r["main"]["seen_b/closed_sub_acc"]))
    out = []
    for recipe, g in summ.groupby("recipe"):
        method, bb, ep, aug, do, lr = cell(recipe)
        row = {"backbone": bb, "aug": aug, "dropout": do, "epochs": ep, "backbone_lr": lr,
               "n_seeds": int(g.n_seeds.iloc[0])}
        c = np.array(closed.get(recipe, [(np.nan, np.nan)]))
        row["closed_sub_a"], row["closed_sub_b"] = c[:, 0].mean(), c[:, 1].mean()
        d = g.set_index("choice")
        for k in ("auroc_sub_ae_a", "auroc_sub_msp_a", "auroc_sub_ae_b", "auroc_sub_msp_b"):
            row[k] = d.loc["default", k]
        for choice in ("default", "tuned_p_u", "tuned_rate"):
            if choice in d.index:
                r = d.loc[choice]
                row.update({f"{choice}/score_a": r.score_a, f"{choice}/score_b": r.score_b,
                            f"{choice}/hidden_a_super": r.hidden_a_super, f"{choice}/seen_a_sub": r.seen_a_sub,
                            f"{choice}/value": r.super_value, f"{choice}/p_u_sub": r.p_u_sub})
                if choice != "default":
                    per = rows_all[(rows_all.recipe == recipe) & (rows_all.calib == "oof")
                                   & (rows_all.super_rule == r.super_rule) & (rows_all.super_value == r.super_value)
                                   & (rows_all.p_u_sub == r.p_u_sub)]
                    row[f"{choice}/score_a_seed_range"] = per.score_a.max() - per.score_a.min()
        out.append(row)
    df = pd.DataFrame(out).sort_values(["backbone", "aug", "dropout"])
    df.to_csv(OUT / "results" / "s2_summary.csv", index=False)
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(df.round(3).to_string(index=False))
    if a.markdown:
        cols = list(df.columns)
        print("| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|")
        for r in df.round(3).itertuples(index=False):
            print("| " + " | ".join(str(v) for v in r) + " |")


if __name__ == "__main__":
    main()
