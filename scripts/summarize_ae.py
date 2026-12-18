"""Summarise the autoencoder sweeps (outputs/results/ae_sweep.csv): one row per model, variant and seed set.

uv run python scripts/summarize_ae.py [--markdown]

Threshold-free measures first (the basis for choosing; group A only), then the separation of match and non-match
errors, then selection scores at the default thresholds and at the tuned super-class threshold under each rule
(chosen as in src/nndl/tuning.py), and the share of test images called novel super-class.
Writes outputs/results/ae_sweep_summary.csv.
"""
import argparse

import pandas as pd

from nndl import paths
from nndl.tuning import summarize

OUT = paths.ROOT / "outputs"
FREE = ["auroc_sub_ae_a", "auroc_sub_msp_a", "auroc_sub_gap_a", "rot_auroc_a", "rot_auroc_hidden_vs_novel_a",
        "auroc_sub_ae_b", "auroc_sub_gap_b", "rot_auroc", "rot_auroc_hidden_vs_novel"]
SEP = ["oof_median_sub_match", "oof_median_sub_nm", "oof_rel_gap_sub", "oof_auroc_sub_match_vs_nm",
       "oof_rel_gap_super", "oof_auroc_super_match_vs_nm", "train_over_oof_sub_match"]
DESC = ["sweeps", "hidden", "code", "n_layers", "w_match", "w_other", "w_sibling"]


def table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, variant), g in df.groupby(["model", "variant"], sort=False):
        seeds = sorted(g.seed.unique())
        first = g.groupby("seed").first(numeric_only=True)
        row = {"model": model, "variant": variant, "seeds": ",".join(map(str, seeds)),
               **{k: g[k].iloc[0] for k in DESC}, **first[FREE + SEP].mean().to_dict()}
        summ = summarize(g.assign(recipe=model), ["recipe"]).set_index("choice")
        for choice in ("default", "tuned_p_u", "tuned_rate"):
            if choice in summ.index:
                r = summ.loc[choice]
                row.update({f"{choice}/score_a": r.score_a, f"{choice}/score_b": r.score_b,
                            f"{choice}/value": r.super_value, f"{choice}/p_u_sub": r.p_u_sub,
                            f"{choice}/test_share": r.test_novel_super_share})
        rows.append(row)
    out = pd.DataFrame(rows)
    out["choice_score_a"] = out[["auroc_sub_ae_a", "rot_auroc_a", "rot_auroc_hidden_vs_novel_a"]].mean(axis=1)
    return out


def md(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(OUT / "results" / "ae_sweep.csv")
    out = pd.concat([table(df[df.seed == 0]).assign(seed_set="0"), table(df).assign(seed_set="all")])
    out = out[(out.seed_set == "0") | (out.seeds.str.contains(","))]
    out.to_csv(OUT / "results" / "ae_sweep_summary.csv", index=False)
    with pd.option_context("display.width", 300, "display.max_columns", 60, "display.max_rows", 200):
        cols = ["model", "variant", "seeds", "choice_score_a", "auroc_sub_ae_a", "auroc_sub_gap_a", "rot_auroc_a",
                "rot_auroc_hidden_vs_novel_a", "oof_rel_gap_sub", "oof_auroc_sub_match_vs_nm",
                "train_over_oof_sub_match", "default/score_a", "tuned_p_u/score_a", "tuned_rate/score_a",
                "tuned_rate/score_b", "tuned_rate/test_share"]
        print(out[cols].round(3).to_string(index=False))
    if a.markdown:
        print(md(out.round(3)))


if __name__ == "__main__":
    main()
