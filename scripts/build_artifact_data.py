"""Build the data behind the results page's baseline and leaderboard sections from tracked files only.

Reads results/baselines_summary.csv, results/baselines_per_breed.csv, results/baselines_sweep.csv,
results/submissions/msp_baseline_test_predictions.json and data/subclass_mapping.csv, and writes
results/artifact/baseline_data.json (embedded in the page as the "bl" key of its data block).
Leaderboard numbers are copied from the leaderboard (REPORT.md §5.11); they are not computed here.

Usage: uv run python scripts/build_artifact_data.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "artifact" / "baseline_data.json"

METHODS = {"msp_quantile": "Max-softmax (baseline)", "ae_quantile": "C2AE, baseline's quantile thresholds",
           "ae_evt_tuned": "C2AE + EVT, tuned priors (ours, submitted)", "ae_evt_guide": "C2AE + EVT, guide priors"}
COLS = ["Superclass", "Seen superclass", "Unseen superclass", "Subclass", "Seen subclass", "Unseen subclass"]

# Leaderboard (percent), from the leaderboard screenshots; the course row is from the competition PDF.
LEADERBOARD = [
    {"name": "model 1", "label": "First submission: C2AE + EVT, no colour aug, p_u 0.002 / 0.3",
     "csv": "final_test_predictions.csv", "submitted": "Dec 13 12:15 ET",
     "v": [90.29, 88.13, 95.76, 91.99, 77.49, 95.91], "holdout_sub": 86.3},
    {"name": "model 2", "label": "Current submission: C2AE + EVT, colour aug, p_u 0.001 / 0.4",
     "csv": "final_cj_test_predictions.csv", "submitted": "Dec 14 15:57 ET",
     "v": [91.98, 90.62, 95.41, 91.59, 74.25, 96.27], "holdout_sub": 83.7},
    {"name": "baseline", "label": "Max-softmax on model 2's network, λ 16 / α_sub 0.2",
     "csv": "msp_baseline_test_predictions.csv", "submitted": "Dec 15 22:02 ET",
     "v": [90.89, 89.40, 94.65, 90.16, 69.29, 95.80], "holdout_sub": 80.2},
]
COURSE = {"name": "course CLIP/B-32", "label": "Course baseline CLIP/B-32 (competition PDF)",
          "v": [80.42, 99.14, 32.91, None, 60.75, 0.24]}  # overall sub acc printed as "1310"

# Grid history for the max-softmax baseline (choices on A; the B numbers of the earlier grids were seen).
GRID = [
    ["α ∈ {0.2 … 0.005, 0} (capped at the seen-val A max)", "α 0 (edge) / sub 0.2 (edge)", "0.865 / 0.864",
     "α 0 (edge) / sub 0.1", "0.869 / 0.834"],
    ["+ λ ∈ {0.25 … 4}, sub α up to 0.5", "λ 4 (edge) / sub 0.2", "0.899 / 0.906", "λ 0.5 / sub 0.1", "0.915 / 0.914"],
    ["+ λ ∈ {8 … 128}, 0.75 (final)", "λ 16 / sub 0.2", "0.906 / 0.914", "λ 0.75 / sub 0.1", "0.924 / 0.927"],
]


def r3(x):
    return None if pd.isna(x) else round(float(x), 6)


def main():
    s = pd.read_csv(RES / "baselines_summary.csv").set_index("method")
    keep = ["score_a", "score_b", "score_b_ci_lo", "score_b_ci_hi", "delta_b_vs_ref", "delta_b_ci_lo", "delta_b_ci_hi",
            "score_a_s0", "score_a_s1", "score_b_s0", "score_b_s1", "seen_super_b", "seen_sub_b", "hidden_super_b",
            "hidden_sub_novel_b", "false_novel_sub_b", "rot_detection", "rot_hidden_called_novel_super",
            "auroc_sub_a", "auroc_sub_b", "rot_auroc", "bal_super_a", "alpha_super", "alpha_sub", "p_u_super",
            "p_u_sub"]
    summary = [{"id": m, "name": n, **{k: r3(s.loc[m, k]) for k in keep}} for m, n in METHODS.items()]

    names = pd.read_csv(ROOT / "data" / "subclass_mapping.csv").set_index("index")["class"]
    b = pd.read_csv(RES / "baselines_per_breed.csv")
    breeds = []
    for sub, g in b.groupby("subclass", sort=False):
        g = g.set_index("method")
        breeds.append({"breed": names[sub].split(",")[0], "subclass": int(sub),
                       "superclass": ("bird", "dog", "reptile")[int(g.superclass.iloc[0])], "n": int(g.n.iloc[0]),
                       "super_acc": [r3(g.loc[m, "super_acc"]) for m in METHODS],
                       "sub_novel": [r3(g.loc[m, "sub_novel"]) for m in METHODS]})

    # Balanced super-class accuracy on A against the super threshold setting (it does not depend on alpha_sub).
    w = pd.read_csv(RES / "baselines_sweep.csv")
    w = w[w.alpha_sub == w.alpha_sub.iloc[0]].groupby(["method", "alpha_super"]).bal_super_a.mean().unstack(0)
    label = lambda a: f"λ {-a:g}" if a < 0 else ("max" if a == 0 else f"α {a:g}")
    curve = {"x": [label(a) for a in w.index], "alpha": [float(a) for a in w.index],
             "msp_quantile": [r3(v) for v in w["msp_quantile"]], "ae_quantile": [r3(v) for v in w["ae_quantile"]]}

    sub = json.loads((RES / "submissions" / "msp_baseline_test_predictions.json").read_text())
    data = {"methods": list(METHODS.values()), "summary": summary, "breeds": breeds, "curve": curve, "grid": GRID,
            "leaderboard": {"cols": COLS, "entries": LEADERBOARD, "course": COURSE},
            "submission": {k: sub[k] for k in ("alpha_super", "alpha_sub", "tau0", "tau_sub", "holdout_all",
                                               "holdout_not_used_for_thresholds", "test_novel_super_share",
                                               "test_novel_sub_share", "agreement_with_current_submission")}}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
