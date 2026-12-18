"""Leaderboard CSV for the max-softmax baseline, on the 87-class final model of the final recipe.

uv run python scripts/baseline_submission.py

The model, head and two-level rule are those of the current submission (lpft_..._cj1_gs0.1_final); only the novelty
score is max-softmax instead of the C2AE. The threshold settings carry over from the 72-class choice in
results/baselines_summary.csv (alpha_super / alpha_sub of the msp_quantile row, chosen on group A + rotations), as the
EVT priors carry over for the C2AE: tau0 and tau_sub are recomputed as quantiles of this model's own max-softmax
scores on seen-val A, the same reference set as in the choice. Seen-val A is in the final holdout, so the model never
trained on it. Holdout numbers are given on the full 630-image holdout and on the part not used to set thresholds.
"""
import json
import shutil

import numpy as np
import pandas as pd
import torch

from nndl import paths
from nndl.baselines import decide_scores, head_labels, msp_novelty, quantile_taus
from nndl.classes import NOVEL_SUB, NOVEL_SUPER, load_classes
from nndl.data import read_train_table
from nndl.head import load_head
from nndl.evaluate import head_probs
from nndl.splits import known_space, load_splits
from nndl.submission import check_csv, write_csv
from nndl.tuning import RunFeatures, labels

RUN = paths.ROOT / "outputs" / "runs" / "lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.1_final"
OUT_CSV = paths.ROOT / "outputs" / "submissions" / "msp_baseline_test_predictions.csv"
TRACKED = paths.ROOT / "results" / "submissions"
CURRENT = TRACKED / "final_cj_test_predictions.csv"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    splits = load_splits(paths.DATA / "splits.json")
    sub2super = load_classes().sub2super
    table = read_train_table()
    space = known_space(splits, sub2super, "final")
    assert set(splits["seen_val_a"]) <= set(splits["final_holdout"])
    assert not set(splits["seen_val_a"]) & set(splits["final_train"])

    summ = pd.read_csv(paths.ROOT / "results" / "baselines_summary.csv").set_index("method").loc["msp_quantile"]
    a_sup, a_sub = float(summ.alpha_super), float(summ.alpha_sub)

    head = load_head(RUN, space.n)
    feats = RunFeatures(RUN)
    p_test = np.load(RUN / "test_preds.npz")["p"]
    gap = float(np.abs(head_probs(head, feats.test, DEV) - p_test).max())
    assert gap < 5e-3, f"head softmax on saved test features differs from test_preds.npz by {gap}"

    p_ref = head_probs(head, feats.of(splits["seen_val_a"]), DEV)
    e_sup, e_sub = msp_novelty(p_ref, space)
    tau0, tau_sub = quantile_taus(e_sup, e_sub, head_labels(p_ref, space)[0], a_sup, a_sub)

    sup, sub = decide_scores(p_test, *msp_novelty(p_test, space), space, tau0, tau_sub)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_csv(feats.test_files, sup, sub, OUT_CSV)
    errors = check_csv(OUT_CSV, sub2super)
    assert not errors, errors
    TRACKED.mkdir(parents=True, exist_ok=True)
    shutil.copy(OUT_CSV, TRACKED / OUT_CSV.name)

    def holdout(files):
        p = head_probs(head, feats.of(files), DEV)
        ps, pb = decide_scores(p, *msp_novelty(p, space), space, tau0, tau_sub)
        ts, tb = labels(table, files)
        return {"n": len(files), "super_acc": float(np.mean(ps == ts)), "sub_acc": float(np.mean(pb == tb)),
                "false_novel_super": float(np.mean(ps == NOVEL_SUPER)), "false_novel_sub": float(np.mean(pb == NOVEL_SUB))}

    a_set = set(splits["seen_val_a"])
    cur = pd.read_csv(CURRENT).set_index("image")
    new = pd.read_csv(OUT_CSV).set_index("image").loc[cur.index]
    out = {"csv": str(OUT_CSV.relative_to(paths.ROOT)), "check": errors, "alpha_super": a_sup, "alpha_sub": a_sub,
           "tau0": tau0, "tau_sub": tau_sub, "head_reproduces_test_p_max_abs_diff": gap,
           "holdout_all": holdout(splits["final_holdout"]),
           "holdout_not_used_for_thresholds": holdout([f for f in splits["final_holdout"] if f not in a_set]),
           "test_super_counts": {int(k): int(v) for k, v in zip(*np.unique(sup, return_counts=True))},
           "test_novel_super_share": float(np.mean(sup == NOVEL_SUPER)),
           "test_novel_sub_share": float(np.mean(sub == NOVEL_SUB)),
           "agreement_with_current_submission": {
               "super": float(np.mean(new.superclass_index == cur.superclass_index)),
               "sub": float(np.mean(new.subclass_index == cur.subclass_index))}}
    (TRACKED / "msp_baseline_test_predictions.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
