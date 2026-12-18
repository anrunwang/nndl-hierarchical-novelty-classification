"""Threshold tuning on saved errors: priors p_u, held-out refit of the match tails, and the metrics to pick them.

Nothing here retrains a model. A main-space model is given as `sets` = {set name: (p, err, true_sup, true_sub)}
for seen-val A/B and hidden groups A/B; a rotation as the dict from `rotation_data`. Two calibrations:

  oof      the guide's fit: match and non-match tails from out-of-fold training errors.
  heldout  the guide's fallback for fine-tuned backbones: match tails from seen-val A errors of the final
           autoencoder, non-match tails still from out-of-fold training errors. Seen-val A then calibrates,
           so its numbers are optimistic; B stays clean.

Two rules set tau0. "p_u" is the guide's: minimise (1 - p_u) P(false novel) + p_u P(missed novel), with the
out-of-fold non-match errors standing in for novel images. "rate" uses the match tail alone: tau0 is where the
fitted tail gives P(match error > tau0) = alpha, a target false-novel rate on known images. A value of p_u does
not carry over between models (it depends on how well the non-match proxy overlaps the matches; for some models a
small p_u sends tau0 to the top of the grid), while alpha means the same thing for every model, including the
rotation models whose detection rate enters bal_super.

The selection score never sees a novel super-class, so it alone would push tau0 to infinity. tau0 is chosen on a
balanced super-class accuracy over three conditions, each weighted equally (as the selection score weights its
groups equally), so no share of novel images in the test set is assumed:

  bal_super = mean(seen super acc, hidden-breed super acc, rotation detection rate)

on the A side (seen-val A, hidden group A) with the recipe's rotation models. The sub-class prior is then chosen
on selection score A. test_novel_super_share, the share of unlabelled test images called novel super-class, is
descriptive only: it is not compared with any expected share and never used to choose.
"""
import numpy as np
import pandas as pd
import torch

from nndl.classes import NOVEL_SUB, NOVEL_SUPER, ClassSpace, labels
from nndl.evaluate import ae_errors
from scipy.stats import genpareto

from nndl.evt import fit_tail, threshold
from nndl.metrics import auroc, msp_scores, selection_score
from nndl.rule import decide, head_group, reconstruction_scores

P_SUPER = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.28, 0.35, 0.5)
P_SUB = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
RATES = (0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
SETS = ("seen_val_a", "seen_val_b", "hidden_a", "hidden_b")


def match_stats(err: np.ndarray, y: np.ndarray, space: ClassSpace) -> tuple[np.ndarray, np.ndarray]:
    """Super-class and sub-class match errors of known images with contiguous labels y."""
    sup = space.super_of(np.arange(space.n))
    same = sup[None, :] == sup[y][:, None]
    return err.min(1), np.where(same, err, np.inf).min(1)


def tau_at_rate(match: np.ndarray, alpha: float, frac: float = 0.1) -> float:
    """tau with P(match error > tau) = alpha: the empirical quantile in the body, the GPD tail beyond its cut-off."""
    match = np.asarray(match, float)
    t = fit_tail(match, frac)
    p_tail = float(np.mean(match > t.u))
    if alpha >= p_tail:
        return float(np.quantile(match, 1 - alpha))
    return float(t.u + genpareto.isf(alpha / p_tail, t.xi, scale=t.sigma))


def tau0_for(cal: dict, rule: str, value: float, frac: float = 0.1) -> float:
    """tau0 by the guide's prior-weighted risk (rule "p_u") or by a target false-novel rate on known images ("rate")."""
    if rule == "p_u":
        return threshold(cal["super_match"], cal["super_nm"], value, frac)
    return tau_at_rate(cal["super_match"], value, frac)


def taus(cal: dict, space: ClassSpace, p_sup: float, p_sub: float, frac: float = 0.1):
    """tau0 and per-super-class tau_sub from a calibration dict (match parts may come from held-out images)."""
    tau0 = threshold(cal["super_match"], cal["super_nm"], p_sup, frac)
    ms, ns = space.super_of(cal["y_match"]), space.super_of(cal["y_nm"])
    tau_sub = {int(s): threshold(cal["sub_match"][ms == s], cal["sub_nm"][ns == s], p_sub, frac)
               for s in np.unique(ns)}
    return tau0, tau_sub


def calibrations(nov, space: ClassSpace, seen_a_err=None, seen_a_y=None) -> dict:
    st = nov.stats
    cal = {"oof": {"super_match": st["super_match"], "sub_match": st["sub_match"], "y_match": nov.y,
                   "super_nm": st["super_nm"], "sub_nm": st["sub_nm"], "y_nm": nov.y}}
    if seen_a_err is not None:
        sm, bm = match_stats(seen_a_err, seen_a_y, space)
        cal["heldout"] = {**cal["oof"], "super_match": sm, "sub_match": bm, "y_match": seen_a_y}
    return cal


def balanced_super(seen_super, hidden_super, rot_detection):
    """Equal-weight mean of seen and hidden-breed super-class accuracy and the rotation detection rate."""
    return (seen_super + hidden_super + rot_detection) / 3


def main_metrics(sets: dict, space: ClassSpace, tau0: float, tau_sub: dict) -> dict:
    m, out = {}, {}
    for name, (p, err, ts, tb) in sets.items():
        sup, sub = decide(p, err, space, tau0, tau_sub)
        out[name] = (sup, sub, ts, tb)
    for g in ("a", "b"):
        s, h = out[f"seen_val_{g}"], out[f"hidden_{g}"]
        m[f"seen_{g}_super"] = float(np.mean(s[0] == s[2]))
        m[f"seen_{g}_sub"] = float(np.mean(s[1] == s[3]))
        m[f"hidden_{g}_super"] = float(np.mean(h[0] == h[2]))
        m[f"hidden_{g}_sub_novel"] = float(np.mean(h[1] == NOVEL_SUB))
        both = [np.r_[s[i], h[i]] for i in range(4)]
        m[f"score_{g}"] = selection_score(*both, np.r_[np.zeros(len(s[0]), bool), np.ones(len(h[0]), bool)])
        m[f"false_novel_super_{g}"] = float(np.mean(s[0] == NOVEL_SUPER))
        m[f"false_novel_sub_{g}"] = float(np.mean(s[1] == NOVEL_SUB))
    return m


def threshold_free(sets: dict, space: ClassSpace, rots: list) -> dict:
    """AUROCs that need no threshold: sub-level e_sub on hidden groups, super-level e_super on rotations."""
    m = {}
    for g in ("a", "b"):
        es = []
        for name in (f"seen_val_{g}", f"hidden_{g}"):
            p, err = sets[name][:2]
            _, in_group = head_group(p, space)
            _, sub_error = reconstruction_scores(err, in_group)
            es.append(sub_error)
        is_hid = np.r_[np.zeros(len(es[0])), np.ones(len(es[1]))]
        m[f"auroc_sub_ae_{g}"] = auroc(np.r_[es[0], es[1]], is_hid)
        msp = np.r_[1 - msp_scores(sets[f"seen_val_{g}"][0], space)[1], 1 - msp_scores(sets[f"hidden_{g}"][0], space)[1]]
        m[f"auroc_sub_msp_{g}"] = auroc(msp, is_hid)
        m[f"auroc_sub_gap_{g}"] = m[f"auroc_sub_ae_{g}"] - m[f"auroc_sub_msp_{g}"]
    if rots:
        def au(known, novel):
            return auroc(np.r_[known, novel], np.r_[np.zeros(len(known)), np.ones(len(novel))])
        m["rot_auroc"] = float(np.mean([au(r["e_seen"].min(1), r["e_novel"]) for r in rots]))
        # The super-class test's real job: a novel super-class must score above novel breeds of known ones.
        m["rot_auroc_hidden_vs_novel"] = float(np.mean([au(r["e_hidden"], r["e_novel"]) for r in rots]))
        # The same two on group-A images only (seen-val A, hidden group A), for choosing without group B.
        m["rot_auroc_a"] = float(np.mean([au(r["e_seen"].min(1)[r["is_a"]], r["e_novel"]) for r in rots]))
        m["rot_auroc_hidden_vs_novel_a"] = float(np.mean([au(r["e_hidden"][r["hid_is_a"]], r["e_novel"])
                                                          for r in rots]))
    return m


def rotation_data(rnov, rspace: ClassSpace, feats_of, splits: dict, s: int, table: pd.DataFrame) -> dict:
    rot = splits["rotation"][str(s)]
    seen_a = set(splits["seen_val_a"])
    e_seen = ae_errors(rnov, feats_of(rot["seen"]), rspace.n)
    e_nov = ae_errors(rnov, feats_of(rot["novel"]), rspace.n).min(1)
    is_a = np.array([f in seen_a for f in rot["seen"]])
    y_seen = rspace.to_contig(labels(table, rot["seen"])[1])
    # Hidden sub-classes of the two known super-classes: novel breeds to this model, but not a novel super-class.
    hid = [f for f in splits["hidden_a"] + splits["hidden_b"] if table.loc[f, "superclass_index"] != s]
    e_hid = ae_errors(rnov, feats_of(hid), rspace.n).min(1)
    hidden_a = set(splits["hidden_a"])
    return {"space": rspace, "nov": rnov, "e_seen": e_seen, "y_seen": y_seen, "e_novel": e_nov, "is_a": is_a,
            "e_hidden": e_hid, "hid_is_a": np.array([f in hidden_a for f in hid])}


def rotation_metrics_at(rots: list, calib: str, rule: str, value: float) -> dict:
    """Mean detection and false-novel rates over a recipe's rotations, tau0 set by the same rule and value."""
    if not rots:
        return {}
    det, fn, hid = [], [], []
    for r in rots:
        cal = calibrations(r["nov"], r["space"], r["e_seen"][r["is_a"]], r["y_seen"][r["is_a"]])[calib]
        tau0 = tau0_for(cal, rule, value)
        det.append(np.mean(r["e_novel"] > tau0))
        # Seen-val B only, so the held-out calibration never scores its own images.
        fn.append(np.mean(r["e_seen"].min(1)[~r["is_a"]] > tau0))
        hid.append(np.mean(r["e_hidden"] > tau0))
    return {"rot_detection": float(np.mean(det)), "rot_false_novel_b": float(np.mean(fn)),
            "rot_hidden_called_novel_super": float(np.mean(hid))}


def sweep_rows(space: ClassSpace, sets: dict, nov, rots: list, test_err: np.ndarray | None = None,
               calibs=("oof", "heldout"), p_super=P_SUPER, rates=RATES, p_sub=P_SUB) -> list[dict]:
    """One row per (calibration, super-class rule and value, p_u_sub) with every metric above. The super rule is
    "p_u" (the guide's risk with prior p_u_super; the value is p_u_super) or "rate" (tau0 at a target false-novel
    rate on known images from the EVT match tail alone; the value is that rate)."""
    rows = []
    _, err_a, _, tb_a = sets["seen_val_a"]
    cals = calibrations(nov, space, err_a, space.to_contig(tb_a))
    free = threshold_free(sets, space, rots)
    opts = [("p_u", v) for v in p_super] + [("rate", v) for v in rates]
    for calib in calibs:
        cal = cals[calib]
        sup_t = {o: tau0_for(cal, *o) for o in opts}
        sub_t = {pb: taus(cal, space, 0.28, pb)[1] for pb in p_sub}
        for o in opts:
            rot = rotation_metrics_at(rots, calib, *o)
            for pb in p_sub:
                m = main_metrics(sets, space, sup_t[o], sub_t[pb])
                if rot:
                    for g in ("a", "b"):
                        m[f"bal_super_{g}"] = balanced_super(m[f"seen_{g}_super"], m[f"hidden_{g}_super"],
                                                             rot["rot_detection"])
                if test_err is not None:
                    m["test_novel_super_share"] = float(np.mean(test_err.min(1) > sup_t[o]))
                    m["test_min_err_median"] = float(np.median(test_err.min(1)))  # descriptive (shift check)
                rows.append({"calib": calib, "super_rule": o[0], "super_value": o[1], "p_u_sub": pb,
                             "tau0": sup_t[o], "oof_false_novel_super": float(np.mean(cal["super_match"] > sup_t[o])),
                             **free, **rot, **m})
    return rows


SUMMARY_COLS = ["calib", "choice", "n_seeds", "super_rule", "super_value", "p_u_sub", "score_a", "score_b", "seen_a_super",
                "seen_a_sub", "hidden_a_super", "hidden_a_sub_novel", "seen_b_super", "seen_b_sub", "hidden_b_super",
                "hidden_b_sub_novel", "false_novel_super_b", "false_novel_sub_b", "rot_detection",
                "rot_false_novel_b", "oof_false_novel_super", "bal_super_a", "bal_super_b", "test_novel_super_share", "test_min_err_median", "auroc_sub_ae_a",
                "auroc_sub_ae_b", "auroc_sub_msp_a", "auroc_sub_msp_b", "auroc_sub_gap_a", "auroc_sub_gap_b", "rot_auroc",
                "rot_auroc_hidden_vs_novel", "rot_auroc_a", "rot_auroc_hidden_vs_novel_a", "rot_hidden_called_novel_super"]


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean over seeds; per group (by + calib): the default (p_u 0.28, 0.5); the best p_u_sub at p_u_super 0.28 on
    score_a ("tuned_sub"); and for each super rule the value best on bal_super_a, then the best p_u_sub on score_a
    ("tuned_p_u", "tuned_rate"). bal_super is recomputed from its parts, so rows written before it existed
    (with the earlier mix-weighted est_super) are chosen the same way."""
    df = df.drop(columns=[c for c in df.columns if c.startswith("est_super")])
    if "rot_detection" in df:
        for g in ("a", "b"):
            df[f"bal_super_{g}"] = balanced_super(df[f"seen_{g}_super"], df[f"hidden_{g}_super"], df["rot_detection"])
    keys = by + ["calib", "super_rule", "super_value", "p_u_sub"]
    agg = df.drop(columns="seed").groupby(keys).mean(numeric_only=True).reset_index()
    agg["n_seeds"] = df.groupby(keys).size().to_numpy()
    picks = []
    for _, g in agg.groupby(by + ["calib"]):
        gp = g[g.super_rule == "p_u"]
        pick = {"default": gp[(gp.super_value == 0.28) & (gp.p_u_sub == 0.5)]}
        g28 = gp[gp.super_value == 0.28]
        pick["tuned_sub"] = g28.loc[[g28.score_a.idxmax()]]
        for rule in ("p_u", "rate"):
            gr = g[g.super_rule == rule]
            if "bal_super_a" in gr and gr.bal_super_a.notna().any():
                best = gr.groupby("super_value").bal_super_a.max().idxmax()
                gs = gr[gr.super_value == best]
                pick[f"tuned_{rule}"] = gs.loc[[gs.score_a.idxmax()]]
        for k, r in pick.items():
            picks.append(r.assign(choice=k))
    summ = pd.concat(picks)
    return summ[by + [c for c in SUMMARY_COLS if c in summ]]


class RunFeatures:
    """Training-image features saved by a fine-tuning run, looked up by file name."""

    def __init__(self, rdir):
        from nndl.features import test_files, train_files
        d = torch.load(rdir / "features_fp16.pt", weights_only=False)
        self.rows = {f: i for i, f in enumerate(train_files())}
        self.train, self.test, self.test_files = d["train"], d["test"], test_files()

    def of(self, files) -> torch.Tensor:
        return self.train[[self.rows[f] for f in files]].float()
