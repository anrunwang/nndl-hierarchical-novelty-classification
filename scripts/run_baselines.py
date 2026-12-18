"""Max-softmax baseline against the C2AE on the final recipe's 72-class models, reported on group B.

uv run python scripts/run_baselines.py [--n-boot 10000]

Nothing is retrained. For the final recipe (LP-FT DINOv2 ViT-B/14, aug, dropout 0.75, colour jitter 1, greyscale
0.1) it loads the two 72-class runs (seeds 0, 1) and the three seed-0 rotation runs from outputs/runs, and compares
four rows that differ only in the novelty score or the thresholds:

  msp_quantile    max-softmax scores, thresholds at a false-novel rate alpha on seen-val A (nndl.baselines)
  ae_quantile     C2AE errors, the same quantile thresholds
  ae_evt_tuned    C2AE errors, EVT thresholds at the tuned priors p_u 0.001 / 0.4 (the submitted method)
  ae_evt_guide    C2AE errors, EVT thresholds at the guide's priors p_u 0.28 / 0.5

For the quantile rows alpha_super is chosen on balanced super-class accuracy A (seen-val A, hidden group A and the
rotation detection rate, each rotation model using the same alpha on its own seen-val A images) and alpha_sub on
selection score A, both on the mean of the two seeds, ties to the smaller (looser) alpha: the protocol of
nndl.tuning with a quantile rule in place of the EVT. Negative alphas put tau above every seen-val A score
(nndl.baselines.quantile_tau), so the loose end of the grid does not bind. Group B is never used to choose. B numbers get a stratified image bootstrap
(seen-val B and hidden group B resampled separately; the same resamples for every row, so differences are paired).

Writes results/baselines_sweep.csv (every alpha pair, per seed), results/baselines_summary.csv (one row per method)
and results/baselines_per_breed.csv (hidden group B, per breed).
"""
import argparse

import numpy as np
import pandas as pd
import torch

from nndl import paths
from nndl.baselines import (ALPHAS_SUB, ALPHAS_SUPER, ae_novelty, bootstrap_scores, ci, decide_scores, group_metrics, head_labels,
                            msp_novelty, quantile_tau, quantile_taus)
from nndl.classes import NOVEL_SUB, NOVEL_SUPER, load_classes
from nndl.data import read_train_table
from nndl.evaluate import head_probs
from nndl.evt import load_novelty
from nndl.head import load_head
from nndl.metrics import auroc
from nndl.splits import known_space, load_splits
from nndl.tuning import SETS, RunFeatures, balanced_super, calibrations, labels, rotation_data, taus, tau0_for

RUNS = paths.ROOT / "outputs" / "runs"
RES = paths.ROOT / "results"
RECIPE = "lpft_dinov2_vit_b14_lr3e-05_s{seed}_e20_aug_do0.75_cj1_gs0.1"
SEEDS = (0, 1)
EVT_ROWS = {"ae_evt_tuned": (0.001, 0.4), "ae_evt_guide": (0.28, 0.5)}
REFERENCE = "ae_evt_tuned"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main_sets(seed: int, splits, table, space):
    """{set: (p, err, true_sup, true_sub)} from the run's saved predictions, after checking the head reproduces p."""
    rdir = RUNS / (RECIPE.format(seed=seed) + "_main")
    z = np.load(rdir / "preds.npz")
    sets = {n: (z[f"{n}_p"], z[f"{n}_err"], *labels(table, splits[n])) for n in SETS}
    p = head_probs(load_head(rdir, space.n), RunFeatures(rdir).of(splits["seen_val_a"]), DEV)
    gap = float(np.abs(p - sets["seen_val_a"][0]).max())
    assert gap < 5e-3, f"head softmax on saved features differs from preds.npz by {gap}"
    print(f"seed {seed}: head softmax reproduces saved p (max abs diff {gap:.1e})", flush=True)
    return sets, load_novelty(rdir / "novelty.pt", space, DEV)


def rotations(splits, table, sub2super) -> list[dict]:
    """Per rotation: the C2AE dict of nndl.tuning.rotation_data plus max-softmax super scores of the same images."""
    out = []
    for s in range(3):
        rdir = RUNS / (RECIPE.format(seed=0) + f"_rotation{s}")
        rspace = known_space(splits, sub2super, f"rotation:{s}")
        feats = RunFeatures(rdir)
        r = rotation_data(load_novelty(rdir / "novelty.pt", rspace, DEV), rspace, feats.of, splits, s, table)
        head = load_head(rdir, rspace.n)
        rot = splits["rotation"][str(s)]
        hid = [f for f in splits["hidden_a"] + splits["hidden_b"] if table.loc[f, "superclass_index"] != s]
        msp = {k: msp_novelty(head_probs(head, feats.of(files), DEV), rspace)[0]
               for k, files in (("seen", rot["seen"]), ("novel", rot["novel"]), ("hidden", hid))}
        r["scores"] = {"msp": msp, "ae": {"seen": r["e_seen"].min(1), "novel": r["e_novel"], "hidden": r["e_hidden"]}}
        out.append(r)
    return out


def rotation_at(rots: list, score: str, tau_of) -> dict:
    """Mean over rotations of detection, false-novel on seen-val B and hidden breeds called novel super;
    tau_of(rotation dict) gives that rotation model's tau0."""
    det, fn, hid = [], [], []
    for r in rots:
        sc, t = r["scores"][score], tau_of(r)
        det.append(np.mean(sc["novel"] > t))
        fn.append(np.mean(sc["seen"][~r["is_a"]] > t))
        hid.append(np.mean(sc["hidden"] > t))
    return {"rot_detection": float(np.mean(det)), "rot_false_novel_b": float(np.mean(fn)),
            "rot_hidden_called_novel_super": float(np.mean(hid))}


def rotation_auroc(rots: list, score: str) -> float:
    vals = []
    for r in rots:
        sc = r["scores"][score]
        vals.append(auroc(np.r_[sc["seen"], sc["novel"]], np.r_[np.zeros(len(sc["seen"])), np.ones(len(sc["novel"]))]))
    return float(np.mean(vals))


def predictions(sets: dict, space, score: str, tau0: float, tau_sub: dict) -> dict:
    """{set: (pred_sup, pred_sub, true_sup, true_sub)} under the rule with this score."""
    out = {}
    for name, (p, err, ts, tb) in sets.items():
        e_sup, e_sub = msp_novelty(p, space) if score == "msp" else ae_novelty(p, err, space)
        out[name] = (*decide_scores(p, e_sup, e_sub, space, tau0, tau_sub), ts, tb)
    return out


def metrics_of(pred: dict) -> dict:
    m = {}
    for g in ("a", "b"):
        m.update({f"{k}_{g}": v for k, v in group_metrics(pred[f"seen_val_{g}"], pred[f"hidden_{g}"]).items()})
    return m


def quantile_sweep(score: str, seeds: dict, space, rots: list) -> pd.DataFrame:
    rows = []
    for seed, (sets, _) in seeds.items():
        p_a, err_a = sets["seen_val_a"][:2]
        e_sup, e_sub = msp_novelty(p_a, space) if score == "msp" else ae_novelty(p_a, err_a, space)
        s_hat = head_labels(p_a, space)[0]
        for a_sup in ALPHAS_SUPER:
            rot = rotation_at(rots, score, lambda r: quantile_tau(r["scores"][score]["seen"][r["is_a"]], a_sup))
            for a_sub in ALPHAS_SUB:
                tau0, tau_sub = quantile_taus(e_sup, e_sub, s_hat, a_sup, a_sub)
                m = metrics_of(predictions(sets, space, score, tau0, tau_sub))
                rows.append({"method": f"{score}_quantile", "seed": seed, "alpha_super": a_sup, "alpha_sub": a_sub,
                             "tau0": tau0, **rot, **m,
                             "bal_super_a": balanced_super(m["seen_super_a"], m["hidden_super_a"], rot["rot_detection"]),
                             "bal_super_b": balanced_super(m["seen_super_b"], m["hidden_super_b"], rot["rot_detection"])})
    return pd.DataFrame(rows)


def choose(sweep: pd.DataFrame) -> tuple[float, float]:
    """alpha_super best on seed-mean bal_super_a, then alpha_sub best on seed-mean score_a; ties to smaller alpha."""
    mean = sweep.groupby(["alpha_super", "alpha_sub"]).mean(numeric_only=True).reset_index()
    a_sup = mean.groupby("alpha_super").bal_super_a.max().idxmax()
    g = mean[mean.alpha_super == a_sup]
    return float(a_sup), float(g.loc[g.score_a.idxmax(), "alpha_sub"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    splits = load_splits(paths.DATA / "splits.json")
    sub2super = load_classes().sub2super
    table = read_train_table()
    space = known_space(splits, sub2super, "main")
    seeds = {s: main_sets(s, splits, table, space) for s in SEEDS}
    rots = rotations(splits, table, sub2super)

    # Every method: per seed, its thresholds and predictions on the four sets, plus its rotation numbers.
    preds, info, sweeps = {}, {}, []
    for score in ("msp", "ae"):
        sw = quantile_sweep(score, seeds, space, rots)
        sweeps.append(sw)
        a_sup, a_sub = choose(sw)
        name = f"{score}_quantile"
        info[name] = {"score": score, "thresholds": f"quantile alpha {a_sup:g} / {a_sub:g}",
                      "alpha_super": a_sup, "alpha_sub": a_sub,
                      **rotation_at(rots, score, lambda r: quantile_tau(r["scores"][score]["seen"][r["is_a"]], a_sup))}
        for seed, (sets, _) in seeds.items():
            p_a, err_a = sets["seen_val_a"][:2]
            e_sup, e_sub = msp_novelty(p_a, space) if score == "msp" else ae_novelty(p_a, err_a, space)
            tau0, tau_sub = quantile_taus(e_sup, e_sub, head_labels(p_a, space)[0], a_sup, a_sub)
            preds[name, seed] = predictions(sets, space, score, tau0, tau_sub)
    for name, (pu_sup, pu_sub) in EVT_ROWS.items():
        info[name] = {"score": "ae", "thresholds": f"EVT p_u {pu_sup:g} / {pu_sub:g}",
                      "p_u_super": pu_sup, "p_u_sub": pu_sub,
                      **rotation_at(rots, "ae", lambda r: tau0_for(calibrations(r["nov"], r["space"])["oof"],
                                                                   "p_u", pu_sup))}
        for seed, (sets, nov) in seeds.items():
            cal = calibrations(nov, space)["oof"]
            tau0 = tau0_for(cal, "p_u", pu_sup)
            preds[name, seed] = predictions(sets, space, "ae", tau0, taus(cal, space, 0.28, pu_sub)[1])

    methods = list(info)
    # Paired stratified bootstrap of score B over (method, seed); the reported score is the mean of the two seeds.
    keys = [(m, s) for m in methods for s in SEEDS]
    seen_ok = np.stack([np.c_[preds[k]["seen_val_b"][0] == preds[k]["seen_val_b"][2],
                              preds[k]["seen_val_b"][1] == preds[k]["seen_val_b"][3]] for k in keys])
    hidden_ok = np.stack([np.c_[preds[k]["hidden_b"][0] == preds[k]["hidden_b"][2],
                                preds[k]["hidden_b"][1] == NOVEL_SUB] for k in keys])
    boot = bootstrap_scores(seen_ok, hidden_ok, a.n_boot).reshape(a.n_boot, len(methods), len(SEEDS)).mean(2)
    ref = methods.index(REFERENCE)

    rows = []
    for i, name in enumerate(methods):
        per_seed = [metrics_of(preds[name, s]) for s in SEEDS]
        m = {k: float(np.mean([d[k] for d in per_seed])) for k in per_seed[0]}
        score = info[name]["score"]
        au = {}
        for g in ("a", "b"):
            vals = []
            for sets, _ in seeds.values():
                es = [(msp_novelty(sets[n][0], space) if score == "msp" else ae_novelty(*sets[n][:2], space))[1]
                      for n in (f"seen_val_{g}", f"hidden_{g}")]
                vals.append(auroc(np.r_[es[0], es[1]], np.r_[np.zeros(len(es[0])), np.ones(len(es[1]))]))
            au[f"auroc_sub_{g}"] = float(np.mean(vals))
        lo, hi = ci(boot[:, i])
        dlo, dhi = ci(boot[:, i] - boot[:, ref])
        rows.append({"method": name, **info[name], **m, **au, "rot_auroc": rotation_auroc(rots, score),
                     "bal_super_a": balanced_super(m["seen_super_a"], m["hidden_super_a"], info[name]["rot_detection"]),
                     "bal_super_b": balanced_super(m["seen_super_b"], m["hidden_super_b"], info[name]["rot_detection"]),
                     **{f"score_a_s{s}": d["score_a"] for s, d in zip(SEEDS, per_seed)},
                     **{f"score_b_s{s}": d["score_b"] for s, d in zip(SEEDS, per_seed)},
                     "score_b_ci_lo": lo, "score_b_ci_hi": hi,
                     "delta_b_vs_ref": m["score_b"] - float(np.mean([metrics_of(preds[REFERENCE, s])["score_b"]
                                                                     for s in SEEDS])),
                     "delta_b_ci_lo": dlo, "delta_b_ci_hi": dhi, "n_boot": a.n_boot})
    summ = pd.DataFrame(rows)

    # Hidden group B per breed: how each method treats each of the six unseen breeds (mean of seeds).
    breed = []
    for name in methods:
        for sub in sorted(splits["hidden_subs_b"]):
            vals = []
            for s in SEEDS:
                ps, pb, ts, tb = preds[name, s]["hidden_b"]
                k = tb == sub
                vals.append((np.mean(ps[k] == ts[k]), np.mean(pb[k] == NOVEL_SUB), np.mean(ps[k] == NOVEL_SUPER)))
            v = np.mean(vals, 0)
            breed.append({"method": name, "subclass": sub, "superclass": int(sub2super[sub]), "n": int(k.sum()),
                          "super_acc": v[0], "sub_novel": v[1], "called_novel_super": v[2]})

    RES.mkdir(exist_ok=True)
    pd.concat(sweeps).to_csv(RES / "baselines_sweep.csv", index=False)
    summ.to_csv(RES / "baselines_summary.csv", index=False)
    pd.DataFrame(breed).to_csv(RES / "baselines_per_breed.csv", index=False)
    cols = ["method", "thresholds", "score_a", "score_b", "score_b_ci_lo", "score_b_ci_hi", "delta_b_vs_ref",
            "delta_b_ci_lo", "delta_b_ci_hi", "seen_super_b", "seen_sub_b", "hidden_super_b", "hidden_sub_novel_b",
            "rot_detection", "rot_hidden_called_novel_super", "auroc_sub_b", "rot_auroc"]
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summ[cols].round(3).to_string(index=False))
        print(pd.DataFrame(breed).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
