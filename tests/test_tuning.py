"""Threshold tuning on saved errors reproduces the main fit and the decision rule."""
import numpy as np
import pytest
import torch

from nndl.autoencoder import AEConfig
from nndl.classes import NOVEL_SUB, NOVEL_SUPER, ClassSpace
from nndl.evt import fit_novelty, fit_thresholds
from nndl.rule import decide
from nndl.tuning import calibrations, main_metrics, match_stats, taus


def _toy(sub2super, toy_subs):
    space = ClassSpace(toy_subs, sub2super)
    g = torch.Generator().manual_seed(0)
    y = np.repeat(np.arange(6), 20)
    feats = torch.randn(6, 16, generator=g)[y] * 3 + torch.randn(120, 16, generator=g)
    cfg = AEConfig(dim=16, hidden=16, code=4, epochs_stage1=3, epochs_stage2=3, batch_size=32)
    return space, y, fit_novelty(feats, y, space, cfg, k=2)


def test_oof_calibration_matches_fit_thresholds(sub2super, toy_subs):
    space, y, nov = _toy(sub2super, toy_subs)
    cal = calibrations(nov, space)["oof"]
    for p_sup, p_sub in ((0.28, 0.5), (0.05, 0.3)):
        assert taus(cal, space, p_sup, p_sub) == fit_thresholds(nov.stats, y, space, p_sup, p_sub)


def test_heldout_calibration_replaces_only_match_parts(sub2super, toy_subs):
    space, y, nov = _toy(sub2super, toy_subs)
    rng = np.random.default_rng(0)
    err, yh = rng.random((30, space.n)), rng.integers(0, space.n, 30)
    cal = calibrations(nov, space, err, yh)["heldout"]
    sm, bm = match_stats(err, yh, space)
    assert np.array_equal(cal["super_match"], sm) and np.array_equal(cal["sub_match"], bm)
    assert cal["super_nm"] is nov.stats["super_nm"] and np.array_equal(cal["y_match"], yh)
    assert np.array_equal(sm, err.min(1))


def test_main_metrics_follow_the_rule(sub2super, toy_subs):
    space = ClassSpace(toy_subs, sub2super)
    rng = np.random.default_rng(1)
    sets = {}
    for name in ("seen_val_a", "seen_val_b", "hidden_a", "hidden_b"):
        p = rng.dirichlet(np.ones(space.n), 40)
        err = rng.random((40, space.n))
        sub = space.to_orig(rng.integers(0, space.n, 40))
        sets[name] = (p, err, sub2super[sub], sub)
    tau0, tau_sub = 0.9, {0: 0.3, 1: 0.3, 2: 0.3}
    m = main_metrics(sets, space, tau0, tau_sub)
    p, err, ts, tb = sets["hidden_a"]
    sup, sub = decide(p, err, space, tau0, tau_sub)
    assert m["hidden_a_super"] == np.mean(sup == ts)
    assert m["hidden_a_sub_novel"] == np.mean(sub == NOVEL_SUB)
    p, err, ts, tb = sets["seen_val_b"]
    sup, _ = decide(p, err, space, tau0, tau_sub)
    assert m["false_novel_super_b"] == np.mean(sup == NOVEL_SUPER)
    # tau0 above every error: nothing is a novel super-class.
    assert main_metrics(sets, space, 2.0, tau_sub)["false_novel_super_a"] == 0.0


def test_tau_at_rate_hits_the_target_rate():
    from nndl.tuning import tau_at_rate
    rng = np.random.default_rng(0)
    match = rng.gamma(4.0, 0.1, 20000)
    for alpha in (0.2, 0.05, 0.01, 0.001):
        tau = tau_at_rate(match, alpha)
        assert abs(np.mean(match > tau) - alpha) < 0.25 * alpha + 5e-4
    taus = [tau_at_rate(match, a) for a in (0.1, 0.05, 0.01, 0.001)]
    assert all(np.diff(taus) > 0)


def test_summarize_picks_tau0_on_equal_weight_balance_without_a_test_share():
    """The super-class choice uses mean(seen super, hidden super, rotation detection); no mix weight, no test share."""
    import pandas as pd
    from nndl.tuning import summarize
    base = {"recipe": "r", "seed": 0, "calib": "oof", "p_u_sub": 0.5, "score_a": 0.5, "seen_a_super": 0.9,
            "seen_b_super": 0.9, "hidden_b_super": 0.5, "test_novel_super_share": 0.0}
    rows = [  # value 0.01: (0.9 + 0.9 + 0.6) / 3 = 0.80; value 0.1: (0.9 + 0.6 + 0.99) / 3 = 0.83
        {**base, "super_rule": "rate", "super_value": 0.01, "hidden_a_super": 0.9, "rot_detection": 0.6,
         "est_super_a": 0.99},
        {**base, "super_rule": "rate", "super_value": 0.1, "hidden_a_super": 0.6, "rot_detection": 0.99,
         "est_super_a": 0.0},
        {**base, "super_rule": "p_u", "super_value": 0.28, "hidden_a_super": 0.6, "rot_detection": 0.99},
    ]
    summ = summarize(pd.DataFrame(rows), ["recipe"]).set_index("choice")
    assert summ.loc["tuned_rate", "super_value"] == 0.1
    assert summ.loc["tuned_rate", "bal_super_a"] == pytest.approx((0.9 + 0.6 + 0.99) / 3)
    assert "est_super_a" not in summ.columns
