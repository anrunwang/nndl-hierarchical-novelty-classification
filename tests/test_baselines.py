"""Max-softmax baseline helpers: the generalised rule, quantile thresholds and the paired bootstrap."""
import numpy as np
import pytest

from nndl.baselines import (ae_novelty, bootstrap_scores, decide_scores, msp_novelty, quantile_tau,
                            quantile_taus)
from nndl.classes import ClassSpace
from nndl.rule import decide


@pytest.fixture
def space(sub2super, toy_subs):
    return ClassSpace(toy_subs, sub2super)


def test_decide_scores_equals_rule_on_ae_errors(space):
    """With the autoencoder's scores, decide_scores is rule.decide."""
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(space.n) * 0.3, 500)
    err = rng.uniform(0, 1, (500, space.n))
    tau_sub = {0: 0.2, 1: 0.3, 2: 0.25}
    want = decide(p, err, space, 0.4, tau_sub)
    got = decide_scores(p, *ae_novelty(p, err, space), space, 0.4, tau_sub)
    assert all(np.array_equal(a, b) for a, b in zip(want, got))


def test_msp_novelty_bounds(space):
    """A one-hot head is fully confident at both levels; a uniform one is not."""
    one_hot = np.eye(space.n)[[0]]
    uniform = np.full((1, space.n), 1 / space.n)
    sup, sub = msp_novelty(np.r_[one_hot, uniform], space)
    assert np.allclose([sup[0], sub[0]], 0)
    assert np.isclose(sup[1], 2 / 3) and np.isclose(sub[1], 0.5)


def test_quantile_tau_hits_rate():
    x = np.arange(1000, dtype=float)
    for a in (0.01, 0.05, 0.2):
        assert np.mean(x > quantile_tau(x, a)) == pytest.approx(a, abs=2e-3)
    assert quantile_tau(x, 0) == 999
    assert quantile_tau(x, -1) == 999 + (999 - np.median(x))


def test_quantile_taus_per_super():
    e_sub = np.r_[np.zeros(10), np.ones(10)]
    s_hat = np.r_[np.zeros(10, int), np.ones(10, int)]
    tau0, tau_sub = quantile_taus(np.arange(20.0), e_sub, s_hat, 0, 0)
    assert tau0 == 19 and tau_sub == {0: 0.0, 1: 1.0}


def test_bootstrap_deterministic_and_paired():
    rng = np.random.default_rng(1)
    seen = rng.random((2, 50, 2)) < 0.9
    hid = rng.random((2, 40, 2)) < 0.8
    a, b = bootstrap_scores(seen, hid, 200, seed=3), bootstrap_scores(seen, hid, 200, seed=3)
    assert np.array_equal(a, b) and a.shape == (200, 2)
    same = bootstrap_scores(np.stack([seen[0]] * 2), np.stack([hid[0]] * 2), 200)
    assert np.array_equal(same[:, 0], same[:, 1])  # identical methods differ by exactly 0 in every resample
    full = (seen[0].mean(0).sum() + hid[0].mean(0).sum()) / 4
    assert abs(a[:, 0].mean() - full) < 0.01
