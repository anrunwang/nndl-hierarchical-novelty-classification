"""Tail fits, CDF directions, threshold placement, level statistics and folds."""
import numpy as np
import pytest
from scipy.stats import genpareto

from nndl.classes import ClassSpace
from nndl.evt import fit_tail, level_stats, make_cdfs, oof_folds, threshold

RNG = np.random.default_rng(0)
MATCH = RNG.normal(0, 1, 20000)
NONMATCH = RNG.normal(3, 1, 20000)


def test_fit_tail_recovers_parameters():
    """The tail of a GPD sample refits to the same shape and to sigma + xi * u."""
    x = genpareto(c=0.2).rvs(200000, random_state=0)
    fit = fit_tail(x, frac=0.1)
    assert fit.u == pytest.approx(np.quantile(x, 0.9), rel=1e-3)
    assert fit.xi == pytest.approx(0.2, abs=0.05)
    assert fit.sigma == pytest.approx(1 + 0.2 * fit.u, rel=0.1)


def test_cdf_directions():
    """false_novel is P(match > tau) and missed_novel is P(non-match <= tau), both monotone."""
    cdf = make_cdfs(MATCH, NONMATCH, frac=0.1)
    taus = np.array([-1.0, 0.0, 1.0, 1.5, 2.0, 3.0])
    assert np.allclose(cdf.false_novel(taus), [(MATCH > t).mean() for t in taus], atol=0.01)
    assert np.allclose(cdf.missed_novel(taus), [(NONMATCH <= t).mean() for t in taus], atol=0.01)
    grid = np.linspace(-3, 6, 200)
    assert (np.diff(cdf.false_novel(grid)) <= 1e-12).all()
    assert (np.diff(cdf.missed_novel(grid)) >= -1e-12).all()


def test_threshold_between_overlapping_sets():
    """With equal priors and mirrored spreads, tau* sits near the midpoint of the means."""
    assert threshold(MATCH, NONMATCH, p_u=0.5) == pytest.approx(1.5, abs=0.2)


def test_threshold_gap_midpoint():
    """Disjoint sets put tau* at the middle of the gap."""
    m, nm = RNG.uniform(0, 1, 500), RNG.uniform(2, 3, 500)
    assert threshold(m, nm, p_u=0.3) == pytest.approx((m.max() + nm.min()) / 2)


def test_threshold_moves_with_prior():
    """A larger share of unknowns lowers tau*, flagging more images as novel."""
    assert threshold(MATCH, NONMATCH, p_u=0.8) < threshold(MATCH, NONMATCH, p_u=0.2)


def test_level_stats(sub2super, toy_subs):
    """The four statistics follow their definitions on a hand-made error matrix."""
    space = ClassSpace(toy_subs, sub2super)
    s0, s1, s2 = (space.subs_in_super(s) for s in range(3))
    err = np.zeros((2, 6))
    err[0, s0], err[0, s1], err[0, s2] = [1.0, 2.0], [5.0, 6.0], [7.0, 8.0]
    err[1, s0], err[1, s1], err[1, s2] = [4.0, 3.0], [2.5, 9.0], [1.5, 7.0]
    y = np.array([s0[0], s1[1]])
    st = level_stats(err, y, space)
    assert st["super_match"].tolist() == [1.0, 1.5]
    assert st["super_nm"].tolist() == [5.0, 1.5]
    assert st["sub_match"].tolist() == [1.0, 2.5]
    assert st["sub_nm"].tolist() == [2.0, 2.5]


def test_oof_folds_stratified_and_seeded():
    """Every label is spread evenly over the folds, and the seed fixes the assignment."""
    y = np.repeat(np.arange(7), [45, 46, 90, 91, 44, 92, 47])
    f = oof_folds(y, k=5, seed=0)
    assert set(f) == set(range(5))
    for c in range(7):
        counts = np.bincount(f[y == c], minlength=5)
        assert counts.max() - counts.min() <= 1
    assert np.array_equal(f, oof_folds(y, k=5, seed=0))


def test_with_thresholds_matches_a_fresh_fit(sub2super, toy_subs):
    """Refitting thresholds from stored statistics equals fitting them directly at that prior."""
    import torch
    from nndl.autoencoder import AEConfig
    from nndl.evt import fit_novelty, fit_thresholds, with_thresholds

    space = ClassSpace(toy_subs, sub2super)
    g = torch.Generator().manual_seed(0)
    y = np.repeat(np.arange(6), 20)
    feats = torch.randn(6, 16, generator=g)[y] * 3 + torch.randn(120, 16, generator=g)
    cfg = AEConfig(dim=16, hidden=16, code=4, epochs_stage1=3, epochs_stage2=3, batch_size=32)
    nov = fit_novelty(feats, y, space, cfg, p_u_super=0.28, k=2)
    nov5 = with_thresholds(nov, space, p_u_super=0.5)
    tau0, tau_sub = fit_thresholds(nov.stats, y, space, 0.5, 0.5)
    assert nov5.tau0 == tau0 and nov5.tau_sub == tau_sub and nov5.p_u_super == 0.5
    assert nov5.tau0 <= nov.tau0 and nov5.enc is nov.enc


def test_load_novelty_round_trip(sub2super, toy_subs, tmp_path):
    """A saved novelty model reloads with the same thresholds, statistics and errors."""
    import torch
    from nndl.autoencoder import AEConfig, error_matrix
    from nndl.evt import fit_novelty, load_novelty

    space = ClassSpace(toy_subs, sub2super)
    g = torch.Generator().manual_seed(0)
    y = np.repeat(np.arange(6), 20)
    feats = torch.randn(6, 16, generator=g)[y] * 3 + torch.randn(120, 16, generator=g)
    cfg = AEConfig(dim=16, hidden=16, code=4, epochs_stage1=3, epochs_stage2=3, batch_size=32)
    nov = fit_novelty(feats, y, space, cfg, k=2)
    torch.save({"enc": nov.enc.state_dict(), "dec": nov.dec.state_dict(), "mean": nov.mean, "std": nov.std,
                "tau0": nov.tau0, "tau_sub": nov.tau_sub, "stats": nov.stats, "y": nov.y}, tmp_path / "n.pt")
    back = load_novelty(tmp_path / "n.pt", space, cfg=cfg)
    assert back.tau0 == nov.tau0 and back.tau_sub == nov.tau_sub and np.array_equal(back.y, nov.y)
    assert torch.equal(error_matrix(back.enc, back.dec, feats, space.n), error_matrix(nov.enc, nov.dec, feats, space.n))


def test_autoencoder_follows_feature_size(sub2super, toy_subs, tmp_path):
    """fit_novelty sizes the autoencoder from the features (e.g. 1024-d ViT-L) and load_novelty infers it back,
    whatever dim the passed AEConfig says."""
    import torch
    from nndl.autoencoder import AEConfig, error_matrix
    from nndl.evt import fit_novelty, load_novelty

    space = ClassSpace(toy_subs, sub2super)
    g = torch.Generator().manual_seed(0)
    y = np.repeat(np.arange(6), 20)
    feats = torch.randn(6, 24, generator=g)[y] * 3 + torch.randn(120, 24, generator=g)
    cfg = AEConfig(hidden=16, code=4, epochs_stage1=2, epochs_stage2=2, batch_size=32)  # dim left at 768
    nov = fit_novelty(feats, y, space, cfg, k=2)
    assert nov.enc.net[0].in_features == 24 and nov.dec.net[-1].out_features == 24
    torch.save({"enc": nov.enc.state_dict(), "dec": nov.dec.state_dict(), "mean": nov.mean, "std": nov.std,
                "tau0": nov.tau0, "tau_sub": nov.tau_sub, "stats": nov.stats, "y": nov.y}, tmp_path / "n.pt")
    back = load_novelty(tmp_path / "n.pt", space, cfg=cfg)
    assert torch.equal(error_matrix(back.enc, back.dec, feats, space.n), error_matrix(nov.enc, nov.dec, feats, space.n))
