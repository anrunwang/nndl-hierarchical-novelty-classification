"""C2AE parts: shapes, losses, frozen encoder, non-match sampler and error matrix."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.stats import chisquare

from nndl.autoencoder import (AEConfig, Encoder, FiLMDecoder, ae_loss, error_matrix, l1,
                              label_vector, sample_nonmatch, stage1_loss, train_autoencoder,
                              train_stage1, train_stage2)
from nndl.classes import ClassSpace

SMALL = AEConfig(dim=16, hidden=32, code=8, epochs_stage1=20, epochs_stage2=40, batch_size=64)


@pytest.fixture
def space(sub2super, toy_subs):
    """Six real sub-classes, two per super-class."""
    return ClassSpace(toy_subs, sub2super)


def _clusters(n_per=60, n=6, dim=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n, dim, generator=g) * 3
    y = torch.arange(n).repeat_interleave(n_per)
    return centers[y] + 0.3 * torch.randn(len(y), dim, generator=g), y


def test_label_vector():
    """Condition vectors are +1 at the class and -1 elsewhere."""
    v = label_vector(torch.tensor([2, 0]), 4)
    assert torch.equal(v, torch.tensor([[-1.0, -1, 1, -1], [1, -1, -1, -1]]))


def test_shapes():
    """E: 768 -> 64 with an n-way classifier; FiLM gives 64-d scale and shift; G returns 768."""
    enc, dec = Encoder(6), FiLMDecoder(6)
    h, c = torch.randn(5, 768), torch.tensor([0, 1, 2, 3, 5])
    z = enc(h)
    assert z.shape == (5, 64) and enc.classify(z).shape == (5, 6)
    gamma, beta = dec.film(c)
    assert gamma.shape == beta.shape == (5, 64)
    assert dec(z, c).shape == (5, 768)


def test_l1_is_mean_abs():
    """l1 averages absolute differences over the feature dimension, per row."""
    x, y = torch.randn(3, 10), torch.randn(3, 10)
    assert torch.allclose(l1(x, y), (x - y).abs().mean(1))


def test_stage1_loss_is_cross_entropy():
    """Stage 1 is cross-entropy of the code classifier."""
    enc, h, y = Encoder(6, SMALL), torch.randn(8, 16), torch.randint(0, 6, (8,))
    assert torch.allclose(stage1_loss(enc, h, y), F.cross_entropy(enc.classify(enc(h)), y))


def test_ae_loss_weights():
    """The loss is 0.9 match + 0.05 other-super-class + 0.05 sibling, each a mean L1."""
    dec = FiLMDecoder(6, SMALL)
    z, h, ha, hb = torch.randn(4, 8), torch.randn(4, 16), torch.randn(4, 16), torch.randn(4, 16)
    y, a, b = torch.tensor([0, 1, 2, 3]), torch.tensor([2, 3, 4, 5]), torch.tensor([1, 0, 3, 2])
    want = (0.9 * l1(h, dec(z, y)) + 0.05 * l1(ha, dec(z, a)) + 0.05 * l1(hb, dec(z, b))).mean()
    assert torch.allclose(ae_loss(h, z, dec, y, a, b, ha, hb, SMALL), want)


def test_stage2_leaves_encoder_frozen(space):
    """Training the decoder does not change E."""
    h, y = _clusters()
    enc = train_stage1(h, y, space, SMALL)
    before = {k: v.clone() for k, v in enc.state_dict().items()}
    train_stage2(enc, h, y, space, SMALL)
    assert all(torch.equal(before[k], v) for k, v in enc.state_dict().items())
    assert not any(p.requires_grad for p in enc.parameters())


def test_sampler_rules(space):
    """a is in another super-class, b is a sibling, and targets are pool images of a and b."""
    pool_y = np.repeat(np.arange(6), 10)
    y = np.random.default_rng(1).integers(0, 6, 500)
    a, b, ta, tb = sample_nonmatch(y, pool_y, space, np.random.default_rng(0))
    sup = space.super_of(np.arange(6))
    assert (sup[a] != sup[y]).all()
    assert (sup[b] == sup[y]).all() and (b != y).all()
    assert np.array_equal(pool_y[ta], a) and np.array_equal(pool_y[tb], b)


def test_sampler_uniform(sub2super):
    """Wrong classes are uniform over the eligible ones, and targets uniform within their class."""
    space = ClassSpace(np.arange(87), sub2super)
    pool_y = np.repeat(np.arange(87), 10)
    y = np.zeros(30000, dtype=int)
    a, b, ta, _ = sample_nonmatch(y, pool_y, space, np.random.default_rng(0))
    s0 = sub2super[0]
    others = np.flatnonzero(sub2super != s0)
    siblings = np.setdiff1d(np.flatnonzero(sub2super == s0), [0])
    assert set(a) == set(others) and set(b) == set(siblings)
    assert chisquare(np.bincount(a, minlength=87)[others]).pvalue > 1e-3
    assert chisquare(np.bincount(b, minlength=87)[siblings]).pvalue > 1e-3
    c = a[0]
    assert chisquare(np.bincount(ta[a == c] - 10 * c, minlength=10)).pvalue > 1e-3


def test_sampler_seeded_and_redrawn(space):
    """The same seed repeats a draw; successive draws differ."""
    pool_y, y = np.repeat(np.arange(6), 10), np.arange(6).repeat(20)
    rng = np.random.default_rng(0)
    first, second = sample_nonmatch(y, pool_y, space, rng), sample_nonmatch(y, pool_y, space, rng)
    again = sample_nonmatch(y, pool_y, space, np.random.default_rng(0))
    assert all(np.array_equal(u, v) for u, v in zip(first, again))
    assert not np.array_equal(first[2], second[2])


def test_sampler_in_rotation_space(sub2super):
    """With two super-classes, a always comes from the other one."""
    subs = np.flatnonzero(sub2super != 2)
    space = ClassSpace(subs, sub2super)
    pool_y = np.repeat(np.arange(space.n), 3)
    y = np.random.default_rng(0).integers(0, space.n, 300)
    a, b, _, _ = sample_nonmatch(y, pool_y, space, np.random.default_rng(0))
    sup = space.super_of(np.arange(space.n))
    assert (sup[a] != sup[y]).all() and set(sup[a]) <= {0, 1}


def test_error_matrix_matches_loop():
    """The batched error matrix equals conditioning on each class in turn."""
    enc, dec = Encoder(6, SMALL).eval(), FiLMDecoder(6, SMALL).eval()
    h = torch.randn(10, 16)
    err = error_matrix(enc, dec, h, 6, batch_size=3)
    with torch.no_grad():
        loop = torch.stack([l1(h, dec(enc(h), torch.full((10,), c))) for c in range(6)], 1)
    assert err.dtype == torch.float32 and torch.allclose(err, loop, atol=1e-6)


def test_match_beats_nonmatch_after_training(space):
    """On clustered data, true-class errors end up below wrong-class errors."""
    h, y = _clusters()
    enc, dec = train_autoencoder(h, y, space, SMALL)
    err = error_matrix(enc, dec, h, 6)
    match = err[torch.arange(len(y)), y]
    wrong = err.clone()
    wrong[torch.arange(len(y)), y] = float("inf")
    assert match.mean() < wrong.min(1).values.mean()


def test_default_config_builds_the_original_architecture():
    """n_layers = 1 is the guide's 768 -> 256 -> 64 encoder and 64 -> 256 -> 768 decoder, same keys and size."""
    from torch import nn
    cfg = AEConfig()
    assert (cfg.hidden, cfg.code, cfg.n_layers) == (256, 64, 1)
    assert (cfg.w_match, cfg.w_other, cfg.w_sibling) == (0.9, 0.05, 0.05)
    enc, dec = Encoder(72, cfg), FiLMDecoder(72, cfg)
    ref_enc = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 64))
    ref_dec = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 768))
    for net, ref in ((enc.net, ref_enc), (dec.net, ref_dec)):
        assert [type(m) for m in net] == [type(m) for m in ref]
        assert {k: v.shape for k, v in net.state_dict().items()} == {k: v.shape for k, v in ref.state_dict().items()}
    n_enc = sum(p.numel() for p in enc.parameters())
    n_dec = sum(p.numel() for p in dec.parameters())
    assert n_enc == (768 * 256 + 256) + (256 * 64 + 64) + (64 * 72 + 72)
    assert n_dec == 2 * (72 * 64 + 64) + (64 * 256 + 256) + (256 * 768 + 768)
    # Same seed, same initial weights as the original nn.Sequential construction.
    torch.manual_seed(0)
    a = Encoder(72, cfg).net.state_dict()
    torch.manual_seed(0)
    b = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 64)).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in b)


def test_n_layers_adds_hidden_layers():
    cfg = AEConfig(n_layers=2)
    enc, dec = Encoder(72, cfg), FiLMDecoder(72, cfg)
    base = sum(p.numel() for p in Encoder(72).parameters())
    assert sum(p.numel() for p in enc.parameters()) == base + 256 * 256 + 256
    assert sum(isinstance(m, torch.nn.Linear) for m in dec.net) == 3
    z = torch.randn(5, 64)
    assert dec(z, torch.zeros(5, dtype=torch.long)).shape == (5, 768)
    with pytest.raises(ValueError):
        Encoder(72, AEConfig(n_layers=0))


def test_epoch_callbacks_fire_once_per_epoch_and_parts_add_up(space):
    h, y = _clusters()
    cfg = AEConfig(dim=16, hidden=32, code=8, epochs_stage1=4, epochs_stage2=3, batch_size=64)
    s1, s2 = [], []
    enc = train_stage1(h, y, space, cfg, on_epoch_end=lambda e, st: s1.append((e, st)))
    train_stage2(enc, h, y, space, cfg, on_epoch_end=lambda e, st: s2.append((e, st)))
    assert [e for e, _ in s1] == list(range(4)) and [e for e, _ in s2] == list(range(3))
    for _, st in s1:
        assert set(st) == {"stage1/ce", "stage1/train_acc"} and np.isfinite(list(st.values())).all()
        assert 0 <= st["stage1/train_acc"] <= 1
    assert s1[-1][1]["stage1/ce"] < s1[0][1]["stage1/ce"]
    for _, st in s2:
        assert set(st) == {"stage2/loss", "stage2/match", "stage2/other", "stage2/sibling"}
        assert np.isfinite(list(st.values())).all()
        assert st["stage2/loss"] == pytest.approx(st["stage2/match"] + st["stage2/other"] + st["stage2/sibling"],
                                                  rel=1e-6)


def test_callback_does_not_change_training(space):
    h, y = _clusters()
    cfg = AEConfig(dim=16, hidden=32, code=8, epochs_stage1=3, epochs_stage2=3, batch_size=64)
    e1, d1 = train_autoencoder(h, y, space, cfg)
    e2, d2 = train_autoencoder(h, y, space, cfg, on_epoch_end=lambda e, st: None)
    for a, b in ((e1, e2), (d1, d2)):
        assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_fit_novelty_logs_final_curves_and_fold_summaries(space):
    from nndl.evt import fit_novelty
    h, y = _clusters()
    cfg = AEConfig(dim=16, hidden=32, code=8, epochs_stage1=2, epochs_stage2=3, batch_size=64)
    calls = []
    nov = fit_novelty(h, y.numpy(), space, cfg, k=2, on_epoch_end=lambda e, st: calls.append(st))
    assert len(calls) == 2 + 3  # final model only: stage-1 and stage-2 epochs
    assert {"fold0/stage2/loss", "fold1/stage2/loss", "folds_mean/stage2/loss", "final/stage2/loss",
            "folds_mean/stage1/ce", "final/stage1/train_acc"} <= set(nov.fit_log)
    assert nov.fit_log["final/stage2/loss"] == calls[-1]["stage2/loss"]
    assert fit_novelty(h, y.numpy(), space, cfg, k=2).fit_log == {}


def test_epoch_logger_uses_its_own_step():
    from nndl.tracking import epoch_logger, history_logger

    class FakeRun:
        def __init__(self):
            self.logged, self.metrics = [], []

        def define_metric(self, name, step_metric=None):
            self.metrics.append((name, step_metric))

        def log(self, d):
            self.logged.append(d)

    run = FakeRun()
    cb = epoch_logger(run, "ae/")
    cb(0, {"stage1/ce": 1.0})
    cb(0, {"stage2/loss": 0.5})
    assert run.logged == [{"ae/stage1/ce": 1.0, "ae/step": 0}, {"ae/stage2/loss": 0.5, "ae/step": 1}]
    assert ("ae/*", "ae/step") in run.metrics
    hist = history_logger()
    hist(0, {"stage1/ce": 2.0})
    run2 = FakeRun()
    hist.replay(run2, "ae_rot0/")
    assert run2.logged == [{"ae_rot0/stage1/ce": 2.0, "ae_rot0/step": 0}]
