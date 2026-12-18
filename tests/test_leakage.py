"""No statistic, model or threshold sees rows it must not: validation, held-out folds or held-out super-classes."""
import numpy as np
import torch

from nndl import autoencoder, evt
from nndl.autoencoder import AEConfig, train_stage1, train_stage2
from nndl.classes import ClassSpace
from nndl.evt import fit_novelty, oof_errors
from nndl.head import feature_stats

SMALL = AEConfig(dim=16, hidden=32, code=8, epochs_stage1=2, epochs_stage2=2, batch_size=32)


def _clusters(space, n_per=20, dim=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(space.n, dim, generator=g) * 3
    y = torch.arange(space.n).repeat_interleave(n_per)
    return centers[y] + 0.3 * torch.randn(len(y), dim, generator=g), y


def test_feature_stats_use_only_given_rows():
    """Standardisation statistics ignore every row outside the training indices."""
    feats = torch.randn(10, 4)
    feats[5:] = float("nan")
    mean, std = feature_stats(feats, np.arange(5))
    assert torch.isfinite(mean).all() and torch.isfinite(std).all()
    assert torch.allclose(mean, feats[:5].mean(0))


def test_oof_models_never_score_their_training_rows(monkeypatch, sub2super, toy_subs):
    """Each out-of-fold autoencoder scores only rows it did not train on, and every row once."""
    space = ClassSpace(toy_subs, sub2super)
    y = np.repeat(np.arange(6), 10)
    h = torch.zeros(60, 16)
    h[:, 0] = torch.arange(60, dtype=torch.float32)
    trained, scored = [], []

    def fake_train(hh, yy, sp, cfg):
        trained.append(set(hh[:, 0].long().tolist()))
        return ("enc", len(trained) - 1), "dec"

    def fake_err(enc, dec, hh, n_classes, batch_size=1024):
        scored.append((enc[1], set(hh[:, 0].long().tolist())))
        return torch.zeros(len(hh), n_classes)

    for mod in (autoencoder, evt):
        monkeypatch.setattr(mod, "train_autoencoder", fake_train, raising=False)
        monkeypatch.setattr(mod, "error_matrix", fake_err, raising=False)
    err = oof_errors(h, y, space, SMALL, k=5, seed=0)
    assert err.shape == (60, 6) and len(trained) == 5
    for model, rows in scored:
        assert not rows & trained[model]
    all_rows = [r for _, rows in scored for r in rows]
    assert sorted(all_rows) == list(range(60))


def test_sampler_pool_is_only_the_training_rows(monkeypatch, sub2super, toy_subs):
    """Stage 2 draws non-match targets only from the features it was given."""
    space = ClassSpace(toy_subs, sub2super)
    h, y = _clusters(space)
    pools = []
    real = autoencoder.sample_nonmatch

    def spy(yy, pool_y, sp, rng):
        pools.append(len(pool_y))
        return real(yy, pool_y, sp, rng)

    monkeypatch.setattr(autoencoder, "sample_nonmatch", spy)
    train_stage2(train_stage1(h, y, space, SMALL), h, y, space, SMALL)
    assert pools and set(pools) == {len(h)}


def test_rotation_novelty_model_knows_only_two_super_classes(sub2super):
    """A rotation's novelty model has sub-class thresholds only for the super-classes it trained on."""
    space = ClassSpace(np.r_[np.flatnonzero(sub2super == 0)[:3], np.flatnonzero(sub2super == 1)[:3]], sub2super)
    h, y = _clusters(space)
    model = fit_novelty(h, y.numpy(), space, SMALL, k=2)
    assert set(model.tau_sub) == {0, 1}
