"""Linear head, super-class sums, the dropout proposition, parameter groups and LP-FT start."""
import itertools

import numpy as np
import torch
from torch import nn

from nndl.classes import ClassSpace
from nndl.head import LinearHead, super_probs
from nndl.train_classifier import Classifier, ProbeConfig, lp_ft_model, param_groups, train_probe


def _head(dropout=0.0, dim=8, n=6):
    g = torch.Generator().manual_seed(0)
    return LinearHead(dim, n, torch.randn(dim, generator=g), torch.rand(dim, generator=g) + 0.5, dropout)


def test_super_probs_sum(sub2super, toy_subs):
    """Super-class probabilities are sums of their sub-classes and total 1."""
    m = ClassSpace(toy_subs, sub2super).sub2super_matrix()
    p = torch.softmax(torch.randn(5, 6), 1)
    sp = super_probs(p, m)
    supers = torch.as_tensor(sub2super[np.sort(toy_subs)])
    assert torch.allclose(sp.sum(1), torch.ones(5))
    for s in range(3):
        assert torch.allclose(sp[:, s], p[:, supers == s].sum(1))


def test_head_standardises_then_linear():
    """In eval mode the head is Linear((h - mean) / std)."""
    head = _head(dropout=0.5).eval()
    h = torch.randn(4, 8)
    assert torch.allclose(head(h), head.linear((h - head.mean) / head.std), atol=1e-6)


def test_fold_matches_head():
    """The folded linear layer on raw h equals the head in eval mode."""
    head = _head(dropout=0.5).eval()
    h = torch.randn(16, 8)
    assert torch.allclose(head.fold()(h), head(h), atol=1e-5)


def test_dropout_proposition_all_masks():
    """Weight scaling equals the normalised geometric mean over all 1,024 masks of a 10-feature head."""
    g = torch.Generator().manual_seed(0)
    d, c, r = 10, 4, 0.5
    w = torch.randn(c, d, generator=g, dtype=torch.float64)
    b = torch.randn(c, generator=g, dtype=torch.float64)
    h = torch.randn(d, generator=g, dtype=torch.float64)
    masks = torch.tensor(list(itertools.product([0.0, 1.0], repeat=d)), dtype=torch.float64)
    pr = r ** masks.sum(1) * (1 - r) ** (d - masks.sum(1))
    logp = torch.log_softmax((masks * h) @ w.T / r + b, 1)
    geo = torch.softmax((pr[:, None] * logp).sum(0), 0)
    assert torch.allclose(geo, torch.softmax(w @ h + b, 0), atol=1e-12)


def test_dropout_sits_before_linear():
    """Averaged train-mode logits approach the eval logits, as dropout directly before the linear layer implies."""
    torch.manual_seed(0)
    head = _head(dropout=0.5)
    h = torch.randn(1, 8)
    mc = torch.stack([head.train()(h) for _ in range(20000)]).mean(0)
    assert torch.allclose(mc, head.eval()(h), atol=0.05)


def test_param_groups():
    """Every parameter is in one group; biases and norms get no decay; rates follow backbone vs head."""
    model = Classifier(nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8)), _head())
    groups = param_groups(model, backbone_lr=1e-5, head_lr=1e-4, weight_decay=0.05)
    seen = [p for g in groups for p in g["params"]]
    assert len(seen) == len({id(p) for p in seen}) == sum(1 for p in model.parameters() if p.requires_grad)
    bb = {id(p) for p in model.backbone.parameters()}
    for g in groups:
        for p in g["params"]:
            assert g["lr"] == (1e-5 if id(p) in bb else 1e-4)
            assert g["weight_decay"] == (0.0 if p.ndim <= 1 else 0.05)


def test_lp_ft_starts_from_probe():
    """LP-FT phase 2 starts with exactly the probe's logits."""
    backbone = nn.Sequential(nn.Linear(4, 8), nn.ReLU()).eval()
    probe = _head().eval()
    x = torch.randn(10, 4)
    model = lp_ft_model(backbone, probe).eval()
    assert torch.allclose(model(x), probe(backbone(x)), atol=1e-5)


def test_probe_overfits_separable_points():
    """A probe reaches 100% training accuracy on 64 well-separated points."""
    g = torch.Generator().manual_seed(0)
    y = torch.arange(64) % 4
    feats = torch.randn(64, 8, generator=g) * 0.1 + torch.eye(4, 8)[y] * 5
    head = train_probe(feats, y, 4, ProbeConfig(epochs=100, batch_size=16, lr=1e-2, weight_decay=0.0),
                       feats.mean(0), feats.std(0))
    assert (head.eval()(feats).argmax(1) == y).all()
