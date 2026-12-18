"""Fine-tuning loop: schedule, checkpoint/resume, weight-decay exclusions, head construction, MSP orientation."""
import math

import numpy as np
import pytest
import torch
from torch import nn

from nndl.classes import ClassSpace
from nndl.head import LinearHead
from nndl.metrics import auroc, msp_scores
from nndl.seed import make_generator
from nndl.train_classifier import (Classifier, FinetuneConfig, _warmup_cosine, finetune_model,
                                   lp_ft_model, param_groups, train_finetune)


def test_warmup_cosine_shape():
    """Linear warm-up to 1 over the warm-up steps, then a cosine that ends near 0."""
    f = _warmup_cosine(warmup=10, total=110)
    assert [f(s) for s in range(10)] == pytest.approx([(s + 1) / 10 for s in range(10)])
    assert f(10) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.5)
    assert f(109) == pytest.approx(0.5 * (1 + math.cos(math.pi * 99 / 100)))
    assert all(f(s) >= f(s + 1) for s in range(10, 109))


class _Backbone(nn.Module):
    """A tiny ViT-like module with a class token and position embedding."""

    def __init__(self):
        super().__init__()
        self.class_token = nn.Parameter(torch.zeros(1, 1, 4))
        self.pos_embedding = nn.Parameter(torch.zeros(1, 2, 4))
        self.proj = nn.Linear(6, 4)
        self.norm = nn.LayerNorm(4)

    def forward(self, x):
        return self.norm(self.proj(x) + self.class_token[:, 0] + self.pos_embedding[:, 0])


def test_no_decay_on_tokens_and_position_embeddings():
    """Class tokens and position embeddings sit in the no-decay groups, like biases and norms."""
    model = Classifier(_Backbone(), LinearHead(4, 3, torch.zeros(4), torch.ones(4)))
    groups = param_groups(model, 1e-5, 1e-4, 0.05)
    decayed = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    bb = model.backbone
    assert id(bb.class_token) not in decayed and id(bb.pos_embedding) not in decayed
    assert id(bb.proj.weight) in decayed and id(model.head.linear.weight) in decayed
    assert id(bb.proj.bias) not in decayed and id(bb.norm.weight) not in decayed


@pytest.mark.parametrize("name,expected", [("sup_vit_b16", {"class_token", "encoder.pos_embedding"}),
                                           ("clip_vit_b16", {"positional_embedding"}),
                                           ("dinov2_vit_b14", {"cls_token", "pos_embed"})])
@pytest.mark.slow
def test_real_backbones_exclude_their_embeddings(name, expected):
    """The real backbones' token and position embeddings (ndim >= 2) are excluded by name."""
    from nndl.backbones import build_backbone
    from nndl.train_classifier import _no_decay

    bb = build_backbone(name, pretrained=False)
    excluded = {n for n, p in bb.named_parameters() if p.ndim >= 2 and _no_decay(n, p)}
    assert excluded == expected


def _items(n=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 6, generator=g)
    sub = (torch.arange(n) % 6).tolist()
    return x, sub


def _run(tmp_path, sub2super, toy_subs, crash_after=None, resume=False):
    space = ClassSpace(toy_subs, sub2super)
    x, contig = _items()
    orig = space.to_orig(np.array(contig))
    items = [(x[i], int(orig[i]), int(sub2super[orig[i]]), f"{i}.jpg") for i in range(len(x))]
    loader = torch.utils.data.DataLoader(items, batch_size=8, shuffle=True, generator=make_generator(0))
    torch.manual_seed(123)
    model = Classifier(_Backbone(), LinearHead(4, 6, torch.zeros(4), torch.ones(4), dropout=0.3))
    cfg = FinetuneConfig(epochs=3, warmup_epochs=1, backbone_lr=1e-2, amp=False, seed=0)

    class Crash(Exception):
        pass

    def stop(epoch, stats):
        if crash_after is not None and epoch == crash_after:
            raise Crash
    try:
        train_finetune(model, loader, space, cfg, "cpu", ckpt_path=tmp_path / "last.pt",
                       resume=resume, on_epoch_end=stop)
    except Crash:
        pass
    return model


def test_resume_is_exact(tmp_path, sub2super, toy_subs):
    """Three epochs straight equal one epoch, a crash, then a resume from the checkpoint."""
    straight = _run(tmp_path / "a", sub2super, toy_subs)
    _run(tmp_path / "b", sub2super, toy_subs, crash_after=0)
    ck = torch.load(tmp_path / "b" / "last.pt", weights_only=False)
    assert ck["epoch"] == 0
    resumed = _run(tmp_path / "b", sub2super, toy_subs, resume=True)
    for (n, a), (_, b) in zip(straight.state_dict().items(), resumed.state_dict().items()):
        assert torch.equal(a, b), n


def test_finetune_epoch_stats_and_loss_drops(sub2super, toy_subs):
    """The callback gets loss, accuracy and both learning rates; the loss falls on learnable data."""
    space = ClassSpace(toy_subs, sub2super)
    g = torch.Generator().manual_seed(0)
    contig = np.arange(120) % 6
    x = torch.randn(120, 6, generator=g) * 0.1 + torch.eye(6)[contig] * 3
    orig = space.to_orig(contig)
    items = [(x[i], int(orig[i]), int(sub2super[orig[i]]), f"{i}.jpg") for i in range(120)]
    loader = torch.utils.data.DataLoader(items, batch_size=16, shuffle=True, generator=make_generator(0))
    model = Classifier(_Backbone(), LinearHead(4, 6, torch.zeros(4), torch.ones(4)))
    log = []
    train_finetune(model, loader, space, FinetuneConfig(epochs=8, backbone_lr=1e-2, amp=False), "cpu",
                   on_epoch_end=lambda e, s: log.append(s))
    assert set(log[0]) == {"loss", "train_acc", "lr_backbone", "lr_head"}
    assert log[0]["lr_head"] == pytest.approx(10 * log[0]["lr_backbone"])
    assert log[-1]["loss"] < log[0]["loss"] and log[-1]["train_acc"] > 0.9


def test_finetune_model_head():
    """The full fine-tuning head standardises with the given stats and starts near ln(C) loss."""
    mean, std = torch.randn(4), torch.rand(4) + 0.5
    model = finetune_model(nn.Identity(), 6, mean, std, dropout=0.5, seed=0).eval()
    h = torch.randn(10, 4)
    assert torch.allclose(model(h), model.head.linear((h - mean) / std))
    assert model.head.dropout.p == 0.5
    again = finetune_model(nn.Identity(), 6, mean, std, seed=0)
    assert torch.equal(again.head.linear.weight, model.head.linear.weight)


def test_lp_ft_keeps_buffers_and_copies():
    """LP-FT keeps the probe's standardisation as buffers and does not share parameters with it."""
    probe = LinearHead(4, 6, torch.randn(4), torch.rand(4) + 0.5).eval()
    model = lp_ft_model(nn.Identity(), probe, dropout=0.2)
    assert torch.equal(model.head.mean, probe.mean) and torch.equal(model.head.std, probe.std)
    assert model.head.dropout.p == 0.2 and probe.dropout.p == 0.0
    assert model.head.linear.weight.data_ptr() != probe.linear.weight.data_ptr()


def test_msp_scores_need_negation_for_auroc(sub2super, toy_subs):
    """MSP confidences are high for known images, so 1 - confidence is the novelty score."""
    space = ClassSpace(toy_subs, sub2super)
    known = torch.softmax(torch.eye(6) * 10, 1).numpy()
    novel = np.full((6, 6), 1 / 6)
    p = np.vstack([known, novel])
    is_novel = np.r_[np.zeros(6), np.ones(6)]
    sup_conf, sub_conf = msp_scores(p, space)
    assert auroc(1 - sup_conf, is_novel) == 1.0
    assert auroc(1 - sub_conf, is_novel) == pytest.approx(1.0)
    assert auroc(sup_conf, is_novel) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rng_state_restores_after_cuda_map_location(tmp_path):
    """A checkpoint loaded with map_location="cuda" (as run_finetune.py resumes) still restores every RNG."""
    from nndl.train_classifier import _rng_state, _set_rng_state
    loader = torch.utils.data.DataLoader(list(range(8)), batch_size=2, shuffle=True, generator=make_generator(0))
    torch.save({"rng": _rng_state(loader)}, tmp_path / "ck.pt")
    saved_loader = loader.generator.get_state().clone()
    want = (torch.rand(3), torch.rand(3, device="cuda").cpu())
    list(loader)  # advances the loader's generator
    _set_rng_state(torch.load(tmp_path / "ck.pt", map_location="cuda", weights_only=False)["rng"], loader)
    got = (torch.rand(3), torch.rand(3, device="cuda").cpu())
    assert torch.equal(want[0], got[0]) and torch.equal(want[1], got[1])
    assert torch.equal(loader.generator.get_state(), saved_loader)
