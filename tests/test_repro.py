"""Seeding, repeatable training and feature extraction, and run metadata."""
import random
import re

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from nndl.backbones import extract_features
from nndl.seed import make_generator, run_metadata, set_seed
from nndl.train_classifier import ProbeConfig, train_probe


def test_set_seed_repeats_draws():
    """set_seed makes Python, NumPy and PyTorch draws repeat."""
    def draw():
        return random.random(), float(np.random.rand()), float(torch.rand(1))
    set_seed(3)
    a = draw()
    set_seed(3)
    assert draw() == a


def test_generator_repeats_shuffle():
    """Two generators with one seed give the same permutation."""
    assert torch.equal(torch.randperm(50, generator=make_generator(0)),
                       torch.randperm(50, generator=make_generator(0)))


def test_probe_training_repeats():
    """Two probe trainings with one seed give identical weights."""
    g = torch.Generator().manual_seed(0)
    feats, y = torch.randn(100, 8, generator=g), torch.randint(0, 4, (100,), generator=g)
    cfg = ProbeConfig(epochs=5, batch_size=16, seed=7)
    a = train_probe(feats, y, 4, cfg, feats.mean(0), feats.std(0))
    b = train_probe(feats, y, 4, cfg, feats.mean(0), feats.std(0))
    assert all(torch.equal(u, v) for u, v in zip(a.state_dict().values(), b.state_dict().values()))


def test_extract_features_is_deterministic_and_harmless():
    """Extraction runs in eval mode, repeats exactly, keeps file order, and leaves the model as it was."""
    model = nn.Sequential(nn.Flatten(), nn.Linear(12, 5), nn.Dropout(0.5)).train()
    before = [p.clone() for p in model.parameters()]
    items = [(torch.randn(3, 2, 2), 0, 0, f"{i}.jpg") for i in range(10)]
    loader = DataLoader(items, batch_size=4)
    f1, n1 = extract_features(model, loader)
    f2, n2 = extract_features(model, loader)
    assert torch.equal(f1, f2) and list(n1) == [f"{i}.jpg" for i in range(10)] == list(n2)
    assert model.training and all(torch.equal(p, q) for p, q in zip(before, model.parameters()))


def test_run_metadata():
    """Run records hold the seed, the git commit and the splits hash."""
    meta = run_metadata(5, "ab" * 32)
    assert meta["seed"] == 5 and meta["splits_hash"] == "ab" * 32
    assert re.fullmatch(r"[0-9a-f]{40}", meta["git_commit"])
