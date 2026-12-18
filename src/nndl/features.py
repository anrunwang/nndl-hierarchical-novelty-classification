"""Backbone features for every training and test image, cached on disk by backbone, checkpoint,
transform and splits hash."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from nndl import paths
from nndl.backbones import extract_features
from nndl.data import ImageSet, build_transform, make_loader
from nndl.submission import N_TEST

FEATURE_DIR = paths.ROOT / "outputs" / "features"


def train_files() -> list[str]:
    """All 6,288 training file names in numeric order."""
    return sorted(pd.read_csv(paths.TRAIN_CSV).image, key=lambda f: int(Path(f).stem))


def test_files() -> list[str]:
    """All 11,180 test file names in numeric order."""
    return [f"{i}.jpg" for i in range(N_TEST)]


@dataclass
class FeatureCache:
    """Features of all training and test images, with row lookup by file name."""
    train: torch.Tensor
    train_files: list[str]
    test: torch.Tensor
    test_files: list[str]
    key: dict

    def __post_init__(self):
        self._row = {f: i for i, f in enumerate(self.train_files)}

    def rows(self, files) -> np.ndarray:
        """Row indices into self.train for the given training file names."""
        return np.array([self._row[f] for f in files], dtype=int)

    def of(self, files) -> torch.Tensor:
        """Training-image features for the given file names, in that order."""
        return self.train[torch.as_tensor(self.rows(files))]


def cache_path(backbone: str, ckpt_tag: str, transform_tag: str, splits_hash: str) -> Path:
    """File for one (backbone, checkpoint, transform, splits) combination."""
    key = json.dumps([backbone, ckpt_tag, transform_tag, splits_hash])
    return FEATURE_DIR / f"{backbone}__{ckpt_tag}__{hashlib.sha1(key.encode()).hexdigest()[:12]}.pt"


def compute_features(model: nn.Module, backbone: str, device: str, batch_size: int = 256,
                     num_workers: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """Eval-transform features (fp32) of every training and test image, in numeric file order."""
    tf = build_transform(backbone, aug=False)
    out = []
    for files, root in ((train_files(), paths.TRAIN_DIR), (test_files(), paths.TEST_DIR)):
        loader = make_loader(ImageSet(files, root, tf), batch_size, shuffle=False, seed=0,
                             num_workers=num_workers)
        feats, names = extract_features(model.to(device), loader, device)
        assert names == files
        out.append(feats)
    return out[0], out[1]


def load_or_compute(model_fn, backbone: str, ckpt_tag: str, splits_hash: str, device: str,
                    transform_tag: str = "eval") -> FeatureCache:
    """Cached features, computing them with model_fn() the first time."""
    path = cache_path(backbone, ckpt_tag, transform_tag, splits_hash)
    key = {"backbone": backbone, "ckpt": ckpt_tag, "transform": transform_tag, "splits_hash": splits_hash}
    if path.exists():
        d = torch.load(path, weights_only=False)
        assert d["key"] == key, (d["key"], key)
    else:
        tr, te = compute_features(model_fn(), backbone, device)
        d = {"train": tr, "train_files": train_files(), "test": te, "test_files": test_files(), "key": key}
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(d, path)
    return FeatureCache(d["train"], d["train_files"], d["test"], d["test_files"], d["key"])
