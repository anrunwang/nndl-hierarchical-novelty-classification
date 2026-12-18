"""Seeding for Python, NumPy, PyTorch and DataLoader workers, plus run metadata."""
import random
import subprocess

import numpy as np
import torch

from nndl import paths


def set_seed(seed: int) -> None:
    """Seed Python's random, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_generator(seed: int) -> torch.Generator:
    """A torch.Generator seeded for DataLoader shuffling."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def worker_init_fn(worker_id: int) -> None:
    """Seed Python and NumPy in a DataLoader worker from PyTorch's per-worker seed."""
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def run_metadata(seed: int, splits_hash: str) -> dict:
    """Record of a run's seed, git commit and splits hash."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.ROOT, capture_output=True,
                            text=True, check=True).stdout.strip()
    return {"seed": seed, "git_commit": commit, "splits_hash": splits_hash}
