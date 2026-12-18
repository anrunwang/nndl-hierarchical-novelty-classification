"""Seeded train, validation, hidden-class, final and rotation splits, saved as splits.json."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from nndl import paths
from nndl.classes import N_SUB, ClassSpace

HIDDEN_MIX = {0: (1, 4), 1: (2, 3), 2: (3, 2)}
GROUP_A_PER_SUPER = 3
VAL_FRAC = 0.10


def _by_number(files) -> list[str]:
    return sorted(files, key=lambda f: int(Path(f).stem))


def make_splits(seed: int = 0) -> dict:
    """Every split as lists of file names: seed, hidden_subs_a/b, train, seen_val_a/b, hidden_a/b,
    final_train, final_holdout, rotation {"0"|"1"|"2": {train, seen, novel}}, s1_rotation_super."""
    table = pd.read_csv(paths.TRAIN_CSV)
    rng = np.random.default_rng(seed)
    sizes = table.subclass_index.value_counts().sort_index()
    sub2super = table.groupby("subclass_index").superclass_index.first().sort_index().to_numpy()

    hidden_a, hidden_b = [], []
    for s, (n_large, n_small) in HIDDEN_MIX.items():
        subs = np.flatnonzero(sub2super == s)
        large = [c for c in subs if sizes[c] >= 100]
        small = [c for c in subs if sizes[c] < 100]
        picked = rng.permutation(np.r_[rng.choice(large, n_large, replace=False),
                                       rng.choice(small, n_small, replace=False)])
        hidden_a += sorted(int(c) for c in picked[:GROUP_A_PER_SUPER])
        hidden_b += sorted(int(c) for c in picked[GROUP_A_PER_SUPER:])

    sets = {k: [] for k in ["train", "seen_val_a", "seen_val_b", "hidden_a", "hidden_b"]}
    final_extra = []
    for c in range(N_SUB):
        files = list(rng.permutation(_by_number(table.image[table.subclass_index == c])))
        n_val = round(VAL_FRAC * len(files))
        if c in hidden_a or c in hidden_b:
            sets["hidden_a" if c in hidden_a else "hidden_b"] += files
            final_extra += files[:n_val]
        else:
            n_a = math.ceil(n_val / 2)
            sets["seen_val_a"] += files[:n_a]
            sets["seen_val_b"] += files[n_a:n_val]
            sets["train"] += files[n_val:]
    sets = {k: _by_number(v) for k, v in sets.items()}

    holdout = set(sets["seen_val_a"]) | set(sets["seen_val_b"]) | set(final_extra)
    super_of = dict(zip(table.image, table.superclass_index))
    seen_val = sets["seen_val_a"] + sets["seen_val_b"]
    rotation = {str(s): {"train": [f for f in sets["train"] if super_of[f] != s],
                         "seen": _by_number(f for f in seen_val if super_of[f] != s),
                         "novel": _by_number(table.image[table.superclass_index == s])}
                for s in range(3)}
    return {"seed": seed, "hidden_subs_a": hidden_a, "hidden_subs_b": hidden_b, **sets,
            "final_train": _by_number(set(table.image) - holdout), "final_holdout": _by_number(holdout),
            "rotation": rotation, "s1_rotation_super": int(rng.integers(3))}


def splits_hash(splits: dict) -> str:
    """sha256 of the splits as canonical JSON, ignoring any stored "hash" key."""
    body = {k: v for k, v in splits.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_splits(splits: dict, path: Path) -> str:
    """Write splits with their hash added under "hash"; return the hash."""
    h = splits_hash(splits)
    Path(path).write_text(json.dumps({**splits, "hash": h}, sort_keys=True))
    return h


def load_splits(path: Path, expect_hash: str | None = None) -> dict:
    """Read splits, check the stored hash, and check it equals expect_hash when given."""
    splits = json.loads(Path(path).read_text())
    h = splits_hash(splits)
    if splits.get("hash") != h:
        raise ValueError(f"{path} does not match its stored hash")
    if expect_hash is not None and expect_hash != h:
        raise ValueError(f"{path} has hash {h}, expected {expect_hash}")
    return splits


def known_space(splits: dict, sub2super: np.ndarray, which: str = "main") -> ClassSpace:
    """Class space of a model: "main" (72 seen), "final" (87) or "rotation:<s>" (48)."""
    if which == "final":
        return ClassSpace(np.arange(N_SUB), sub2super)
    hidden = set(splits["hidden_subs_a"]) | set(splits["hidden_subs_b"])
    seen = [c for c in range(N_SUB) if c not in hidden]
    if which == "main":
        return ClassSpace(seen, sub2super)
    s = int(which.split(":")[1])
    return ClassSpace([c for c in seen if sub2super[c] != s], sub2super)
