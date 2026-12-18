"""Write the leaderboard CSV keyed by file name, and check it before upload."""
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from nndl.classes import NOVEL_SUB, NOVEL_SUPER

N_TEST = 11180
HEADER = ["image", "superclass_index", "subclass_index"]


def write_csv(filenames: Sequence[str], sup: np.ndarray, sub: np.ndarray, path: Path) -> None:
    """Write one row per file name, ordered 0.jpg..11179.jpg; prediction i belongs to filenames[i]."""
    df = pd.DataFrame({"image": list(filenames), "superclass_index": np.asarray(sup, dtype=int),
                       "subclass_index": np.asarray(sub, dtype=int)})
    df = df.iloc[np.argsort([int(Path(f).stem) for f in df.image], kind="stable")]
    df.to_csv(path, index=False)


def check_csv(path: Path, sub2super: np.ndarray) -> list[str]:
    """Every rule the file breaks, as messages; an empty list means it is valid."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != HEADER:
        return [f"header is {list(df.columns)}, expected {HEADER}"]
    errors = []
    if len(df) != N_TEST:
        errors.append(f"{len(df)} rows, expected {N_TEST}")
    if df.image.duplicated().any():
        errors.append(f"{df.image.duplicated().sum()} duplicated file names")
    expected = {f"{i}.jpg" for i in range(N_TEST)}
    if set(df.image) != expected:
        errors.append(f"{len(expected - set(df.image))} files missing, {len(set(df.image) - expected)} unexpected")
    cols = ["superclass_index", "subclass_index"]
    not_int = ~df[cols].apply(lambda c: c.str.fullmatch(r"\d+")).all(axis=1)
    if not_int.any():
        return errors + [f"{not_int.sum()} rows with non-integer indices"]
    sup, sub = df.superclass_index.astype(int).to_numpy(), df.subclass_index.astype(int).to_numpy()
    if ((sup < 0) | (sup > NOVEL_SUPER)).any():
        errors.append("superclass_index outside 0-3")
    if ((sub < 0) | (sub > NOVEL_SUB)).any():
        errors.append("subclass_index outside 0-87")
    if ((sup == NOVEL_SUPER) & (sub != NOVEL_SUB)).any():
        errors.append("novel super-class with a known sub-class")
    known = (sub >= 0) & (sub < NOVEL_SUB)
    if (sub2super[sub[known]] != sup[known]).any():
        errors.append("known sub-class under a different super-class")
    return errors
