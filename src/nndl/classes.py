"""Class mappings: sub-class to super-class, and contiguous index spaces for each model."""
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from nndl import paths

N_SUB = 87
N_SUPER = 3
NOVEL_SUB = 87
NOVEL_SUPER = 3


@dataclass(frozen=True)
class Classes:
    """Sub-class and super-class names plus the sub-class to super-class map, from the data CSVs."""
    sub2super: np.ndarray
    sub_names: list[str]
    super_names: list[str]


def load_classes() -> Classes:
    """Read the mapping CSVs and the training table into a Classes record."""
    table = pd.read_csv(paths.TRAIN_CSV)
    sub2super = table.groupby("subclass_index").superclass_index.first().sort_index().to_numpy()
    subs = pd.read_csv(paths.SUB_MAP_CSV).set_index("index")["class"]
    supers = pd.read_csv(paths.SUPER_MAP_CSV).set_index("index")["class"]
    return Classes(sub2super, [subs[i] for i in range(N_SUB)], [supers[i] for i in range(N_SUPER)])


def labels(table: pd.DataFrame, files) -> tuple[np.ndarray, np.ndarray]:
    """Read both label levels in the requested filename order, including repeated filenames."""
    rows = table.loc[list(files)]
    return rows.superclass_index.to_numpy(), rows.subclass_index.to_numpy()


class ClassSpace:
    """The known sub-classes of one model, indexed 0..n-1 in sorted order of their original ids."""

    def __init__(self, known_subs: Sequence[int], sub2super: np.ndarray):
        self._known = np.sort(np.asarray(known_subs, dtype=int))
        self._sub2super = np.asarray(sub2super, dtype=int)
        self._index = {int(s): i for i, s in enumerate(self._known)}
        self._supers = self._sub2super[self._known]

    @property
    def n(self) -> int:
        """Number of known sub-classes."""
        return len(self._known)

    @property
    def known_subs(self) -> np.ndarray:
        """Original sub-class ids, sorted; position i is contiguous index i."""
        return self._known

    def to_contig(self, subs: np.ndarray) -> np.ndarray:
        """Map original sub-class ids to contiguous indices; unknown ids raise KeyError."""
        return np.array([self._index[int(s)] for s in np.atleast_1d(subs)], dtype=int)

    def to_orig(self, idx: np.ndarray) -> np.ndarray:
        """Map contiguous indices back to original sub-class ids."""
        return self._known[np.asarray(idx, dtype=int)]

    def super_of(self, idx: np.ndarray) -> np.ndarray:
        """Super-class of each contiguous index."""
        return self._supers[np.asarray(idx, dtype=int)]

    def subs_in_super(self, s: int) -> np.ndarray:
        """Contiguous indices of the known sub-classes in super-class s."""
        return np.flatnonzero(self._supers == s)

    def sub2super_matrix(self) -> torch.Tensor:
        """Fixed 0/1 matrix of shape (n, 3) that sums sub-class probabilities into super-classes."""
        m = torch.zeros(self.n, N_SUPER)
        m[torch.arange(self.n), torch.as_tensor(self._supers)] = 1.0
        return m

    def super_probabilities(self, probabilities: np.ndarray) -> np.ndarray:
        """Sum the probabilities assigned to each superclass."""
        return probabilities @ self.sub2super_matrix().numpy()

    def subclass_mask(self, superclass: np.ndarray) -> np.ndarray:
        """For each image, select the contiguous subclasses belonging to its predicted superclass."""
        return self._supers[None, :] == superclass[:, None]
