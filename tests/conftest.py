"""Shared fixtures read straight from the CSVs, so they do not depend on the code under test."""
import numpy as np
import pandas as pd
import pytest

from nndl import paths


@pytest.fixture(scope="session")
def train_table() -> pd.DataFrame:
    """The training CSV as released."""
    return pd.read_csv(paths.TRAIN_CSV)


@pytest.fixture(scope="session")
def sub2super(train_table) -> np.ndarray:
    """Super-class of each of the 87 sub-classes."""
    return train_table.groupby("subclass_index").superclass_index.first().sort_index().to_numpy()


@pytest.fixture(scope="session")
def sub_sizes(train_table) -> pd.Series:
    """Number of training images per sub-class."""
    return train_table.subclass_index.value_counts().sort_index()


@pytest.fixture(scope="session")
def toy_subs(sub2super) -> list[int]:
    """Two real sub-classes per super-class, six in all."""
    return [int(s) for k in range(3) for s in np.flatnonzero(sub2super == k)[:2]]
