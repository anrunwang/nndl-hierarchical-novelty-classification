"""Class mappings and contiguous class spaces."""
import numpy as np
import pandas as pd
import pytest

from nndl import paths
from nndl.classes import NOVEL_SUB, NOVEL_SUPER, ClassSpace, load_classes


def test_csv_class_facts(train_table, sub2super):
    """87 sub-classes, 29 per super-class, each in exactly one super-class; no novel labels in training."""
    assert train_table.groupby("subclass_index").superclass_index.nunique().max() == 1
    assert len(sub2super) == 87
    assert np.bincount(sub2super).tolist() == [29, 29, 29]
    assert not (train_table.subclass_index == NOVEL_SUB).any()
    assert not (train_table.superclass_index == NOVEL_SUPER).any()


def test_mapping_csvs_name_novel():
    """Index 87 and super-class 3 are named novel in the mapping files."""
    assert pd.read_csv(paths.SUB_MAP_CSV).set_index("index").loc[87, "class"] == "novel"
    assert pd.read_csv(paths.SUPER_MAP_CSV).set_index("index").loc[3, "class"] == "novel"


def test_load_classes(sub2super):
    """load_classes matches the CSVs."""
    c = load_classes()
    assert np.array_equal(c.sub2super, sub2super)
    assert len(c.sub_names) == 87 and len(c.super_names) == 3


def test_class_space_round_trip(sub2super):
    """Contiguous and original ids map back and forth exactly, in sorted order."""
    rng = np.random.default_rng(0)
    known = rng.choice(87, size=72, replace=False)
    space = ClassSpace(known, sub2super)
    assert space.n == 72
    assert np.array_equal(space.known_subs, np.sort(known))
    idx = np.arange(72)
    assert np.array_equal(space.to_contig(space.to_orig(idx)), idx)
    assert np.array_equal(space.super_of(idx), sub2super[np.sort(known)])


def test_class_space_rejects_unknown(sub2super):
    """An id outside the space raises KeyError."""
    space = ClassSpace([0, 1, 2], sub2super)
    missing = next(i for i in range(87) if i not in (0, 1, 2))
    with pytest.raises(KeyError):
        space.to_contig(np.array([missing]))


def test_sub2super_matrix(sub2super, toy_subs):
    """The sum matrix has one 1 per row, in the column of the row's super-class."""
    space = ClassSpace(toy_subs, sub2super)
    m = space.sub2super_matrix().numpy()
    assert m.shape == (6, 3)
    assert np.array_equal(m.sum(1), np.ones(6))
    assert np.array_equal(m.argmax(1), space.super_of(np.arange(6)))
    for s in range(3):
        assert np.array_equal(space.subs_in_super(s), np.flatnonzero(space.super_of(np.arange(6)) == s))
