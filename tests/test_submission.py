"""Leaderboard CSV: round trip, row identity under shuffling, and every checker rule."""
import numpy as np
import pandas as pd
import pytest

from nndl import paths
from nndl.submission import N_TEST, check_csv, write_csv

FILES = [f"{i}.jpg" for i in range(N_TEST)]


def _valid(sub2super, seed=0):
    rng = np.random.default_rng(seed)
    sup = rng.integers(0, 4, N_TEST)
    sub = np.array([87 if s == 3 or rng.random() < 0.2 else rng.choice(np.flatnonzero(sub2super == s))
                    for s in sup])
    return sup, sub


@pytest.fixture
def good(tmp_path, sub2super):
    """A valid file written directly with pandas, plus its frame."""
    sup, sub = _valid(sub2super)
    df = pd.DataFrame({"image": FILES, "superclass_index": sup, "subclass_index": sub})
    p = tmp_path / "good.csv"
    df.to_csv(p, index=False)
    return p, df


def test_round_trip(tmp_path, sub2super):
    """A written file passes the checker."""
    sup, sub = _valid(sub2super)
    write_csv(FILES, sup, sub, tmp_path / "s.csv")
    assert check_csv(tmp_path / "s.csv", sub2super) == []


def test_rows_keyed_by_file_name(tmp_path, sub2super):
    """Predictions given in shuffled file order still land on their own rows, in numeric order."""
    sup, sub = _valid(sub2super)
    perm = np.random.default_rng(1).permutation(N_TEST)
    write_csv([FILES[i] for i in perm], sup[perm], sub[perm], tmp_path / "s.csv")
    out = pd.read_csv(tmp_path / "s.csv")
    assert out.image.tolist() == FILES
    assert np.array_equal(out.superclass_index, sup) and np.array_equal(out.subclass_index, sub)


def test_good_file_passes(good, sub2super):
    """The fixture file itself is valid."""
    assert check_csv(good[0], sub2super) == []


BREAKS = {
    "header": lambda df: df.rename(columns={"image": "file"}),
    "missing row": lambda df: df.iloc[1:],
    "duplicate row": lambda df: pd.concat([df.iloc[:-1], df.iloc[[0]]]),
    "bad file name": lambda df: df.assign(image=df.image.where(df.index != 5, "5.png")),
    "super out of range": lambda df: df.assign(superclass_index=df.superclass_index.where(df.index != 0, 4)),
    "sub out of range": lambda df: df.assign(subclass_index=df.subclass_index.where(df.index != 0, 88)),
    "novel super needs novel sub": lambda df: df.assign(
        superclass_index=df.superclass_index.where(df.index != 0, 3),
        subclass_index=df.subclass_index.where(df.index != 0, 0)),
    "float values": lambda df: df.assign(subclass_index=df.subclass_index.astype(float) + 0.5),
}


@pytest.mark.parametrize("name", list(BREAKS))
def test_checker_catches(good, sub2super, tmp_path, name):
    """Each broken rule is reported."""
    p = tmp_path / "bad.csv"
    BREAKS[name](good[1].copy()).to_csv(p, index=False)
    assert check_csv(p, sub2super)


def test_checker_catches_sub_in_wrong_super(good, sub2super, tmp_path):
    """A known sub-class under a different super-class is reported."""
    df = good[1].copy()
    wrong_sub = int(np.flatnonzero(sub2super == 1)[0])
    df.loc[0, ["superclass_index", "subclass_index"]] = [0, wrong_sub]
    df.to_csv(tmp_path / "bad.csv", index=False)
    assert check_csv(tmp_path / "bad.csv", sub2super)


def test_stale_example_file_fails(sub2super):
    """The released 12,377-row example file is rejected."""
    assert check_csv(paths.EXAMPLE_PRED_CSV, sub2super)
