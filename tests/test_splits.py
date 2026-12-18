"""splits.json: determinism, counts, partitions, nesting, rotations and hashing."""
import json
import math

import numpy as np
import pytest

from nndl.splits import (HIDDEN_MIX, known_space, load_splits, make_splits, save_splits,
                         splits_hash)

SETS = ["train", "seen_val_a", "seen_val_b", "hidden_a", "hidden_b"]


@pytest.fixture(scope="module")
def splits():
    """Splits for seed 0."""
    return make_splits(0)


@pytest.fixture(scope="module")
def lab(train_table):
    """Sub-class and super-class per file name."""
    return train_table.set_index("image")[["subclass_index", "superclass_index"]]


def _subs(lab, files):
    return set(lab.loc[list(files), "subclass_index"])


def test_same_seed_same_splits(splits):
    """The same seed gives identical splits; another seed does not."""
    assert json.dumps(make_splits(0), sort_keys=True) == json.dumps(splits, sort_keys=True)
    assert make_splits(1)["hidden_subs_a"] + make_splits(1)["hidden_subs_b"] != \
        splits["hidden_subs_a"] + splits["hidden_subs_b"]


def test_hidden_counts_and_size_mix(splits, sub2super, sub_sizes):
    """5 hidden sub-classes per super-class with the doc's large/small mix; group A 3 and B 2."""
    a, b = splits["hidden_subs_a"], splits["hidden_subs_b"]
    assert not set(a) & set(b)
    for s, (n_large, n_small) in HIDDEN_MIX.items():
        hid = [c for c in a + b if sub2super[c] == s]
        large = sum(sub_sizes[c] >= 100 for c in hid)
        assert (large, len(hid) - large) == (n_large, n_small)
        assert sum(sub2super[c] == s for c in a) == 3
        assert sum(sub2super[c] == s for c in b) == 2


def test_sets_partition_all_images(splits, train_table):
    """train, seen-val A/B and hidden A/B cover all 6,288 images exactly once."""
    files = [f for k in SETS for f in splits[k]]
    assert len(files) == len(set(files)) == 6288
    assert set(files) == set(train_table.image)


def test_hidden_classes_only_in_hidden_sets(splits, lab):
    """Hidden groups hold exactly their sub-classes, which appear nowhere else."""
    hidden = set(splits["hidden_subs_a"]) | set(splits["hidden_subs_b"])
    assert _subs(lab, splits["hidden_a"]) == set(splits["hidden_subs_a"])
    assert _subs(lab, splits["hidden_b"]) == set(splits["hidden_subs_b"])
    for k in ["train", "seen_val_a", "seen_val_b"]:
        assert not _subs(lab, splits[k]) & hidden


def test_seen_val_counts(splits, lab, sub_sizes):
    """Seen-val holds round(10%) of each seen sub-class, A taking the larger half."""
    va = lab.loc[splits["seen_val_a"], "subclass_index"].value_counts()
    vb = lab.loc[splits["seen_val_b"], "subclass_index"].value_counts()
    hidden = set(splits["hidden_subs_a"]) | set(splits["hidden_subs_b"])
    for c, size in sub_sizes.items():
        if c in hidden:
            continue
        n = round(0.1 * size)
        assert va.get(c, 0) == math.ceil(n / 2) and vb.get(c, 0) == n // 2


def test_final_split_nests(splits, lab, sub_sizes, train_table):
    """The 87-class holdout is seen-val plus 10% of each formerly hidden sub-class."""
    tr, ho = set(splits["final_train"]), set(splits["final_holdout"])
    assert not tr & ho and tr | ho == set(train_table.image)
    assert set(splits["seen_val_a"]) | set(splits["seen_val_b"]) <= ho
    counts = lab.loc[list(ho), "subclass_index"].value_counts()
    for c in splits["hidden_subs_a"] + splits["hidden_subs_b"]:
        assert counts[c] == round(0.1 * sub_sizes[c])


@pytest.mark.parametrize("s", [0, 1, 2])
def test_rotation(splits, lab, sub2super, s):
    """Rotation s trains without super-class s or hidden classes; novel is all of s; 48 classes."""
    rot = splits["rotation"][str(s)]
    hidden = set(splits["hidden_subs_a"]) | set(splits["hidden_subs_b"])
    assert not (lab.loc[rot["train"], "superclass_index"] == s).any()
    assert not _subs(lab, rot["train"]) & hidden
    assert set(rot["novel"]) == set(lab.index[lab.superclass_index == s])
    seen_val = set(splits["seen_val_a"]) | set(splits["seen_val_b"])
    assert set(rot["seen"]) == {f for f in seen_val if lab.loc[f, "superclass_index"] != s}
    space = known_space(splits, sub2super, f"rotation:{s}")
    assert space.n == 48 and s not in set(space.super_of(np.arange(space.n)))


def test_known_spaces(splits, sub2super):
    """Main space has the 72 seen sub-classes, final has all 87."""
    main = known_space(splits, sub2super, "main")
    hidden = set(splits["hidden_subs_a"]) | set(splits["hidden_subs_b"])
    assert main.n == 72 and not set(main.known_subs) & hidden
    assert known_space(splits, sub2super, "final").n == 87


def test_s1_rotation_super_recorded(splits, tmp_path):
    """The single held-out super-class for fine-tuned S1 rotations is seeded and survives a reload."""
    assert splits["s1_rotation_super"] in (0, 1, 2)
    assert make_splits(0)["s1_rotation_super"] == splits["s1_rotation_super"]
    h = save_splits(splits, tmp_path / "splits.json")
    assert load_splits(tmp_path / "splits.json", expect_hash=h)["s1_rotation_super"] == splits["s1_rotation_super"]


def test_hash_checks(splits, tmp_path):
    """Loading fails on a tampered file or an unexpected hash."""
    p = tmp_path / "splits.json"
    h = save_splits(splits, p)
    assert h == splits_hash(splits)
    with pytest.raises(ValueError):
        load_splits(p, expect_hash="0" * 64)
    d = json.loads(p.read_text())
    d["train"] = d["train"][1:]
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        load_splits(p)
