"""The two-level decision rule and its output indices."""
import numpy as np
import pytest

from nndl.classes import ClassSpace
from nndl.rule import decide

TAU_SUB = {0: 6.0, 1: 6.0, 2: 6.0}


@pytest.fixture
def space(sub2super, toy_subs):
    """Six real sub-classes, two per super-class."""
    return ClassSpace(toy_subs, sub2super)


def _p(space, weights: dict) -> np.ndarray:
    p = np.zeros(space.n)
    for i, w in weights.items():
        p[i] = w
    return p / p.sum()


def test_branches(space):
    """Novel super-class, novel sub-class and known, including the head choosing s_hat."""
    s0, s1, s2 = (space.subs_in_super(s) for s in range(3))
    orig = space.known_subs
    p = np.stack([_p(space, {s0[0]: 1}), _p(space, {s1[1]: 1}), _p(space, {s2[0]: 1})])
    err = np.full((3, 6), 2.0)
    err[0] = 10.0
    err[1, s0[0]], err[1, s1] = 1.0, [8.0, 9.0]
    sup, sub = decide(p, err, space, tau0=5.0, tau_sub=TAU_SUB)
    assert (sup[0], sub[0]) == (3, 87)
    assert (sup[1], sub[1]) == (1, 87)
    assert (sup[2], sub[2]) == (2, orig[s2[0]])


def test_tie_counts_as_known(space):
    """An error exactly at a threshold is known."""
    s0 = space.subs_in_super(0)
    p = _p(space, {s0[1]: 1})[None]
    sup, sub = decide(p, np.full((1, 6), 5.0), space, tau0=5.0, tau_sub={0: 5.0, 1: 5.0, 2: 5.0})
    assert (sup[0], sub[0]) == (0, space.known_subs[s0[1]])


def test_sub_label_is_argmax_within_s_hat(space):
    """s_hat comes from summed probabilities, and the sub-class is the best one inside it."""
    s0, s1 = space.subs_in_super(0), space.subs_in_super(1)
    p = _p(space, {s0[0]: 0.4, s1[0]: 0.35, s1[1]: 0.25})[None]
    sup, sub = decide(p, np.full((1, 6), 1.0), space, tau0=5.0, tau_sub=TAU_SUB)
    assert (sup[0], sub[0]) == (1, space.known_subs[s1[0]])
