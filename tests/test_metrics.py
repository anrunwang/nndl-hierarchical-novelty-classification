"""Selection score, rotation metrics, AUROC, max-softmax scores and disagreement."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from nndl.classes import ClassSpace
from nndl.metrics import auroc, disagreement, msp_scores, rotation_metrics, selection_score


@pytest.fixture
def space(sub2super, toy_subs):
    """Six real sub-classes, two per super-class."""
    return ClassSpace(toy_subs, sub2super)


def test_selection_score_averages_groups():
    """Mean of seen super 3/4, seen sub 2/4, hidden super 1/2 and hidden sub-as-novel 1/2."""
    true_sup = np.array([0, 1, 2, 0, 1, 2])
    true_sub = np.array([5, 6, 7, 8, 9, 10])
    pred_sup = np.array([0, 1, 2, 1, 1, 0])
    pred_sub = np.array([5, 6, 0, 0, 87, 10])
    hidden = np.array([0, 0, 0, 0, 1, 1], dtype=bool)
    assert selection_score(pred_sup, pred_sub, true_sup, true_sub, hidden) == pytest.approx(0.5625)


def test_auroc_orientation():
    """AUROC matches sklearn, with higher scores meaning more novel."""
    rng = np.random.default_rng(0)
    s, n = rng.normal(size=200), rng.integers(0, 2, 200).astype(bool)
    assert auroc(s, n) == pytest.approx(roc_auc_score(n, s))
    assert auroc(np.array([1, 2, 8, 9]), np.array([0, 0, 1, 1], dtype=bool)) == 1.0


def test_rotation_metrics():
    """AUROC of e_super, detection as (3, 87) on novel images, false novel as super 3 on known."""
    m = rotation_metrics(np.array([1.0, 2, 8, 9]), np.array([0, 3, 3, 1]), np.array([5, 87, 87, 6]),
                         np.array([0, 0, 1, 1], dtype=bool))
    assert m == pytest.approx({"auroc": 1.0, "detection_rate": 0.5, "false_novel_rate": 0.5})


def test_msp_scores(space):
    """Baseline confidences are P(s_hat) and the best within-super-class share."""
    s0, s1, s2 = (space.subs_in_super(s) for s in range(3))
    p = np.zeros((1, 6))
    p[0, s0], p[0, s1], p[0, s2] = [0.1, 0.2], [0.5, 0.1], [0.05, 0.05]
    sup_conf, sub_conf = msp_scores(p, space)
    assert sup_conf[0] == pytest.approx(0.6) and sub_conf[0] == pytest.approx(0.5 / 0.6)


def test_disagreement(space):
    """Flags images whose best-fitting autoencoder class lies outside the head's s_hat."""
    s0, s1 = space.subs_in_super(0), space.subs_in_super(1)
    p = np.full((2, 6), 0.01)
    p[:, s1[0]] = 1.0
    err = np.full((2, 6), 5.0)
    err[0, s0[0]], err[1, s1[1]] = 1.0, 1.0
    assert disagreement(p, err, space).tolist() == [True, False]
