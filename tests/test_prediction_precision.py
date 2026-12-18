"""Exercise both levels of the rule without the competition dataset."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from nndl import evaluate
from nndl.baselines import ae_novelty, decide_scores
from nndl.classes import ClassSpace, labels


def test_prediction_precision_at_superclass_tie(monkeypatch):
    # The extra subclass probability changes the float64 decision but rounds away in float32 diagnostics.
    space = ClassSpace([0, 2, 3], np.array([0, 0, 1, 1]))
    probabilities = np.array([[0.5, 0.5, 1e-9]], dtype=np.float32)
    errors = np.array([[2, 3, 4]], dtype=np.float32)
    monkeypatch.setattr(evaluate, "head_probs", lambda *args: probabilities)
    monkeypatch.setattr(evaluate, "ae_errors", lambda *args: errors)
    thresholds = {0: 2, 1: 3}
    predicted = evaluate.predict(None, SimpleNamespace(tau0=2, tau_sub=thresholds), None, space, "cpu")
    assert predicted["s_hat"].tolist() == [0]
    assert predicted["closed_sub"].tolist() == [0]
    assert predicted["e_sub"].tolist() == [2]
    assert predicted["pred_sup"].tolist() == [1]
    assert predicted["pred_sub"].tolist() == [2]
    scores = ae_novelty(probabilities, errors, space)
    super_label, sub_label = decide_scores(probabilities, *scores, space, 2, thresholds)
    np.testing.assert_array_equal(super_label, predicted["pred_sup"])
    np.testing.assert_array_equal(sub_label, predicted["pred_sub"])


def test_labels_follow_requested_filename_order():
    table = pd.DataFrame({"superclass_index": [0, 1], "subclass_index": [4, 7]}, index=["a", "b"])
    superclass, subclass = labels(table, ["b", "a", "b"])
    assert superclass.tolist() == [1, 0, 1]
    assert subclass.tolist() == [7, 4, 7]
