"""Metric definitions (D-012) on hand-computed examples; ranking metrics also against scikit-learn."""

import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from btmri.eval import metrics as M

ORDER = ["gl", "me", "pi", "no"]
# confusion matrix (rows = true): [[2,1,0,0], [0,2,0,0], [1,0,2,0], [0,0,1,1]]
Y_TRUE = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3, 3])
Y_PRED = np.array([0, 0, 1, 1, 1, 2, 0, 2, 3, 2])


def _onehot(pred: np.ndarray, k: int = 4) -> np.ndarray:
    p = np.full((len(pred), k), 0.1)
    p[np.arange(len(pred)), pred] = 0.7
    return p


def test_four_class_hand_computed():
    p = M.classification_panel(Y_TRUE, _onehot(Y_PRED), Y_PRED, ORDER)
    assert p["confusion_matrix"] == [[2, 1, 0, 0], [0, 2, 0, 0], [1, 0, 2, 0], [0, 0, 1, 1]]
    assert p["confusion_matrix_row_normalized"][3] == [0.0, 0.0, 0.5, 0.5]
    expected = {
        "gl": (2 / 3, 2 / 3, 2 / 3, 3),
        "me": (2 / 3, 1.0, 0.8, 2),
        "pi": (2 / 3, 2 / 3, 2 / 3, 3),
        "no": (1.0, 0.5, 2 / 3, 2),
    }
    for c, (precision, recall, f1, support) in expected.items():
        got = p["per_class"][c]
        assert (got["precision"], got["recall"], got["f1"]) == pytest.approx((precision, recall, f1)) and got[
            "support"
        ] == support
    assert p["accuracy"] == pytest.approx(0.7)
    assert p["macro_f1"] == pytest.approx(0.7)  # (2/3 + 0.8 + 2/3 + 2/3) / 4
    assert p["balanced_accuracy"] == pytest.approx(17 / 24)  # (2/3 + 1 + 2/3 + 1/2) / 4
    assert p["macro_precision"] == pytest.approx(0.75)
    assert M.macro_f1(Y_TRUE, Y_PRED, 4) == pytest.approx(0.7)
    assert M.balanced_accuracy(Y_TRUE, Y_PRED, 4) == pytest.approx(17 / 24)
    # derived binary: all 8 tumors predicted as some tumor class, 1 of 2 no-tumor images recognised
    b = p["binary_tumor"]
    assert (b["tp"], b["fn"], b["fp"], b["tn"]) == (8, 0, 1, 1) and b["sensitivity"] == 1.0 and b["specificity"] == 0.5


def test_no_binary_block_for_planes():
    p = M.classification_panel(
        np.array([0, 1, 2]), _onehot(np.array([0, 1, 2]), 3), np.array([0, 1, 2]), ["ax", "co", "sa"]
    )
    assert "binary_tumor" not in p and p["macro_f1"] == 1.0


def test_binary_hand_computed():
    pos = np.array([1, 1, 1, 1, 1, 0, 0, 0], bool)
    pred = np.array([1, 1, 1, 0, 0, 1, 0, 0], bool)  # TP 3, FN 2, FP 1, TN 2
    b = M.binary_metrics(pos, pred)
    assert b["sensitivity"] == pytest.approx(3 / 5) and b["specificity"] == pytest.approx(2 / 3)
    assert b["ppv"] == pytest.approx(3 / 4) and b["npv"] == pytest.approx(2 / 4) and b["f1"] == pytest.approx(2 / 3)


def test_undefined_values_are_nan():
    prf = M.per_class_prf(M.confusion_matrix([0, 0, 1], [0, 2, 1], 3))  # class 2 has no true sample
    assert math.isnan(prf["recall"][2]) and math.isnan(prf["precision"][2]) and math.isnan(prf["f1"][2])
    assert math.isnan(M.macro_f1([0, 0, 1], [0, 2, 1], 3))
    prf = M.per_class_prf(M.confusion_matrix([0, 1], [0, 0], 2))  # class 1 exists but is never predicted
    assert prf["precision"][1] == 0.0 and prf["f1"][1] == 0.0
    assert math.isnan(M.roc_auc([True, True], [0.1, 0.2])) and math.isnan(M.pr_auc([False, False], [0.1, 0.2]))


def test_auc_perfect_inverted_and_ties():
    pos = np.array([1, 1, 1, 0, 0], bool)
    score = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert M.roc_auc(pos, score) == 1.0 and M.pr_auc(pos, score) == 1.0
    assert M.roc_auc(pos, -score) == 0.0
    assert M.roc_auc(pos, np.full(5, 0.5)) == 0.5


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ranking_metrics_match_sklearn_with_ties(seed):
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, 2, 200).astype(bool)
    score = np.round(rng.random(200) * 0.7 + 0.3 * pos * rng.random(200), 1)  # many ties
    assert M.roc_auc(pos, score) == pytest.approx(roc_auc_score(pos, score))
    assert M.pr_auc(pos, score) == pytest.approx(average_precision_score(pos, score))


def test_ece_exact():
    # confidences 0.95 (right), 0.95 (wrong), 0.65 (right), 0.55 (wrong): bins 14, 14, 9, 8 of 15
    probs = np.array([[0.95, 0.05], [0.95, 0.05], [0.65, 0.35], [0.55, 0.45]])
    y = np.array([0, 1, 0, 1])
    value, bins = M.ece(probs, y)
    assert value == pytest.approx(0.5 * abs(0.5 - 0.95) + 0.25 * abs(1 - 0.65) + 0.25 * abs(0 - 0.55))  # 0.45
    assert len(bins) == 15 and [b["n"] for b in bins if b["n"]] == [1, 1, 2] and sum(b["n"] for b in bins) == 4
