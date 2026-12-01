"""Classification metrics in pure numpy (D-012). Every definition is checked on hand-computed examples in tests/test_metrics.py.

Conventions:
* Confusion matrix: rows = true class, columns = predicted class.
* A class with **no true samples** has undefined recall / precision / F1 / AUC (NaN), and so does any macro average that includes it.
  This is what lets the bootstrap count degenerate resamples instead of silently averaging over fewer classes.
* A class with true samples that is never predicted has precision 0 and F1 0.
* Binary metrics are derived from the 4-class output: positive = tumor = every class except ``no``; score = 1 - P(no).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

NAN = float("nan")
ECE_BINS = 15


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b else NAN


# ------------------------------------------------------------------ confusion matrix and per-class scores
def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Integer counts (n_classes x n_classes), rows = true."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    return np.bincount(y_true * n_classes + y_pred, minlength=n_classes**2).reshape(n_classes, n_classes)


def normalize_rows(cm: np.ndarray) -> np.ndarray:
    """Each row divided by its sum (share of a true class per predicted class); an empty row is NaN."""
    s = cm.sum(axis=1, keepdims=True).astype(float)
    return np.divide(cm, s, out=np.full(cm.shape, NAN), where=s > 0)


def per_class_prf(cm: np.ndarray) -> dict[str, np.ndarray]:
    """precision, recall, f1, support per class (conventions in the module docstring)."""
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(axis=1).astype(float), cm.sum(axis=0).astype(float)
    present = support > 0
    recall = np.divide(tp, support, out=np.full(len(tp), NAN), where=present)
    precision = np.where(present, np.divide(tp, predicted, out=np.zeros(len(tp)), where=predicted > 0), NAN)
    f1 = np.divide(2 * tp, support + predicted, out=np.full(len(tp), NAN), where=present)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support.astype(int)}


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Unweighted mean of the per-class F1 (primary metric, D-012)."""
    return float(per_class_prf(confusion_matrix(y_true, y_pred, n_classes))["f1"].mean())


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of correct predictions."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Unweighted mean of the per-class recall."""
    return float(per_class_prf(confusion_matrix(y_true, y_pred, n_classes))["recall"].mean())


# ------------------------------------------------------------------ ranking metrics
def roc_auc(positive: np.ndarray, score: np.ndarray) -> float:
    """Probability that a random positive scores above a random negative (ties count 1/2); NaN if one side is empty."""
    positive, score = np.asarray(positive, bool), np.asarray(score, float)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return NAN
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    rank = np.cumsum(counts) - (counts - 1) / 2.0  # 1-based average rank of each tied block
    return float((rank[inverse][positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc(positive: np.ndarray, score: np.ndarray) -> float:
    """Area under precision-recall as average precision: sum of (recall step x precision) over distinct thresholds."""
    positive, score = np.asarray(positive, bool), np.asarray(score, float)
    n_pos = int(positive.sum())
    if not n_pos:
        return NAN
    order = np.argsort(-score, kind="mergesort")
    s, p = score[order], positive[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last index of each tied block
    tp = np.cumsum(p)[last]
    precision, recall = tp / (last + 1), tp / n_pos
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def per_class_auc(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """One-vs-rest ROC-AUC of each class."""
    y_true, probs = np.asarray(y_true), np.asarray(probs, float)
    return np.array([roc_auc(y_true == c, probs[:, c]) for c in range(probs.shape[1])])


# ------------------------------------------------------------------ decisions
def p_tumor(probs: np.ndarray, no_idx: int) -> np.ndarray:
    """P(tumor) = 1 - P(no tumor). Single definition, so the threshold chooser and the decision rule compare identical floats."""
    return 1.0 - np.asarray(probs, float)[:, no_idx]


def decide_argmax(probs: np.ndarray) -> np.ndarray:
    """Plain argmax class index."""
    return np.asarray(probs).argmax(axis=1)


def decide_threshold(probs: np.ndarray, t: float, no_idx: int) -> np.ndarray:
    """D-011 rule: tumor if P(tumor) >= t, then the type is the argmax over the tumor classes; otherwise ``no_idx``."""
    probs = np.asarray(probs, float)
    types = probs.copy()
    types[:, no_idx] = -np.inf
    return np.where(p_tumor(probs, no_idx) >= t, types.argmax(axis=1), no_idx)


# ------------------------------------------------------------------ binary + calibration
def binary_metrics(positive: np.ndarray, pred_positive: np.ndarray, score: np.ndarray | None = None) -> dict:
    """Sensitivity, specificity, PPV, NPV, F1 (and ROC-AUC / PR-AUC when ``score`` is given) with the raw counts."""
    positive, pred = np.asarray(positive, bool), np.asarray(pred_positive, bool)
    tp, fn = int((positive & pred).sum()), int((positive & ~pred).sum())
    fp, tn = int((~positive & pred).sum()), int((~positive & ~pred).sum())
    out = {
        "sensitivity": _div(tp, tp + fn),
        "specificity": _div(tn, tn + fp),
        "ppv": _div(tp, tp + fp),
        "npv": _div(tn, tn + fn),
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }
    if score is not None:
        out["roc_auc"] = roc_auc(positive, score)
        out["pr_auc"] = pr_auc(positive, score)
    return out


def ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = ECE_BINS) -> tuple[float, list[dict]]:
    """Expected calibration error with equal-width bins ``(lo, hi]`` on the max probability, plus the bin table (reliability diagram)."""
    probs, y_true = np.asarray(probs, float), np.asarray(y_true)
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y_true
    idx = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    total, bins = 0.0, []
    for b in range(n_bins):
        in_bin = idx == b
        n = int(in_bin.sum())
        rec = {"lo": b / n_bins, "hi": (b + 1) / n_bins, "n": n, "accuracy": NAN, "confidence": NAN}
        if n:
            rec["accuracy"], rec["confidence"] = float(correct[in_bin].mean()), float(conf[in_bin].mean())
            total += n / len(conf) * abs(rec["accuracy"] - rec["confidence"])
        bins.append(rec)
    return float(total), bins


# ------------------------------------------------------------------ panel
def classification_panel(
    y_true: np.ndarray, probs: np.ndarray, y_pred: np.ndarray, class_order: Sequence[str], no_code: str | None = "no"
) -> dict:
    """The full D-012 point-metric panel for one decision rule.

    ``y_pred`` carries the decision rule; AUCs use ``probs`` only. If ``no_code`` is in ``class_order`` (tumor task) the derived
    binary block is added; for the plane task it is absent.
    """
    k = len(class_order)
    y_true, y_pred, probs = np.asarray(y_true, int), np.asarray(y_pred, int), np.asarray(probs, float)
    cm = confusion_matrix(y_true, y_pred, k)
    prf, auc = per_class_prf(cm), per_class_auc(y_true, probs)
    out = {
        "class_order": list(class_order),
        "n": int(len(y_true)),
        "accuracy": accuracy(y_true, y_pred),
        "balanced_accuracy": float(prf["recall"].mean()),
        "macro_precision": float(prf["precision"].mean()),
        "macro_recall": float(prf["recall"].mean()),
        "macro_f1": float(prf["f1"].mean()),
        "macro_roc_auc_ovr": float(auc.mean()),
        "per_class": {
            c: {
                "precision": float(prf["precision"][i]),
                "recall": float(prf["recall"][i]),
                "f1": float(prf["f1"][i]),
                "support": int(prf["support"][i]),
                "roc_auc_ovr": float(auc[i]),
            }
            for i, c in enumerate(class_order)
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_row_normalized": normalize_rows(cm).tolist(),
    }
    if no_code in class_order:
        no_idx = list(class_order).index(no_code)
        out["binary_tumor"] = binary_metrics(y_true != no_idx, y_pred != no_idx, p_tumor(probs, no_idx))
    return out
