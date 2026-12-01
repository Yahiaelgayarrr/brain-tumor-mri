"""Temperature scaling and the tumor threshold (D-011). Both are fitted on fold-0 validation only (L1), never on a test set.

Temperature scaling divides the logits by one number T so that "90% confident" means right about 90% of the time; it cannot change
which class wins. The threshold is the dial that favours catching tumors; it is ALWAYS chosen on T-scaled probabilities, because the
same number applied to unscaled probabilities would be a different operating point.

Files in ``models/<run_id>/`` (read by ``btmri.eval``): ``calibration.json`` {"temperature"} and ``threshold.json``
{"threshold", "temperature"}, optionally {"rule", "secondary_rules", "t_rule"} (D-011 amendment A15: the primary threshold plus
labelled secondary rows computed from the same predictions).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.model_selection import GroupKFold

from btmri.eval.metrics import binary_metrics, classification_panel, decide_argmax, decide_threshold, p_tumor

CALIBRATION_FILE = "calibration.json"
THRESHOLD_FILE = "threshold.json"
LOG_T_BOUNDS = (-4.0, 4.0)  # T in [0.018, 55]
MIN_SPECIFICITY = 0.85  # D-011 revisit trigger
STATUS_FINAL = "final"
STATUS_ESCALATE = "ESCALATE (Sub-Director → Director)"


def apply_temperature(logits: np.ndarray, temperature: float | None = None) -> np.ndarray:
    """Softmax of logits / T (T = None means 1)."""
    z = np.asarray(logits, float)
    return softmax(z / (temperature if temperature else 1.0), axis=1)


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    """Mean negative log-likelihood at temperature T."""
    lp = log_softmax(np.asarray(logits, float) / temperature, axis=1)
    return float(-lp[np.arange(len(labels)), np.asarray(labels, int)].mean())


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """T that minimizes validation NLL, searched over log T (so T stays positive)."""
    res = minimize_scalar(
        lambda u: nll(val_logits, val_labels, np.exp(u)), bounds=LOG_T_BOUNDS, method="bounded", options={"xatol": 1e-6}
    )
    if min(abs(res.x - LOG_T_BOUNDS[0]), abs(res.x - LOG_T_BOUNDS[1])) < 1e-3:
        raise ValueError(f"temperature fit hit the search bound (log T = {res.x:.3f}); check the logits")
    return float(np.exp(res.x))


def choose_threshold(p_tumor_scores: np.ndarray, is_tumor: np.ndarray, target: float = 0.98) -> dict:
    """The HIGHEST t with sensitivity >= ``target`` (tumor if P(tumor) >= t). Pass T-scaled probabilities.

    Candidates are the tumor images' own scores: sensitivity only changes at those values, and the highest admissible one gives the
    best specificity.
    """
    scores, is_tumor = np.asarray(p_tumor_scores, float), np.asarray(is_tumor, bool)
    if not is_tumor.any():
        raise ValueError("no tumor images: sensitivity is undefined")
    tumor = scores[is_tumor]
    for t in np.unique(tumor)[::-1]:
        if np.mean(tumor >= t) >= target:
            m = binary_metrics(is_tumor, scores >= t)
            return {
                "threshold": float(t),
                "target_sensitivity": float(target),
                "sensitivity": m["sensitivity"],
                "specificity": m["specificity"],
            }
    raise ValueError(f"no threshold reaches sensitivity {target}")  # unreachable for target <= 1


def threshold_from_logits(
    logits: np.ndarray, labels: np.ndarray, no_idx: int, temperature: float, target: float = 0.98
) -> dict:
    """Scale by T first, then choose the threshold (keeps the two steps in the right order)."""
    probs = apply_temperature(logits, temperature)
    out = choose_threshold(p_tumor(probs, no_idx), np.asarray(labels) != no_idx, target)
    return {**out, "temperature": float(temperature)}


def cross_fit_temperature(
    logits: np.ndarray, labels: np.ndarray, groups: np.ndarray, n_splits: int = 5
) -> tuple[np.ndarray, list[dict]]:
    """Held-out T-scaled probabilities: fit T on 4 group-disjoint parts, apply it to the 5th, pool.

    Why: ECE measured on the rows that T was fitted on is optimistic; this is the honesty check for that. It never replaces the
    official T, which is the full-validation fit. Returns (probabilities in the input row order, one record per part).
    """
    logits, labels, groups = np.asarray(logits, float), np.asarray(labels, int), np.asarray(groups)
    probs = np.full(logits.shape, np.nan)
    parts = []
    for part, (fit_idx, held_idx) in enumerate(GroupKFold(n_splits=n_splits).split(logits, labels, groups)):
        t = fit_temperature(logits[fit_idx], labels[fit_idx])
        probs[held_idx] = apply_temperature(logits[held_idx], t)
        parts.append({"part": part, "temperature": t, "fit_idx": fit_idx, "held_idx": held_idx})
    assert not np.isnan(probs).any(), "every row must be held out exactly once"
    return probs, parts


def _operating_point(
    probs: np.ndarray, labels: np.ndarray, order: list[str], pred: np.ndarray, threshold: float | None
) -> dict:
    """Binary and 4-class numbers of one decision rule."""
    panel = classification_panel(labels, probs, pred, order)
    b = panel["binary_tumor"]
    return {
        "threshold": threshold,
        **{k: b[k] for k in ("sensitivity", "specificity", "tp", "fn", "fp", "tn", "ppv", "npv")},
        "macro_f1": panel["macro_f1"],
        "balanced_accuracy": panel["balanced_accuracy"],
    }


def threshold_candidates(
    probs: np.ndarray,
    labels: np.ndarray,
    order: list[str],
    target: float = 0.98,
    min_specificity: float = MIN_SPECIFICITY,
) -> dict:
    """Every threshold candidate on T-scaled validation probabilities, the status of the D-011 rule, and the full sweep.

    * ``t_rule``: highest t with tumor sensitivity >= ``target`` (D-011);
    * ``t_keep``: highest t whose sensitivity is not below the sensitivity of plain argmax;
    * ``argmax`` and ``t_0.5`` for reference.
    The rule is only accepted ("final") if it does not lose sensitivity against argmax and keeps specificity >= ``min_specificity``.
    """
    probs, labels = np.asarray(probs, float), np.asarray(labels, int)
    no_idx = list(order).index("no")
    scores, is_tumor = p_tumor(probs, no_idx), labels != no_idx

    def at(t: float) -> dict:
        return _operating_point(probs, labels, list(order), decide_threshold(probs, t, no_idx), float(t))

    argmax = _operating_point(probs, labels, list(order), decide_argmax(probs), None)
    cands = {
        "argmax": argmax,
        "t_rule": at(choose_threshold(scores, is_tumor, target)["threshold"]),
        "t_keep": at(choose_threshold(scores, is_tumor, argmax["sensitivity"])["threshold"]),
        "t_0.5": at(0.5),
    }
    rule = cands["t_rule"]
    reasons = []
    if rule["sensitivity"] < argmax["sensitivity"]:
        reasons.append(
            f"sensitivity at t_rule {rule['sensitivity']:.4f} < sensitivity of argmax {argmax['sensitivity']:.4f}"
        )
    if rule["specificity"] < min_specificity:
        reasons.append(f"specificity at t_rule {rule['specificity']:.4f} < {min_specificity:.2f}")
    sweep = [
        {
            "t": float(t),
            "sensitivity": float(np.mean(scores[is_tumor] >= t)),
            "specificity": float(np.mean(scores[~is_tumor] < t)),
        }
        for t in np.unique(scores)
    ]
    return {
        "target_sensitivity": float(target),
        "min_specificity": float(min_specificity),
        "tie_rule": "tumor if P(tumor) >= t; then type = argmax over the tumor classes",
        "n": int(len(labels)),
        "n_tumor": int(is_tumor.sum()),
        "n_no_tumor": int((~is_tumor).sum()),
        "candidates": cands,
        "status": STATUS_ESCALATE if reasons else STATUS_FINAL,
        "status_reasons": reasons,
        "sweep": sweep,
    }


def load_calibration(model_dir: str | Path) -> tuple[float | None, float | None]:
    """(T, threshold) saved with a model, each None if absent. A threshold chosen at another T is refused."""
    model_dir = Path(model_dir)
    t_file, th_file = model_dir / CALIBRATION_FILE, model_dir / THRESHOLD_FILE
    temperature = float(json.loads(t_file.read_text())["temperature"]) if t_file.exists() else None
    if not th_file.exists():
        return temperature, None
    rec = json.loads(th_file.read_text())
    if temperature is None or abs(float(rec["temperature"]) - temperature) > 1e-9:
        raise ValueError(
            f"{th_file}: threshold was chosen at T={rec['temperature']} but {CALIBRATION_FILE} gives T={temperature}"
        )
    return temperature, float(rec["threshold"])


def load_rule_set(model_dir: str | Path) -> dict:
    """Labels and extra thresholds of the decision rules saved with a model.

    Returns {"labels": {rule: label}, "extra_thresholds": {rule: t}}. Without a threshold file only argmax exists. A secondary
    rule named "t_rule ..." needs its exact number in the file: the rounded value in its label is not the operating point.
    """
    path = Path(model_dir) / THRESHOLD_FILE
    labels, extra = {"argmax": "plain argmax"}, {}
    if path.exists():
        rec = json.loads(path.read_text())
        labels["threshold"] = f"primary: {rec['rule']}" if rec.get("rule") else f"threshold t = {rec['threshold']}"
        for name in rec.get("secondary_rules", []):
            if name.startswith("t_rule"):
                if "t_rule" not in rec:
                    raise ValueError(
                        f"{path}: secondary rule {name!r} is listed but the exact 't_rule' value is missing"
                    )
                labels["t_rule"], extra["t_rule"] = name, float(rec["t_rule"])
            elif name != "argmax":
                raise ValueError(f"{path}: unknown secondary rule {name!r}")
    return {"labels": labels, "extra_thresholds": extra}
