"""Temperature scaling and the tumor threshold (D-011). Both are fitted on fold-0 validation only (L1), never on a test set.

Temperature scaling divides the logits by one number T so that "90% confident" means right about 90% of the time; it cannot change
which class wins. The threshold is the dial that favours catching tumors; it is ALWAYS chosen on T-scaled probabilities, because the
same number applied to unscaled probabilities would be a different operating point.

Files in ``models/<run_id>/`` (read by ``btmri.eval``): ``calibration.json`` {"temperature"} and ``threshold.json``
{"threshold", "temperature"}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from btmri.eval.metrics import binary_metrics, p_tumor

CALIBRATION_FILE = "calibration.json"
THRESHOLD_FILE = "threshold.json"
LOG_T_BOUNDS = (-4.0, 4.0)      # T in [0.018, 55]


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
    res = minimize_scalar(lambda u: nll(val_logits, val_labels, np.exp(u)), bounds=LOG_T_BOUNDS, method="bounded",
                          options={"xatol": 1e-6})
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
            return {"threshold": float(t), "target_sensitivity": float(target), "sensitivity": m["sensitivity"],
                    "specificity": m["specificity"]}
    raise ValueError(f"no threshold reaches sensitivity {target}")        # unreachable for target <= 1


def threshold_from_logits(logits: np.ndarray, labels: np.ndarray, no_idx: int, temperature: float, target: float = 0.98) -> dict:
    """Scale by T first, then choose the threshold (keeps the two steps in the right order)."""
    probs = apply_temperature(logits, temperature)
    out = choose_threshold(p_tumor(probs, no_idx), np.asarray(labels) != no_idx, target)
    return {**out, "temperature": float(temperature)}


def load_calibration(model_dir: str | Path) -> tuple[float | None, float | None]:
    """(T, threshold) saved with a model, each None if absent. A threshold chosen at another T is refused."""
    model_dir = Path(model_dir)
    t_file, th_file = model_dir / CALIBRATION_FILE, model_dir / THRESHOLD_FILE
    temperature = float(json.loads(t_file.read_text())["temperature"]) if t_file.exists() else None
    if not th_file.exists():
        return temperature, None
    rec = json.loads(th_file.read_text())
    if temperature is None or abs(float(rec["temperature"]) - temperature) > 1e-9:
        raise ValueError(f"{th_file}: threshold was chosen at T={rec['temperature']} but {CALIBRATION_FILE} gives T={temperature}")
    return temperature, float(rec["threshold"])
