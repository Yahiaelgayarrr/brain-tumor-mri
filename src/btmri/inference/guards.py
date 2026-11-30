"""App safety guards (D-020 as amended by A21): pure functions shared by ``predict()`` and the validation sweep.

Why: the classifier is known to call some rotated tumor images "no tumor" (P5, A19). The app cannot know the right orientation,
but it can ask the same model about the image turned by 90, 180 and 270 degrees and say so when the answer depends on it.
Rotations are clockwise rotations of the processed 256x256 model input (``np.rot90(k=-i)``, as in the P5 counterfactual).

Every item is {code, severity, message}. Severity "warning" goes in ``warnings``; "note" and "notice" go in ``notes``.
Nothing here reads a model or a file, so the sweep and the app cannot drift apart.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from btmri.eval.metrics import decide_threshold

MISSED_TUMOR_TEXT = ("No tumor was found, but the result changes when the image is rotated. Check that the slice is upright and in "
                     "standard orientation; treat this result with caution.")                              # A21, verbatim
ORIENTATION_TEXT = ("The result depends on the image orientation: some rotations give no tumor or a different tumor type. Check that "
                    "the slice is upright and in standard orientation.")
UNCERTAIN_TEXT = "Uncertain prediction: the highest class probability is below {limit:.2f}."
NO_BRAIN_TEXT = "No brain region was found, so the whole image was used. Check that this is a brain MRI slice."
SMALL_INPUT_TEXT = "The image is small (short side {side} px, below {limit} px); the results may be unreliable."


def _item(code: str, severity: str, message: str) -> dict:
    return {"code": code, "severity": severity, "message": message}


def evaluate_guards(p_tumor_rot: Sequence[float], decision_rot: Sequence[bool], type_rot: Sequence[str | None], max_prob: float,
                    t: float, uncertainty: float = 0.6) -> tuple[list[dict], list[dict]]:
    """(warnings, notes) from the four rotations; index 0 is the image as uploaded.

    ``decision_rot[r]`` is True for "tumor" (A15), ``type_rot[r]`` the tumor type then (ignored otherwise), ``max_prob`` the
    highest calibrated class probability of the upright image.

    * missed_tumor (warning): upright says no tumor AND a rotation says tumor, or raises P(tumor) by at least ``t``. It only
      ever speaks about a "no tumor" answer: a missed tumor is the failure it is for.
    * orientation_sensitivity (note): upright says tumor AND a rotation says no tumor, or the rotations that say tumor disagree
      on the type.
    * uncertain (notice): ``max_prob`` < ``uncertainty``.
    """
    if not len(p_tumor_rot) == len(decision_rot) == len(type_rot) == 4:
        raise ValueError("expected one value per rotation (0, 90, 180, 270 degrees)")
    if not 0.0 < t <= 1.0:
        raise ValueError(f"threshold t must be in (0, 1], got {t!r}")
    warnings, notes = [], []
    tumor = [bool(d) for d in decision_rot]
    if not tumor[0]:
        if any(tumor[1:]) or max(float(p) - float(p_tumor_rot[0]) for p in p_tumor_rot[1:]) >= t:
            warnings.append(_item("missed_tumor", "warning", MISSED_TUMOR_TEXT))
    elif not all(tumor) or len({k for k, is_tumor in zip(type_rot, tumor) if is_tumor}) > 1:
        notes.append(_item("orientation_sensitivity", "note", ORIENTATION_TEXT))
    if max_prob < uncertainty:
        notes.append(_item("uncertain", "notice", UNCERTAIN_TEXT.format(limit=uncertainty)))
    return warnings, notes


def rotation_inputs(probs_rot: np.ndarray, class_order: Sequence[str], threshold: float) -> dict:
    """Calibrated probabilities (4 rotations x classes) -> the arguments of :func:`evaluate_guards`, using the A15 rule."""
    probs = np.asarray(probs_rot, float)
    no_idx = list(class_order).index("no")
    decision = decide_threshold(probs, threshold, no_idx)
    return {"p_tumor_rot": [float(v) for v in 1.0 - probs[:, no_idx]],
            "decision_rot": [bool(d != no_idx) for d in decision],
            "type_rot": [None if d == no_idx else list(class_order)[int(d)] for d in decision],
            "max_prob": float(probs[0].max())}


def input_warnings(shape: tuple[int, int], fallback: bool, min_short_side: int) -> list[dict]:
    """Warnings about the upload itself (unreadable or unsupported files never get here: they raise ``InputError``)."""
    out = []
    if fallback:
        out.append(_item("no_brain_region", "warning", NO_BRAIN_TEXT))
    if min(shape) < min_short_side:
        out.append(_item("small_input", "warning", SMALL_INPUT_TEXT.format(side=min(shape), limit=min_short_side)))
    return out
