"""Tumor mask + brain mask + plane -> structured location facts and one sentence (D-015, amended A18).

Why rules and not a model: there are no location labels and no 3D atlas, so the answer is plain geometry relative to the
brain outline of one 2D slice. Conventions: x = column, y = row, row 0 = top of the image.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

SHAPE = (256, 256)
PLANES = {
    "axial": "axial",
    "coronal": "coronal",
    "sagittal": "sagittal",
    "ax": "axial",
    "co": "coronal",
    "sa": "sagittal",
}
CAVEAT = " (approximate, 2D slice; not anatomical lobe localization)"
SIDE_TEXT = {
    "image_left": "image left (patient right if the image follows the radiological display convention)",
    "image_right": "image right (patient left if the image follows the radiological display convention)",
    "midline": "midline",
    "not_applicable": "side: not applicable",
}
# (towards the top, towards the bottom, neither) per plane
VERTICAL_TEXT = {
    "axial": ("anterior", "posterior", "mid (neither clearly anterior nor posterior)"),
    "coronal": ("superior", "inferior", "mid (neither clearly superior nor inferior)"),
    "sagittal": ("superior", "inferior", "mid (neither clearly superior nor inferior)"),
}
AP_MID = "mid (neither clearly anterior nor posterior)"
POSITION_FIELDS = (
    "bbox",
    "centroid",
    "dx_norm",
    "dy_norm",
    "centrality_ratio",
    "side",
    "side_text",
    "centrality",
    "vertical",
    "horizontal",
    "sagittal_ap",
)


def _offset_sign(value: float, band: float) -> int:
    """-1 / 0 / +1 for below / inside / above ±band. Why: the boundary itself counts as the middle."""
    return -1 if value < -band else (1 if value > band else 0)


def _check_inputs(tumor_mask: np.ndarray, brain_mask: np.ndarray, plane: str, cfg: dict) -> str:
    """Fail loudly instead of describing garbage (e.g. a 0/255 mask or a resized one); return the full plane name."""
    if plane not in PLANES:
        raise ValueError(f"plane must be one of {sorted(PLANES)}, got {plane!r}")
    for name, m in (("tumor_mask", tumor_mask), ("brain_mask", brain_mask)):
        if m.dtype != bool or m.shape != SHAPE:
            raise ValueError(f"{name} must be a bool array of shape {SHAPE}, got {m.dtype} {m.shape}")
    if not brain_mask.any():
        raise ValueError("empty brain mask")
    if cfg["sagittal_anterior_side"] not in (None, "left", "right"):
        raise ValueError("sagittal_anterior_side must be null, 'left' or 'right'")
    return PLANES[plane]


def describe_location(tumor_mask: np.ndarray, brain_mask: np.ndarray, plane: str, cfg: dict) -> dict:
    """Location facts of the tumor relative to the brain in this slice.

    Why the union centroid for several regions: one position per image keeps the sentence short; the region count is
    reported next to it so the reader knows the centre may fall between the regions. Offsets are divided by the brain's
    own width, height or equivalent radius so the rules do not depend on head size.

    Returns a dict; for an empty tumor mask every position field is None.
    """
    plane = _check_inputs(tumor_mask, brain_mask, plane, cfg)
    by, bx = np.nonzero(brain_mask)
    bcx, bcy = float(bx.mean()), float(by.mean())
    width, height = int(bx.max() - bx.min() + 1), int(by.max() - by.min() + 1)
    r_eq = math.sqrt(len(bx) / math.pi)
    ys, xs = np.nonzero(tumor_mask)
    info = {
        "plane": plane,
        "empty": len(xs) == 0,
        "n_components": int(ndimage.label(tumor_mask, structure=np.ones((3, 3), dtype=int))[1]),
        "area_px": int(len(xs)),
        "area_pct_brain": 100.0 * len(xs) / len(bx),
        "brain_centroid": [bcx, bcy],
        "brain_width": width,
        "brain_height": height,
        "r_eq": r_eq,
        "outside_brain_px": int((tumor_mask & ~brain_mask).sum()),
        **{k: None for k in POSITION_FIELDS},
    }
    if info["empty"]:
        return info

    cx, cy = float(xs.mean()), float(ys.mean())
    dx, dy = (cx - bcx) / width, (cy - bcy) / height
    ratio = math.hypot(cx - bcx, cy - bcy) / r_eq
    horiz = _offset_sign(dx, cfg["midline_band"])
    vert = _offset_sign(dy, cfg["vertical_band"])
    top, bottom, mid = VERTICAL_TEXT[plane]
    info.update(
        bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        centroid=[cx, cy],
        dx_norm=dx,
        dy_norm=dy,
        centrality_ratio=ratio,
        centrality="central" if ratio < cfg["central_cut"] else "peripheral",
        vertical={-1: top, 0: mid, 1: bottom}[vert],
    )
    if plane == "sagittal":
        # A sagittal slice is seen from the side: image left/right is front/back, not patient left/right.
        info["side"] = "not_applicable"
        front = cfg["sagittal_anterior_side"]
        if front is None:  # orientation not verified: stay image-relative
            info["horizontal"] = {-1: "toward the image left", 0: "horizontally central", 1: "toward the image right"}[
                horiz
            ]
            info["sagittal_ap"] = "not_reported"
        else:
            toward_front = horiz * (-1 if front == "left" else 1)
            info["sagittal_ap"] = {1: "anterior", 0: AP_MID, -1: "posterior"}[toward_front]
    else:
        info["side"] = {-1: "image_left", 0: "midline", 1: "image_right"}[horiz]
    info["side_text"] = SIDE_TEXT[info["side"]]
    return info


def location_sentence(info: dict) -> str:
    """One readable sentence from :func:`describe_location`. Why the fixed ending: the limit travels with the text."""
    if info["empty"]:
        return "No tumor region found." + CAVEAT
    parts = [info["side_text"], info["centrality"], info["vertical"]]
    if info["plane"] == "sagittal":
        parts.append(info["horizontal"] if info["sagittal_ap"] == "not_reported" else info["sagittal_ap"])
    phrase = ", ".join(parts)
    n = info["n_components"]
    head = f"Tumor region: {phrase}" if n == 1 else f"{n} separate regions; position of their combined centre: {phrase}"
    count = "; 1 region" if n == 1 else ""
    return f"{head}; about {info['area_pct_brain']:.1f}% of the brain area{count}{CAVEAT}"
