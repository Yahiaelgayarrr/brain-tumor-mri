"""P2.5 shortcut probes on PROCESSED images — feature extraction (D-004 amendment A9, brief item 6).

Why: P1 showed that file headers, the black frame and JPEG traces reveal the class without any anatomy (no-tumor images
come from a different source). Standardization (crop to the brain, pad, resize, PNG) should remove those clues. These
features measure what could still be read from a processed image *without looking at anatomy*:

  (i)   processed-file metadata  — PNG bytes, width, height, bit depth, colour type (sanity; (i0) = without bytes).
  (ii)  SOURCE-TRACE (the criterion) — statistics of the background OUTSIDE the dilated brain mask (mean, std, share of
        exact zeros, share <= 2, small-value bins, noise = MAD of the Laplacian) + JPEG blockiness INSIDE the brain, measured
        at the original 8-px grid projected into the processed image and at an 8-px grid of the processed image itself.
  (iii) a cropped 8x8 thumbnail of the processed image (coarse anatomy + layout; baseline, NOT the criterion).
  (iv)  supplementary resampling / texture diagnostics inside the brain (not a criterion).
  (P1)  raw-image reference features (raw 8x8 thumbnail, raw native-grid blockiness) for the P1-vs-P2 comparison.

Leakage guard (L1): ``feature_rows`` keeps ONLY dev and official-test rows; the internal-test is never opened.
Everything here is deterministic and fits nothing; fitted parts live in ``probes_p2`` (scikit-learn Pipelines).
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from btmri.audit.probe_features import THUMB_SIZE, thumbnail
from btmri.preprocessing.standardize import load_gray
from btmri.preprocessing.zero_background import dilate, head_mask
from btmri.utils.metrics_io import repo_path

ALLOWED_ROLES = ("dev", "official_test")  # internal_test / excluded-train / dropped rows are never featurised
BG_BINS = ((1, 1), (2, 2), (3, 5), (6, 10), (11, 20))
BG_COLS = ["bg_mean", "bg_std", "bg_zero_frac", "bg_le2_frac", *[f"bg_bin_{a}_{b}" for a, b in BG_BINS], "bg_lap_mad"]
BLK_AXES = ("h", "v", "all")
JPEG_PROJ_COLS = [
    f"blk_proj_{a}" for a in BLK_AXES
]  # original 8-px grid projected into the processed image: tied to the resize scale (A12)
JPEG_P8_COLS = [f"blk_p8_{a}" for a in BLK_AXES]  # the processed image's own 8-px grid (control, scale-free)
JPEG_COLS = JPEG_PROJ_COLS + JPEG_P8_COLS
RAW_BLK_COLS = [f"rawblk_{a}" for a in BLK_AXES]
TEX_COLS = ["tex_lap_var", "tex_fft_hl", "tex_local_noise", "tex_png_bytes_per_px"]
FILE_COLS_I = ["png_log10_bytes", "png_width", "png_height", "png_bit_depth", "png_color_type"]
FILE_COLS_I0 = [c for c in FILE_COLS_I if c != "png_log10_bytes"]
THUMB_P_COLS = [f"pt{i:02d}" for i in range(THUMB_SIZE * THUMB_SIZE)]  # processed thumbnail
THUMB_R_COLS = [f"rt{i:02d}" for i in range(THUMB_SIZE * THUMB_SIZE)]  # raw thumbnail (P1 feature set c)
DIAG_COLS = ["n_outside_px", "n_brain_px", "mask_empty"]
EPS = 1e-3  # intensity units; keeps ratios finite on flat images

#: probe name -> feature columns. ii_bg / ii_jpeg are ablations of (ii) (CV only, to say which half carries the signal).
FEATURE_SETS: dict[str, list[str]] = {
    "i": FILE_COLS_I,
    "i0": FILE_COLS_I0,
    "ii": BG_COLS + JPEG_COLS,
    "iii": THUMB_P_COLS,
    "iv": TEX_COLS,
    "ii_bg": BG_COLS,
    "ii_jpeg": JPEG_COLS,
    # A12 (D-004 item 1): the criterion covers REMOVABLE traces only = background + 8-px-grid blockiness; every projected-grid feature is out
    "ii_a12": BG_COLS + JPEG_P8_COLS,
    # A12 item 2: the scale-locked projected-grid features alone (a documented residual shortcut, not a criterion)
    "res_projgrid": JPEG_PROJ_COLS,
}
PROBE_NAMES = {
    "i": "(i) processed-file metadata",
    "i0": "(i0) file metadata without PNG bytes",
    "ii": "(ii) A9 source trace [superseded by A12; diagnostic]",
    "iii": "(iii) processed 8x8 thumbnail",
    "iv": "(iv) resampling/texture diagnostic",
    "ii_bg": "(ii-bg) background only",
    "ii_jpeg": "(ii-jpeg) blockiness only",
    "ii_a12": "(ii*) removable source trace: background + 8-px-grid blockiness [A12 CRITERION]",
    "res_projgrid": "(res) projected-grid blockiness only [residual shortcut]",
}
MAIN_PROBES = (
    "i",
    "i0",
    "ii",
    "iii",
    "iv",
)  # CV set of P2.5 / P2.5b (the P2.5c official audit uses AUDIT_PROBES in probes_p2)
ABLATION_PROBES = ("ii_bg", "ii_jpeg")  # CV only


# ------------------------------------------------------------------ masks
def brain_mask(gray: np.ndarray, threshold: int, kernel: int) -> np.ndarray:
    """Brain mask = the P2.2 rule + largest contour FILLED; one definition shared with background zeroing (P2.5b)."""
    return head_mask(gray, threshold, kernel)


def dilate_mask(mask: np.ndarray, px: int) -> np.ndarray:
    """Dilate by ``px`` pixels with an elliptical structuring element of diameter 2*px+1."""
    return dilate(mask, px)


# ------------------------------------------------------------------ background (outside the dilated brain)
def background_features(gray: np.ndarray, dilated: np.ndarray) -> dict[str, float]:
    """Source-trace statistics of the pixels OUTSIDE ``dilated`` (all NaN if there are none).

    Exact-zero share and small-value bins capture how clean the black frame is (a re-encoded JPEG leaves 1-5 levels of
    noise, a synthetic frame is exactly 0). The Laplacian is evaluated only where the pixel and its 8 neighbours are
    outside the mask, so brain edges never leak in; MAD = median(|x - median(x)|) is robust to the few non-zero pixels."""
    out_px = ~dilated
    n = int(out_px.sum())
    f = {c: np.nan for c in BG_COLS}
    if n == 0:
        return f
    v = gray[out_px].astype(np.float64)
    f["bg_mean"], f["bg_std"] = float(v.mean()), float(v.std())
    f["bg_zero_frac"], f["bg_le2_frac"] = float((v == 0).mean()), float((v <= 2).mean())
    for a, b in BG_BINS:
        f[f"bg_bin_{a}_{b}"] = float(((v >= a) & (v <= b)).mean())
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=1)
    valid = cv2.erode(
        out_px.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)
    if valid.any():
        x = lap[valid].astype(np.float64)
        f["bg_lap_mad"] = float(np.median(np.abs(x - np.median(x))))
    return f


# ------------------------------------------------------------------ JPEG blockiness
def grid_boundaries(n: int, period: float, phase: float) -> np.ndarray:
    """Indices ``j`` of first differences ``d[j] = |I[j+1] - I[j]|`` that lie on a block boundary of the grid
    ``phase + k * period`` (continuous coordinates: pixel i spans [i, i+1), so a boundary at x sits between pixels
    round(x)-1 and round(x)). Only boundaries strictly inside the array are returned (unique, sorted)."""
    k0 = int(np.floor((0 - phase) / period)) - 1
    k1 = int(np.ceil((n - phase) / period)) + 1
    xs = np.rint(phase + np.arange(k0, k1 + 1) * period).astype(int)
    xs = xs[(xs >= 1) & (xs <= n - 1)]
    return np.unique(xs - 1)


def blockiness(img: np.ndarray, valid: np.ndarray, cols_on: np.ndarray, rows_on: np.ndarray) -> dict[str, float]:
    """Ratio of mean |first difference| ON the block-boundary lines to the mean OFF them (1 = no block structure).

    ``cols_on`` are indices j of horizontal differences (across columns j and j+1), ``rows_on`` of vertical differences.
    Only differences whose BOTH pixels are ``valid`` (inside the brain) count. Returns ratios for horizontal (h), vertical
    (v) and pooled (all) differences; NaN when a side has no samples. EPS keeps flat images finite (ratio exactly 1)."""
    x = img.astype(np.float64)
    out = {}
    dh = np.abs(x[:, 1:] - x[:, :-1])
    vh = valid[:, 1:] & valid[:, :-1]
    dv = np.abs(x[1:, :] - x[:-1, :])
    vv = valid[1:, :] & valid[:-1, :]
    on_h = np.zeros(dh.shape[1], bool)
    on_h[cols_on] = True
    on_v = np.zeros(dv.shape[0], bool)
    on_v[rows_on] = True
    sums = {}
    for name, d, v, on, axis in (("h", dh, vh, on_h, 1), ("v", dv, vv, on_v, 0)):
        m_on = v & (on[None, :] if axis == 1 else on[:, None])
        m_off = v & ~(on[None, :] if axis == 1 else on[:, None])
        sums[name] = (d[m_on].sum(), int(m_on.sum()), d[m_off].sum(), int(m_off.sum()))
        out[name] = _ratio(*sums[name])
    s = [sum(sums[a][i] for a in ("h", "v")) for i in range(4)]
    out["all"] = _ratio(*s)
    return out


def _ratio(sum_on: float, n_on: int, sum_off: float, n_off: int) -> float:
    if n_on == 0 or n_off == 0:
        return float("nan")
    return float((sum_on / n_on + EPS) / (sum_off / n_off + EPS))


def projected_phase(crop0: int, pad: int, scale: float, period: int = 8) -> tuple[float, float]:
    """Where the original 8-px grid falls in the processed image along one axis.

    A raw boundary at x_raw = 8k maps to x_proc = (x_raw - crop0 + pad) * scale. Returns (processed period, phase of the
    first boundary at or after 0), so ``grid_boundaries(n, period, phase)`` lists the projected boundaries."""
    p = period * scale
    first_k = int(np.ceil((crop0 - pad) / period))
    return p, float((first_k * period - crop0 + pad) * scale)


def raw_blockiness(
    raw_gray: np.ndarray, box: tuple[int, int, int, int], threshold: int, kernel: int
) -> dict[str, float]:
    """Blockiness on the RAW image at its native JPEG grid (boundaries at multiples of 8), restricted to brain pixels that
    lie inside the crop box (the part that survives into the processed image)."""
    h, w = raw_gray.shape
    x0, y0, x1, y1 = box
    valid = np.zeros((h, w), bool)
    valid[y0:y1, x0:x1] = brain_mask(raw_gray, threshold, kernel)[y0:y1, x0:x1]
    return blockiness(raw_gray, valid, grid_boundaries(w, 8, 0), grid_boundaries(h, 8, 0))


def processed_blockiness(gray: np.ndarray, brain: np.ndarray, row: dict) -> dict[str, float]:
    """Blockiness inside the brain of a processed image at (a) the projected original grid, (b) the processed 8-px grid."""
    n = gray.shape[0]
    px, phx = projected_phase(int(row["crop_x0"]), int(row["pad_left"]), float(row["scale"]))
    py, phy = projected_phase(int(row["crop_y0"]), int(row["pad_top"]), float(row["scale"]))
    proj = blockiness(gray, brain, grid_boundaries(n, px, phx), grid_boundaries(n, py, phy))
    p8 = blockiness(gray, brain, grid_boundaries(n, 8, 0), grid_boundaries(n, 8, 0))
    return {**{f"blk_proj_{a}": proj[a] for a in BLK_AXES}, **{f"blk_p8_{a}": p8[a] for a in BLK_AXES}}


# ------------------------------------------------------------------ texture / resampling diagnostics (iv)
def texture_features(
    gray: np.ndarray, brain: np.ndarray, png_bytes: int, low: float = 0.125, high: float = 0.25
) -> dict[str, float]:
    """Supplementary diagnostics INSIDE the brain (eroded by 1 px so the mask edge is excluded):
    Laplacian variance (sharpness), log10 of the high/low radial FFT energy ratio (outside the brain replaced by the inside
    mean so the frame does not dominate), local noise = MAD of the residual after a 3x3 median, PNG bytes per brain pixel."""
    f = {c: np.nan for c in TEX_COLS}
    inner = cv2.erode(
        brain.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)
    if inner.sum() < 100:
        return f
    g = gray.astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=1)
    f["tex_lap_var"] = float(lap[inner].astype(np.float64).var())
    res = (g - cv2.medianBlur(gray, 3).astype(np.float32))[inner].astype(np.float64)
    f["tex_local_noise"] = float(np.median(np.abs(res - np.median(res))))
    x = np.where(brain, g, g[brain].mean())
    e = np.abs(np.fft.fft2(x - x.mean())) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(x.shape[0]), np.fft.fftfreq(x.shape[1]), indexing="ij")
    r = np.hypot(fx, fy)
    e_low, e_high = e[(r > 0) & (r < low)].sum(), e[r > high].sum()
    f["tex_fft_hl"] = float(np.log10((e_high + 1e-12) / (e_low + 1e-12)))
    f["tex_png_bytes_per_px"] = float(png_bytes / int(brain.sum()))
    return f


# ------------------------------------------------------------------ file metadata (i)
def png_header(path: str | Path) -> dict[str, float]:
    """Width, height, bit depth, colour type read from the PNG IHDR chunk + file size (no pixel decoding)."""
    b = Path(path).read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n", f"not a PNG: {path}"
    return {
        "png_log10_bytes": float(np.log10(len(b))),
        "png_width": int.from_bytes(b[16:20], "big"),
        "png_height": int.from_bytes(b[20:24], "big"),
        "png_bit_depth": b[24],
        "png_color_type": b[25],
        "_png_bytes": len(b),
    }


# ------------------------------------------------------------------ one image / the whole table
VARIANT_COL = {"unzeroed": "processed_path", "zeroed": "processed_z_path"}


def image_features(
    row: dict, cfg: dict, variant: str = "unzeroed", blur: float = 0.0, halo_corrected: bool = False
) -> dict:
    """All P2.5 feature columns for one image (dict from a metadata row). Runs in a worker process.

    ``variant``: which processed image is read (unzeroed crops/ or zeroed crops_z/). ``blur`` (> 0): Gaussian sigma in px applied
    to the pixels used for the features only (P2.5b diagnostics; the brain mask still comes from the unblurred image).
    ``halo_corrected``: with a blur, widen the "outside" margin by ceil(3 sigma) px, because the blur spills the kept 10-px frame
    ring into the outside zone (diagnostic only)."""
    s, p = cfg["standardize"], cfg["probes_p2"]
    root = repo_path(".")
    proc = root / row[VARIANT_COL[variant]]
    gray = cv2.imread(str(proc), cv2.IMREAD_GRAYSCALE)
    assert gray is not None and gray.shape == (s["out_size"], s["out_size"]), f"bad processed image {proc}"
    brain = brain_mask(gray, s["threshold"], s["morph_kernel"])
    if blur > 0:
        gray = cv2.GaussianBlur(gray, (0, 0), blur)
    margin = p["dilate_px"] + (int(np.ceil(3 * blur)) if (halo_corrected and blur > 0) else 0)
    dil = dilate_mask(brain, margin) if brain.any() else brain
    hdr = png_header(proc)
    png_bytes = hdr.pop("_png_bytes")
    raw_path = repo_path(cfg["paths"]["raw_dir"]) / row["rel_path"]
    raw = load_gray(raw_path)  # PIL convert("L"): the same decoding as P1/P2.2
    box = (int(row["crop_x0"]), int(row["crop_y0"]), int(row["crop_x1"]), int(row["crop_y1"]))
    out = {
        "basename": row["basename"],
        **hdr,
        **background_features(gray, dil),
        **processed_blockiness(gray, brain, row),
        **texture_features(gray, brain, png_bytes, p["fft_low"], p["fft_high"]),
        "n_outside_px": int((~dil).sum()),
        "n_brain_px": int(brain.sum()),
        "mask_empty": bool(not brain.any()),
    }
    out.update({f"rawblk_{a}": v for a, v in raw_blockiness(raw, box, s["threshold"], s["morph_kernel"]).items()})
    out.update(dict(zip(THUMB_P_COLS, thumbnail(proc))))
    out.update(dict(zip(THUMB_R_COLS, thumbnail(raw_path))))
    return out


def feature_rows(meta: pd.DataFrame) -> pd.DataFrame:
    """The ONLY rows that may be featurised: dev + official test (L1). Asserts that no internal-test row slips in."""
    keep = meta[meta["role"].isin(ALLOWED_ROLES)]
    assert not (keep["role"] == "internal_test").any(), "internal-test rows must never be featurised (CLAUDE.md L1)"
    return keep


def _work(args: tuple) -> dict:
    row, cfg, variant, blur, halo = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return image_features(row, cfg, variant, blur, halo)


def build_feature_table(
    meta: pd.DataFrame,
    cfg: dict,
    variant: str = "unzeroed",
    blur: float = 0.0,
    roles: tuple[str, ...] = ALLOWED_ROLES,
    halo_corrected: bool = False,
) -> pd.DataFrame:
    """Feature table for dev + official-test rows (or a subset of ``roles``) in metadata order (parallel).

    Identification columns come from metadata."""
    assert set(roles) <= set(ALLOWED_ROLES)
    rows = feature_rows(meta)
    rows = rows[rows["role"].isin(roles)]
    recs = rows.to_dict("records")
    with ProcessPoolExecutor(cfg["probes_p2"]["workers"]) as ex:
        feats = list(ex.map(_work, [(r, cfg, variant, blur, halo_corrected) for r in recs], chunksize=32))
    ft = pd.DataFrame(feats)
    assert (ft["basename"].to_numpy() == rows["basename"].to_numpy()).all()
    ids = rows[
        [
            "basename",
            "role",
            "split",
            "class_code",
            "plane_code",
            "fold",
            "is_excluded",
            "clean_t1",
            "clean_t2",
            "jpeg_subsampling",
        ]
    ].reset_index(drop=True)
    return pd.concat([ids, ft.drop(columns=["basename"])], axis=1)
