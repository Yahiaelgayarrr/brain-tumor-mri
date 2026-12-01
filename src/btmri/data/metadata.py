"""Build ``data/processed/metadata.parquet``: one row per classification image (6,000 rows).
``python -m btmri.data.metadata --config configs/audit.yaml``

Why: a single typed table of identity, file properties, intensity summaries and mask geometry is what every later
audit (outliers, duplicates, shortcut probes, splits) reads. Nothing here modifies an image (P1 is read-only).
Segmentation masks are attached by file stem (D-005: the classification and segmentation copies are a mapping).
Columns are documented in docs/04_DATA_AUDIT.md §1 (data dictionary).
"""

from __future__ import annotations

import argparse
import hashlib
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin
from tqdm import tqdm

from btmri.utils.metrics_io import load_config, repo_path

NAN = float("nan")
EXT_FORMAT = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG"}


def rgb_features(arr: np.ndarray) -> tuple[bool, int]:
    """(rgb_identical, rgb_max_channel_diff). 1-channel images are identical by definition (diff 0).

    Why: many "RGB" medical JPEGs are grey images stored in 3 channels; a colour cast would be a shortcut.
    """
    if arr.ndim == 2 or arr.shape[2] == 1:
        return True, 0
    a = arr[..., :3].astype(np.int16)
    d = max(
        int(np.abs(a[..., 0] - a[..., 1]).max()),
        int(np.abs(a[..., 0] - a[..., 2]).max()),
        int(np.abs(a[..., 1] - a[..., 2]).max()),
    )
    return d == 0, d


def largest_component_fraction(binary: np.ndarray) -> float:
    """Area of the largest 8-connected foreground component / image area (0 if no foreground)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0.0
    return float(stats[1:, cv2.CC_STAT_AREA].max()) / binary.size


def intensity_features(gray: np.ndarray, brain_threshold: int, open_kernel: int, near_black: int) -> dict:
    """Global intensity summary of a uint8 grey image plus a quick brain-area estimate.

    brain_frac: pixels > brain_threshold -> morphological opening (open_kernel x open_kernel) -> largest
    8-connected component area / (H*W). otsu_threshold is stored for reference only.
    """
    mask = (gray > brain_threshold).astype(np.uint8)
    k = np.ones((open_kernel, open_kernel), np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    p1, p99 = np.percentile(gray, [1, 99])
    return {
        "int_mean": float(gray.mean()),
        "int_std": float(gray.std()),
        "int_min": int(gray.min()),
        "int_max": int(gray.max()),
        "int_p1": float(p1),
        "int_p99": float(p99),
        "near_black_frac": float((gray <= near_black).mean()),
        "brain_frac": largest_component_fraction(opened),
        "otsu_threshold": float(otsu),
    }


def mask_features(
    raw: np.ndarray, img_h: int, img_w: int, binarize: int = 127, band: tuple[int, int] = (32, 223)
) -> dict:
    """Geometry of a segmentation mask (foreground = raw > binarize), centroid normalised by the mask's own size.

    The raw unique values are kept (n_unique, is_binary) so non-binary masks are reported, not silently fixed.
    Extra (not in the Brief): ``mask_nonbinary_px_frac`` = share of pixels not in {0,255} and ``mask_ambiguous_px`` =
    pixels with value inside ``band`` (default 32..223): if that is ~0 the 127 binarisation is stable, i.e. the
    non-binary values are only edge ringing next to 0/255.
    """
    if raw.ndim == 3:
        raw = raw[..., 0]
    h, w = raw.shape
    uniq = set(np.unique(raw).tolist())
    fg = raw > binarize
    area = int(fg.sum())
    n_comp = int(cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)[0] - 1)
    if area:
        rows, cols = np.nonzero(fg)
        cx, cy = float(cols.mean() / w), float(rows.mean() / h)
    else:
        cx = cy = NAN
    return {
        "mask_area_px": area,
        "mask_area_pct": 100.0 * area / (img_h * img_w),
        "mask_n_components": n_comp,
        "mask_n_unique_raw": len(uniq),
        "mask_is_binary_raw": uniq <= {0, 255} or uniq <= {0, 1},
        "mask_nonbinary_px_frac": float(((raw != 0) & (raw != 255)).mean()),
        "mask_ambiguous_px": int(((raw >= band[0]) & (raw <= band[1])).sum()),
        "mask_size_matches_image": (h, w) == (img_h, img_w),
        "mask_centroid_x_norm": cx,
        "mask_centroid_y_norm": cy,
        "mask_empty": area == 0,
    }


def jpeg_features(im: Image.Image) -> dict:
    """JPEG quantisation-table summary (luma = table 0, chroma = table 1) and chroma subsampling code.

    jpeg_subsampling: 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0, -1 = unknown/greyscale (PIL convention).
    The tables are a camera/export fingerprint, hence a possible source shortcut.
    """
    q = getattr(im, "quantization", None)
    if im.format != "JPEG" or not q:
        return {
            "jpeg_n_qtables": None,
            "jpeg_qt_luma_mean": NAN,
            "jpeg_qt_chroma_mean": NAN,
            "jpeg_qt_hash": None,
            "jpeg_subsampling": None,
        }
    keys = sorted(q)
    try:
        sub = int(JpegImagePlugin.get_sampling(im))
    except Exception:  # noqa: BLE001
        sub = None
    return {
        "jpeg_n_qtables": len(keys),
        "jpeg_qt_luma_mean": float(np.mean(q[keys[0]])),
        "jpeg_qt_chroma_mean": float(np.mean(q[keys[1]])) if len(keys) > 1 else NAN,
        "jpeg_qt_hash": hashlib.sha1(repr([(k, list(q[k])) for k in keys]).encode()).hexdigest(),
        "jpeg_subsampling": sub,
    }


def _row(args: tuple) -> dict:
    raw_dir, rec, seg_rel, mask_rel, p = args
    path = Path(raw_dir) / rec["rel_path"]
    with Image.open(path) as im:
        fmt, mode, (w, h) = im.format, im.mode, im.size
        jf = jpeg_features(im)
        n_ch = len(im.getbands())
        arr = np.asarray(im.copy())
        gray = np.asarray(im.convert("L"))
    ident, diff = rgb_features(arr)
    row = {
        "rel_path": rec["rel_path"],
        "basename": Path(rec["rel_path"]).name,
        "split": rec["split"],
        "folder_label": rec["folder_label"],
        "class_code": rec["class_code"],
        "plane_code": rec["plane_code"],
        "index": int(rec["index"]),
        "sha256": rec["sha256"],
        "seg_image_rel_path": seg_rel,
        "mask_rel_path": mask_rel,
        "ext": rec["ext"],
        "pil_format": fmt,
        "format_matches_ext": EXT_FORMAT.get(rec["ext"]) == fmt,
        "width": w,
        "height": h,
        "aspect": w / h,
        "pil_mode": mode,
        "n_channels": n_ch,
        "rgb_identical": ident,
        "rgb_max_channel_diff": diff,
        "file_bytes": int(rec["bytes"]),
        **jf,
        **intensity_features(gray, p["brain_threshold"], p["brain_open_kernel"], p["near_black_threshold"]),
        "has_mask": mask_rel is not None,
    }
    if mask_rel is not None:
        with Image.open(Path(raw_dir) / mask_rel) as m:
            row.update(mask_features(np.asarray(m), h, w, p["mask_binarize"], tuple(p["mask_ambiguous_band"])))
    return row


DTYPES = {  # explicit dtypes: nullable where NaN is legitimate
    "index": "int64",
    "width": "int64",
    "height": "int64",
    "n_channels": "int64",
    "rgb_max_channel_diff": "int64",
    "file_bytes": "int64",
    "int_min": "int64",
    "jpeg_n_qtables": "Int64",
    "jpeg_subsampling": "Int64",
    "mask_area_px": "Int64",
    "mask_n_components": "Int64",
    "mask_n_unique_raw": "Int64",
    "mask_ambiguous_px": "Int64",
    "mask_is_binary_raw": "boolean",
    "mask_size_matches_image": "boolean",
    "has_mask": "bool",
    "mask_empty": "bool",
    "format_matches_ext": "bool",
    "rgb_identical": "bool",
}
MASK_COLS = [
    "mask_area_px",
    "mask_area_pct",
    "mask_n_components",
    "mask_n_unique_raw",
    "mask_is_binary_raw",
    "mask_nonbinary_px_frac",
    "mask_ambiguous_px",
    "mask_size_matches_image",
    "mask_centroid_x_norm",
    "mask_centroid_y_norm",
    "mask_empty",
]


def build_metadata(cfg: dict) -> pd.DataFrame:
    """One row per classification image; masks attached by stem. Parallel over images."""
    p = cfg["metadata"]
    man = pd.read_csv(repo_path(cfg["paths"]["manifest_csv"]), keep_default_na=False, na_values=[""])
    stem = man["rel_path"].str.rsplit("/", n=1).str[-1].str.rsplit(".", n=1).str[0]
    seg = dict(
        zip(
            stem[(man["task"] == "segmentation") & (man["role"] == "image")],
            man.loc[(man["task"] == "segmentation") & (man["role"] == "image"), "rel_path"],
        )
    )
    msk = dict(
        zip(
            stem[(man["task"] == "segmentation") & (man["role"] == "mask")],
            man.loc[(man["task"] == "segmentation") & (man["role"] == "mask"), "rel_path"],
        )
    )
    cls = man[(man["task"] == "classification") & (man["role"] == "image")]
    raw_dir = str(repo_path(cfg["paths"]["raw_dir"]))
    jobs = []
    for r, s in zip(cls.to_dict("records"), stem[cls.index]):
        jobs.append((raw_dir, r, seg.get(s), msk.get(s), p))
    print(f"indexing {len(jobs)} images with {p['n_workers']} workers")
    with ProcessPoolExecutor(p["n_workers"]) as ex:
        rows = list(
            tqdm(ex.map(_row, jobs, chunksize=32), total=len(jobs), desc="metadata (ETA shown)", mininterval=10)
        )
    df = pd.DataFrame(rows).sort_values("rel_path").reset_index(drop=True)
    for c in MASK_COLS:
        if c not in df:
            df[c] = pd.NA
    df["mask_empty"] = df["mask_empty"].fillna(False)
    for c, t in DTYPES.items():
        df[c] = df[c].astype(t)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    df = build_metadata(cfg)
    out = repo_path(cfg["metadata"]["parquet"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False, engine="pyarrow")
    print(f"wrote {out}: {df.shape}")
    print("NaN counts (non-zero only):")
    print(df.isna().sum()[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
