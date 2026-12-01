"""P2.6b (D-004 A12, D-012 A12): per-image original-resolution metadata and DEV-only reference values (run P2-PRE-007).

``orig_crop_side_px`` = side (px) of the zero-padded square crop BEFORE it was resized to 256 (= 256 / scale). It is the "original
resolution" of the image as the network sees it, and the quantity the no-tumor source differs in (residual shortcut, A12).
The column is computed for every row from crop-box metadata only (no image is read, nothing is fitted). Everything FITTED, i.e. the
no-tumor median target and the quartile bin edges, uses DEV rows (``load_folds()``) only (L1); the edges are then applied as fixed
constants to all rows. Idempotent: re-running overwrites its own columns, JSON block and the marked YAML block.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from btmri.data.splits import load_folds
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P2-PRE-007"
JSON_PATH = "reports/metrics/p2_resolution_reference.json"
BIN_LABELS = ["Q1", "Q2", "Q3", "Q4"]
RESOLUTION_COLS = ("orig_crop_side_px", "orig_side_bin")
ANCHOR_COL = "processed_z_path"
CLASSES = ["gl", "me", "pi", "no"]


def crop_side_px(meta: pd.DataFrame, out_size: int = 256) -> pd.Series:
    """Side of the padded square before resizing, from crop box + pad; asserted equal to out_size / scale (within 1 px) and square."""
    w = meta["crop_x1"] - meta["crop_x0"] + meta["pad_left"] + meta["pad_right"]
    h = meta["crop_y1"] - meta["crop_y0"] + meta["pad_top"] + meta["pad_bottom"]
    assert (w == h).all(), "padded crop is not square"
    assert ((w - np.round(out_size / meta["scale"].astype(float))).abs() <= 1).all(), (
        "crop side inconsistent with scale"
    )
    return w.astype(int)


def assign_bin(side: pd.Series, inner_edges: list[float]) -> pd.Series:
    """Quartile bin label: Q1 = side <= e1, Q2 <= e2, Q3 <= e3, Q4 above (right-inclusive; edges are dev quartiles)."""
    idx = np.searchsorted(np.asarray(inner_edges, float), side.to_numpy(float), side="left")
    return pd.Series(np.array(BIN_LABELS, dtype=object)[idx], index=side.index)


def place_resolution_columns(meta: pd.DataFrame, side: pd.Series, bins: pd.Series) -> pd.DataFrame:
    """Put ``orig_crop_side_px`` / ``orig_side_bin`` at their canonical position, just before ``processed_z_path``.

    Why (P7.2): plain assignment keeps an existing column where it is and appends a new one, so the column order (and the file
    bytes) depended on how often the chain had run. Without the anchor column (zeroing not run) the two go last.
    """
    out = meta.drop(columns=list(RESOLUTION_COLS), errors="ignore")
    at = out.columns.get_loc(ANCHOR_COL) if ANCHOR_COL in out.columns else len(out.columns)
    for offset, (name, values) in enumerate(zip(RESOLUTION_COLS, (side, bins))):
        out.insert(at + offset, name, values)
    return out


def _stats(s: pd.Series) -> dict:
    q1, q3 = s.quantile([0.25, 0.75])
    return {
        "n": int(len(s)),
        "median": float(s.median()),
        "iqr": [float(q1), float(q3)],
        "min": int(s.min()),
        "max": int(s.max()),
    }


def build_reference(dev: pd.DataFrame) -> dict:
    """Reference values from DEV rows only (``dev`` must carry class_code and orig_crop_side_px)."""
    side = dev["orig_crop_side_px"]
    target = int(round(float(dev.loc[dev["class_code"] == "no", "orig_crop_side_px"].median())))
    tum = dev[dev["class_code"] != "no"]["orig_crop_side_px"]
    q = [float(x) for x in side.quantile([0.25, 0.5, 0.75])]
    bins = assign_bin(side, q)
    counts = {c: {b: int(((dev["class_code"] == c) & (bins == b)).sum()) for b in BIN_LABELS} for c in CLASSES}
    return {
        "per_class": {c: _stats(dev.loc[dev["class_code"] == c, "orig_crop_side_px"]) for c in CLASSES},
        "all_dev": _stats(side),
        "counterfactual_target_side_px": target,
        "no_tumor_dev_median_unrounded": float(dev.loc[dev["class_code"] == "no", "orig_crop_side_px"].median()),
        "share_dev_tumor_side_le_target": float((tum <= target).mean()),
        "n_dev_tumor": int(len(tum)),
        "scale_bins": {
            "definition": "dev quartiles of orig_crop_side_px over all classes; Q1 <= e1 < Q2 <= e2 < Q3 <= e3 < Q4",
            "inner_edges_px": q,
            "labels": BIN_LABELS,
            "per_class_counts": counts,
            "bin_totals": {b: int((bins == b).sum()) for b in BIN_LABELS},
        },
    }


def write_yaml_block(ref: dict) -> None:
    """Replace the marked ``resolution_reference`` block of configs/preprocess.yaml (comments elsewhere are preserved)."""
    p = repo_path("configs/preprocess.yaml")
    e = ref["scale_bins"]["inner_edges_px"]
    block = (
        "  # RESREF BEGIN\n  resolution_reference:\n"
        f"    counterfactual_target_side_px: {ref['counterfactual_target_side_px']}   # no-tumor DEV median orig_crop_side_px (P3 counterfactual target)\n"
        f"    scale_bin_inner_edges_px: [{', '.join(f'{x:g}' for x in e)}]   # dev quartiles; labels Q1..Q4\n"
        "    counterfactual:                           # P2.6b-fix1: A12 item 3 in RAW space (btmri.data.counterfactual)\n"
        "      space: raw\n"
        f"      target_side: {ref['counterfactual_target_side_px']}                       # = counterfactual_target_side_px above (no-tumor dev median)\n"
        "      variants: {A1: {jpeg_quality: null}, A2: {jpeg_quality: 90}}   # A2 adds a JPEG round trip at the target size\n"
        f"    provenance: {JSON_PATH}\n  # RESREF END"
    )
    t = re.sub(r"  # RESREF BEGIN.*?  # RESREF END", lambda _: block, p.read_text(), flags=re.S)
    p.write_text(t)


def main() -> None:
    cfg = load_config("configs/preprocess.yaml")
    mp = repo_path(cfg["paths"]["metadata_parquet"])
    meta = pd.read_parquet(mp)
    meta["orig_crop_side_px"] = crop_side_px(meta, cfg["standardize"]["out_size"]).astype("int64")
    dev_names = set(load_folds()["basename"])
    dev = meta[meta["basename"].isin(dev_names)]
    assert len(dev) == len(dev_names) and (dev["role"].astype(str) == "dev").all(), "reference must use dev rows only"
    ref = build_reference(dev)
    bins = assign_bin(meta["orig_crop_side_px"], ref["scale_bins"]["inner_edges_px"])
    place_resolution_columns(meta, meta["orig_crop_side_px"], bins).to_parquet(mp, index=False)
    write_metrics_json(
        repo_path(JSON_PATH),
        run_id=RUN_ID,
        phase=2,
        task="PRE",
        cfg=cfg,
        metrics={"rows_used": "dev only (load_folds())", "n_dev": int(len(dev)), **ref},
        artifacts=[JSON_PATH, cfg["paths"]["metadata_parquet"], "configs/preprocess.yaml"],
        split="dev (all folds)",
    )
    write_yaml_block(ref)
    print(
        "target",
        ref["counterfactual_target_side_px"],
        "edges",
        ref["scale_bins"]["inner_edges_px"],
        "share<=target",
        round(ref["share_dev_tumor_side_le_target"], 3),
    )
    print(ref["scale_bins"]["per_class_counts"])


if __name__ == "__main__":
    main()
