"""P2.3 tier-1 near-duplicate search on the STANDARDIZED (cropped) images (D-005: "computed on raw images in P1 and again on
cropped images in P2; clusters = union of both").

``python -m btmri.preprocessing.ncc_crop --config configs/splits.yaml`` writes ``data/processed/dup_pairs_crop.parquet``
(same schema as ``dup_pairs_t1.parquet``; pairs with NCC >= 0.90).

Why a second pass: the raw pass compares images that still carry different black margins and sizes; after the D-004 crop every
brain fills the frame, so a re-cropped or rescaled copy lands closer to its twin. The NCC code is the P1 code, unchanged
(``btmri.audit.ncc``): 64x64 INTER_AREA, mean-centred, L2-normalised, max over the 8 dihedral transforms, float32, TF32 off.
Reading test images is allowed (L1): nothing is fitted here.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from btmri.audit.ncc import TRANSFORMS, all_pairs, normalise, setup_gpu, to_small
from btmri.preprocessing.exclusions import pixel_hashes
from btmri.utils.metrics_io import load_config, repo_path

PAIR_COLS = [
    "idx_a",
    "idx_b",
    "basename_a",
    "basename_b",
    "split_a",
    "split_b",
    "class_a",
    "class_b",
    "plane_a",
    "plane_b",
    "ncc",
    "transform",
    "pair_type",
    "cross_class",
    "cross_plane",
    "sha_equal",
    "pixel_equal",
    "same_size",
    "same_mode",
    "same_qt_hash",
]


def small_vector(gray256: np.ndarray, size: int = 64) -> tuple[np.ndarray, bool]:
    """One processed image (uint8, any square size) -> normalised 64x64 NCC vector; the same two steps as P1's ``vectorise``."""
    return normalise(to_small(gray256, size))


def _read_small(args: tuple[str, int]) -> np.ndarray:
    """Decode one processed PNG as grayscale and shrink it to the NCC base size (thread-safe: cv2 releases the GIL)."""
    path, size = args
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return to_small(img, size)


def load_processed_small(meta: pd.DataFrame, size: int, workers: int = 8) -> np.ndarray:
    """(N, size, size) uint8 small images of all processed PNGs, in metadata order."""
    with ThreadPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(_read_small, [(str(repo_path(p)), size) for p in meta["processed_path"]])))


def pair_table(meta: pd.DataFrame, pix: list[str], p: dict[str, np.ndarray]) -> pd.DataFrame:
    """Pair table with the schema of ``dup_pairs_t1`` (annotations always refer to the RAW files, as in P1)."""
    a, b = p["idx_a"], p["idx_b"]
    assert len(a) == len(set(zip(a.tolist(), b.tolist()))) and (a < b).all(), "pairs must be unique with i<j"
    col = lambda c: meta[c].to_numpy()  # noqa: E731
    sa, sb = col("split")[a], col("split")[b]
    pt = np.where(sa == sb, np.where(sa == "train", "train-train", "test-test"), "train-test").astype(object)
    pixa = np.array(pix, dtype=object)
    df = pd.DataFrame(
        {
            "idx_a": a,
            "idx_b": b,
            "basename_a": col("basename")[a],
            "basename_b": col("basename")[b],
            "split_a": sa,
            "split_b": sb,
            "class_a": col("class_code")[a],
            "class_b": col("class_code")[b],
            "plane_a": col("plane_code")[a],
            "plane_b": col("plane_code")[b],
            "ncc": p["ncc"],
            "transform": np.array(TRANSFORMS, dtype=object)[p["transform"]],
            "pair_type": pt,
        }
    )
    df["cross_class"] = df["class_a"] != df["class_b"]
    df["cross_plane"] = df["plane_a"] != df["plane_b"]
    df["sha_equal"] = col("sha256")[a] == col("sha256")[b]
    df["pixel_equal"] = pixa[a] == pixa[b]
    df["same_size"] = (col("width")[a] == col("width")[b]) & (col("height")[a] == col("height")[b])
    df["same_mode"] = col("pil_mode")[a] == col("pil_mode")[b]
    df["same_qt_hash"] = col("jpeg_qt_hash")[a] == col("jpeg_qt_hash")[b]
    return df.sort_values(["idx_a", "idx_b"]).reset_index(drop=True)[PAIR_COLS]


def run(cfg: dict) -> dict:
    """Compute and save the cropped-NCC pair table; returns timing info for the JSON."""
    g = cfg["groups"]
    d = load_config(cfg["audit_config"])["duplicates"]
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    assert len(meta) == 6000 and meta["processed_path"].notna().all(), "run `make preprocess` first"
    t0 = time.time()
    small = load_processed_small(meta, d["size"])
    vecs, ok = zip(*(normalise(s) for s in small))
    X, valid = np.stack(vecs), np.array(ok)
    print(f"loaded {len(X)} processed images in {time.time() - t0:.1f}s; zero-norm: {int((~valid).sum())}")
    dev = setup_gpu(d["allow_tf32"])
    res = all_pairs(X, valid, (meta["split"] == "train").to_numpy(), g["keep_min"], d["chunk_rows"], d["size"], dev)
    pix = pixel_hashes(meta, repo_path(cfg["paths"]["raw_dir"]))
    pairs = pair_table(meta, pix, res.pairs)
    out = Path(repo_path(g["pairs_crop_parquet"]))
    pairs.to_parquet(out, index=False)
    print(f"wrote {out} ({len(pairs)} pairs >= {g['keep_min']}; GPU {res.seconds:.1f}s)")
    return {
        "n_pairs": len(pairs),
        "gpu_seconds": res.seconds,
        "zero_norm_images": meta.loc[~valid, "basename"].tolist(),
        "device": str(dev),
        "float32": True,
        "tf32": d["allow_tf32"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/splits.yaml")
    run(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
