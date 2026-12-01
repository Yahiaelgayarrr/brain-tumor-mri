"""P2.2 (D-004 as amended): brain-contour crop -> square zero-pad -> 256x256 PNG, with matching mask PNGs.

``python -m btmri.preprocessing.standardize --config configs/preprocess.yaml``

Why: the raw images come in many sizes, aspect ratios and black frames, which can act as a source fingerprint (P1 probes).
Cropping to the brain, padding to a square and resizing to one size removes those clues. The transform is deterministic and
uses the IMAGE ONLY to decide the crop (the app has no mask); the mask is used only for a safety check (fallback to the full
image if the crop would cut any tumor pixel). Nothing is fitted, so it is applied identically to all 6,000 images.
Writes data/processed/crops/{images,masks}/<stem>.png, 20 new metadata columns, p2_preprocess.json (P2-PRE-003) and two figures.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from btmri.preprocessing.zero_background import zero_background
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

CLASSES = ("gl", "me", "pi", "no")
NEW_COLS = [
    "crop_x0",
    "crop_y0",
    "crop_x1",
    "crop_y1",
    "pad_top",
    "pad_bottom",
    "pad_left",
    "pad_right",
    "scale",
    "interp",
    "processed_path",
    "mask_path",
    "fallback",
    "fallback_reason",
    "contour_area_frac",
    "fg_outside_crop_frac",
    "crop_is_noop",
    "mask_px_raw",
    "mask_px_outside_crop",
    "mask_px_processed",
]
BASE_COLS = 53 + 6  # P1 columns + P2.1 columns


class Stop(Exception):
    """An acceptance expectation failed: print a QUESTION block (CLAUDE.md §2)."""


# ------------------------------------------------------------------ pure functions
def gray_from_pil(im: Image.Image) -> np.ndarray:
    """The one grayscale conversion (PIL "L"), shared with P6 inference so an upload is converted exactly like the training data."""
    return np.asarray(im.convert("L"), dtype=np.uint8)


def load_gray(path: str | Path) -> np.ndarray:
    """Decode to single-channel uint8 (same conversion as P1/P2.1)."""
    with Image.open(path) as im:
        return gray_from_pil(im)


def load_mask(path: str | Path, binarize: int = 127) -> np.ndarray:
    """Raw mask -> boolean (value > binarize), CLAUDE.md §5."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) > binarize


def brain_box(gray: np.ndarray, threshold: int, kernel: int, margin: int) -> dict:
    """Largest external contour of the thresholded, opened+closed image -> bbox + margin, clipped to the image.

    Returns box (x0, y0, x1, y1; x1/y1 exclusive), contour_area_frac and fg_outside_crop_frac (share of above-threshold
    pixels outside that box, i.e. brain parts not in the largest contour). With no contour the box is the full image.
    """
    h, w = gray.shape
    fg = gray > threshold
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    m = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {"box": (0, 0, w, h), "contour_area_frac": 0.0, "fg_outside_crop_frac": 0.0, "has_contour": False}
    c = max(cnts, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(c)
    box = (max(x - margin, 0), max(y - margin, 0), min(x + bw + margin, w), min(y + bh + margin, h))
    outside = fg.copy()
    outside[box[1] : box[3], box[0] : box[2]] = False
    return {
        "box": box,
        "contour_area_frac": float(cv2.contourArea(c)) / (h * w),
        "fg_outside_crop_frac": float(outside.sum()) / max(int(fg.sum()), 1),
        "has_contour": True,
    }


def mask_px_outside(mask: np.ndarray | None, box: tuple[int, int, int, int]) -> int:
    """Number of mask pixels outside the crop box (0 when there is no mask)."""
    if mask is None:
        return 0
    x0, y0, x1, y1 = box
    return int(mask.sum() - mask[y0:y1, x0:x1].sum())


def pad_square(h: int, w: int) -> dict:
    """Centred zero padding that makes an h x w crop square (extra pixel goes bottom/right)."""
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return {"side": s, "pad_top": top, "pad_bottom": s - h - top, "pad_left": left, "pad_right": s - w - left}


def crop_pad_resize(
    arr: np.ndarray, box: tuple[int, int, int, int], pad: dict, out_size: int, nearest: bool = False
) -> tuple[np.ndarray, str]:
    """Crop, zero-pad to square, resize to out_size. Images: INTER_AREA when shrinking, INTER_LINEAR when enlarging;
    masks: nearest. Returns (array, interpolation name; 'none' when the side already equals out_size)."""
    x0, y0, x1, y1 = box
    c = arr[y0:y1, x0:x1]
    c = cv2.copyMakeBorder(
        c, pad["pad_top"], pad["pad_bottom"], pad["pad_left"], pad["pad_right"], cv2.BORDER_CONSTANT, value=0
    )
    s = pad["side"]
    if s == out_size:
        return c, "none"
    if nearest:
        return cv2.resize(c, (out_size, out_size), interpolation=cv2.INTER_NEAREST), "nearest"
    name, flag = ("area", cv2.INTER_AREA) if s > out_size else ("linear", cv2.INTER_LINEAR)
    return cv2.resize(c, (out_size, out_size), interpolation=flag), name


def standardize_one(gray: np.ndarray, mask: np.ndarray | None, p: dict) -> dict:
    """The whole per-image transform. Returns processed image/mask and every parameter stored in the metadata."""
    h, w = gray.shape
    bb = brain_box(gray, p["threshold"], p["morph_kernel"], p["crop_margin"])
    box, reason = bb["box"], None
    if bb["contour_area_frac"] < p["fallback_contour_frac"]:
        reason = "small_contour"
    elif mask_px_outside(mask, box) > 0:
        reason = "mask_outside_crop"
    if reason:
        box = (0, 0, w, h)
    pad = pad_square(box[3] - box[1], box[2] - box[0])
    img, interp = crop_pad_resize(gray, box, pad, p["out_size"])
    out = {
        "image": img,
        "mask": None,
        "crop_x0": box[0],
        "crop_y0": box[1],
        "crop_x1": box[2],
        "crop_y1": box[3],
        **{k: pad[k] for k in ("pad_top", "pad_bottom", "pad_left", "pad_right")},
        "scale": p["out_size"] / pad["side"],
        "interp": interp,
        "fallback": reason is not None,
        "fallback_reason": reason,
        "contour_area_frac": bb["contour_area_frac"],
        "fg_outside_crop_frac": bb["fg_outside_crop_frac"],
        "crop_is_noop": bool((box[2] - box[0]) * (box[3] - box[1]) > p["noop_box_frac"] * h * w),
        "mask_px_raw": 0,
        "mask_px_outside_crop": 0,
        "mask_px_processed": 0,
    }
    zb = p.get("zero_background") or {}
    if zb.get("enabled"):  # P2.5b (A9): image-only background zeroing as the last step of the single entry point
        out["image_z"] = zero_background(img, int(zb["dilation_px"]), p["threshold"], p["morph_kernel"])
    if mask is not None:
        mm, _ = crop_pad_resize(mask.astype(np.uint8) * 255, box, pad, p["out_size"], nearest=True)
        mm = ((mm > p["mask_binarize"]) * 255).astype(np.uint8)
        out.update(
            mask=mm,
            mask_px_raw=int(mask.sum()),
            mask_px_outside_crop=mask_px_outside(mask, box),
            mask_px_processed=int((mm > 0).sum()),
        )
    return out


def to_original_coords(
    row: dict | pd.Series,
    xy: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    orig_hw: tuple[int, int] | None = None,
):
    """Map processed-image results back to the ORIGINAL image (needed by the P6 app).

    ``row`` holds crop_x0.., pad_*, scale. Either ``xy`` (N x 2 array of (x, y) in processed pixels, continuous
    coordinates where a pixel i spans [i, i+1)) -> returns N x 2 original coordinates, or ``mask`` (out x out array) with
    ``orig_hw`` (H, W) -> returns an H x W array (nearest-neighbour; area outside the crop stays 0).
    """
    sc = float(row["scale"])
    if xy is not None:
        a = np.asarray(xy, dtype=float)
        return np.stack(
            [a[:, 0] / sc - row["pad_left"] + row["crop_x0"], a[:, 1] / sc - row["pad_top"] + row["crop_y0"]], axis=1
        )
    assert mask is not None and orig_hw is not None, "give xy, or mask + orig_hw"
    bw, bh = int(row["crop_x1"] - row["crop_x0"]), int(row["crop_y1"] - row["crop_y0"])
    side = bw + int(row["pad_left"] + row["pad_right"])
    big = (
        cv2.resize(mask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST)
        if side != mask.shape[0]
        else mask.astype(np.uint8)
    )
    inner = big[int(row["pad_top"]) : int(row["pad_top"]) + bh, int(row["pad_left"]) : int(row["pad_left"]) + bw]
    full = np.zeros(orig_hw, dtype=mask.dtype)
    full[int(row["crop_y0"]) : int(row["crop_y1"]), int(row["crop_x0"]) : int(row["crop_x1"])] = inner.astype(
        mask.dtype
    )
    return full


def dice_iou(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Dice and IoU of two boolean masks (both empty -> 1.0)."""
    inter, sa, sb = int((a & b).sum()), int(a.sum()), int(b.sum())
    union = sa + sb - inter
    return (2 * inter / (sa + sb) if sa + sb else 1.0), (inter / union if union else 1.0)


# ------------------------------------------------------------------ dataset driver
def _work(args: tuple) -> dict:
    """Process one image (runs in a worker): read, transform, write PNGs, return the parameter row."""
    raw, rel, mrel, stem, p, out_img, out_msk = args
    gray = load_gray(Path(raw) / rel)
    mask = load_mask(Path(raw) / mrel, p["mask_binarize"]) if mrel else None
    if mask is not None and mask.shape != gray.shape:
        raise Stop(f"{stem}: mask shape {mask.shape} != image shape {gray.shape}")
    r = standardize_one(gray, mask, p)
    ip = Path(out_img) / f"{stem}.png"
    cv2.imwrite(str(ip), r.pop("image"), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    iz = r.pop("image_z", None)
    if (
        iz is not None
    ):  # zeroed variant (P2.5b); metadata columns for it are owned by btmri.preprocessing.zero_background
        zdir = Path(p["zero_background"]["out_images"])
        (repo_path(zdir) if not zdir.is_absolute() else zdir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str((repo_path(zdir) if not zdir.is_absolute() else zdir) / f"{stem}.png"),
            iz,
            [cv2.IMWRITE_PNG_COMPRESSION, 6],
        )
    mm = r.pop("mask")
    r["processed_path"] = str(Path(p["out_images_rel"]) / f"{stem}.png")
    r["mask_path"] = None
    if mm is not None:
        cv2.imwrite(str(Path(out_msk) / f"{stem}.png"), mm, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        r["mask_path"] = str(Path(p["out_masks_rel"]) / f"{stem}.png")
    return r


def tasks(meta: pd.DataFrame, cfg: dict, subset: list[int] | None = None) -> list[tuple]:
    s = dict(
        cfg["standardize"],
        out_images_rel=cfg["standardize"]["out_images"],
        out_masks_rel=cfg["standardize"]["out_masks"],
    )
    raw, oi, om = repo_path(cfg["paths"]["raw_dir"]), repo_path(s["out_images"]), repo_path(s["out_masks"])
    oi.mkdir(parents=True, exist_ok=True), om.mkdir(parents=True, exist_ok=True)
    idx = range(len(meta)) if subset is None else subset
    return [
        (
            str(raw),
            meta["rel_path"].iat[i],
            meta["mask_rel_path"].iat[i] if isinstance(meta["mask_rel_path"].iat[i], str) else None,
            Path(meta["basename"].iat[i]).stem,
            s,
            str(oi),
            str(om),
        )
        for i in idx
    ]


def run_all(meta: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Process every image in parallel; returns the 20 new columns aligned with meta."""
    with ProcessPoolExecutor(cfg["standardize"]["workers"]) as ex:
        rows = list(ex.map(_work, tasks(meta, cfg), chunksize=32))
    df = pd.DataFrame(rows)[NEW_COLS]
    for c in ("fallback", "crop_is_noop"):
        df[c] = df[c].astype(bool)
    df["fallback_reason"] = df["fallback_reason"].astype("string")
    df["mask_path"] = df["mask_path"].astype("string")
    return df


def annotation_agreement(meta: pd.DataFrame, cfg: dict) -> dict:
    """P2.1 dropped-vs-kept exact-duplicate tumor pairs: Dice/IoU between the two raw binarized masks."""
    import json

    pairs = json.load(open(repo_path(cfg["paths"]["metrics_dir"]) / "p2_dedup_actions.json"))["metrics"][
        "dropped_pairs"
    ]
    mi = meta.set_index("basename")
    raw, bz = repo_path(cfg["paths"]["raw_dir"]), cfg["standardize"]["mask_binarize"]
    recs = []
    for r in pairs:
        if r["class"] == "no":
            continue
        a, b = (
            load_mask(raw / mi.at[r["dropped"], "mask_rel_path"], bz),
            load_mask(raw / mi.at[r["kept"], "mask_rel_path"], bz),
        )
        d, i = dice_iou(a, b)
        recs.append(
            {
                "dropped": r["dropped"],
                "kept": r["kept"],
                "class": r["class"],
                "dice": d,
                "iou": i,
                "identical": bool((a == b).all()),
                "area_dropped": int(a.sum()),
                "area_kept": int(b.sum()),
            }
        )
    df = pd.DataFrame(recs)

    def stat(x):
        return {
            "n": len(x),
            "mean": float(x["dice"].mean()),
            "median": float(x["dice"].median()),
            "min": float(x["dice"].min()),
            "iou_mean": float(x["iou"].mean()),
            "iou_median": float(x["iou"].median()),
            "iou_min": float(x["iou"].min()),
        }

    diff = df[~df["identical"]].sort_values("dice")
    return {
        "label": "annotation agreement on identical images (an upper reference for segmentation Dice), not a model result",
        "all_pairs": stat(df),
        "differing_pairs": stat(diff),
        "n_identical": int(df["identical"].sum()),
        "differing_list": diff.to_dict("records"),
    }


def by_split_class(meta: pd.DataFrame, flag: pd.Series) -> dict:
    return {
        s: {c: int((flag & (meta["split"] == s) & (meta["class_code"] == c)).sum()) for c in CLASSES}
        for s in ("train", "test")
    }


def summarize(meta: pd.DataFrame, cfg: dict, runtime_s: float) -> dict:
    """Everything in p2_preprocess.json except the parameters-as-config (already in the record's config)."""
    s = cfg["standardize"]
    tum = meta[meta["mask_path"].notna()]
    ratio = tum["mask_px_processed"] / (tum["mask_px_raw"] * tum["scale"] ** 2)
    fb = meta[meta["fallback"]]
    fg = meta["fg_outside_crop_frac"]
    low = meta[meta["brain_frac"] < s["low_brain_frac"]].sort_values("brain_frac")

    def dist(col):
        return {
            sp: {
                c: {
                    str(k): int(v)
                    for k, v in meta[(meta.split == sp) & (meta.class_code == c)][col].value_counts().items()
                }
                for c in CLASSES
            }
            for sp in ("train", "test")
        }

    return {
        "parameters": {
            k: s[k]
            for k in ("threshold", "morph_kernel", "crop_margin", "fallback_contour_frac", "out_size", "mask_binarize")
        },
        "interpolation_rule": "INTER_AREA when the padded side > 256 (shrinking), INTER_LINEAR when < 256 (enlarging), 'none' when == 256; masks nearest",
        "n_images_processed": len(meta),
        "n_masks_processed": int(len(tum)),
        "n_excluded_and_dropped_also_processed": {
            "excluded": int(meta["is_excluded"].sum()),
            "dedup_drop": int(meta["dedup_drop"].sum()),
        },
        "fallback": {
            "n": len(fb),
            "by_reason": {str(k): int(v) for k, v in fb["fallback_reason"].value_counts().items()},
            "per_split_class": by_split_class(meta, meta["fallback"]),
            "basenames": fb[
                ["basename", "split", "class_code", "fallback_reason", "contour_area_frac", "brain_frac"]
            ].to_dict("records"),
        },
        "mask_pixels_lost_total": int(meta["mask_px_outside_crop"].sum()),
        "masks_emptied_after_resize": int((tum["mask_px_processed"] == 0).sum()),
        "area_ratio": {
            "definition": "mask_px_processed / (mask_px_raw * scale^2)",
            "min": float(ratio.min()),
            "median": float(ratio.median()),
            "max": float(ratio.max()),
            "n_outside_0.8_1.25": int(((ratio < 0.8) | (ratio > 1.25)).sum()),
            "min_basename": tum.loc[ratio.idxmin(), "basename"],
            "max_basename": tum.loc[ratio.idxmax(), "basename"],
        },
        "scale": {
            "min": float(meta["scale"].min()),
            "median": float(meta["scale"].median()),
            "max": float(meta["scale"].max()),
        },
        "interpolation_per_split_class": dist("interp"),
        "crop_is_noop_per_split_class": by_split_class(meta, meta["crop_is_noop"]),
        "crop_is_noop_total": int(meta["crop_is_noop"].sum()),
        "fg_outside_crop_frac": {
            "n_gt_1pct": int((fg > 0.01).sum()),
            "n_gt_5pct": int((fg > 0.05).sum()),
            "per_split_class_gt_1pct": by_split_class(meta, fg > 0.01),
            "max": float(fg.max()),
            "top10": meta.nlargest(10, "fg_outside_crop_frac")[
                ["basename", "split", "class_code", "fg_outside_crop_frac"]
            ].to_dict("records"),
        },
        "contour_area_frac": {
            "min": float(meta["contour_area_frac"].min()),
            "median": float(meta["contour_area_frac"].median()),
        },
        "low_brain_frac_images": {
            "threshold": s["low_brain_frac"],
            "n": len(low),
            "images": [
                {
                    "basename": r.basename,
                    "class": r.class_code,
                    "split": r.split,
                    "brain_frac": r.brain_frac,
                    "box": [r.crop_x0, r.crop_y0, r.crop_x1, r.crop_y1],
                    "fallback": bool(r.fallback),
                    "fallback_reason": None if pd.isna(r.fallback_reason) else str(r.fallback_reason),
                    "mask_px_raw": int(r.mask_px_raw),
                    "mask_px_outside_crop": int(r.mask_px_outside_crop),
                }
                for r in low.itertuples()
            ],
        },
        "annotation_agreement": annotation_agreement(meta, cfg),
        "runtime_s": runtime_s,
    }


def idempotence_check(meta: pd.DataFrame, cfg: dict) -> dict:
    """Re-run a seeded sample of images and compare the PNG bytes with what is on disk (deterministic writer)."""
    n = cfg["standardize"]["idempotence_sample"]
    sub = sorted(np.random.default_rng(cfg["seed"]).choice(len(meta), n, replace=False).tolist())
    tk = tasks(meta, cfg, sub)
    before = {
        t[3]: ((Path(t[5]) / f"{t[3]}.png").read_bytes(), (Path(t[6]) / f"{t[3]}.png").read_bytes() if t[2] else None)
        for t in tk
    }
    for t in tk:
        _work(t)
    same = all(
        before[t[3]][0] == (Path(t[5]) / f"{t[3]}.png").read_bytes()
        and (before[t[3]][1] is None or before[t[3]][1] == (Path(t[6]) / f"{t[3]}.png").read_bytes())
        for t in tk
    )
    return {"n_sampled": n, "bytes_identical": bool(same)}


def main() -> None:
    from btmri.preprocessing import standardize_figures as figs

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preprocess.yaml")
    ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    meta_path = repo_path(cfg["paths"]["metadata_parquet"])
    meta = pd.read_parquet(meta_path)
    later = meta[
        [c for c in meta.columns[BASE_COLS:] if c not in NEW_COLS]
    ]  # columns of later P2 tasks (P2.3 groups ...) stay after ours
    meta = meta.iloc[:, :BASE_COLS]
    if meta.shape != (6000, BASE_COLS):
        print(
            f"===== QUESTION =====\nTASK: P2.2\nBLOCKER: metadata shape {meta.shape} != (6000, {BASE_COLS}); run `make exclusions` first\n===================="
        )
        sys.exit(2)
    t0 = time.time()
    try:
        new = run_all(meta, cfg)
        full = pd.concat([meta, new], axis=1)
        full_later = pd.concat([full, later], axis=1)
        lost, emptied = (
            int(full["mask_px_outside_crop"].sum()),
            int(((full["mask_path"].notna()) & (full["mask_px_processed"] == 0)).sum()),
        )
        if lost or emptied or full["mask_path"].notna().sum() != 4793:
            raise Stop(
                f"mask pixels lost={lost}, masks emptied={emptied}, masks written={int(full['mask_path'].notna().sum())} (expected 0, 0, 4793)"
            )
    except Stop as e:
        print(f"===== QUESTION =====\nTASK: P2.2\nBLOCKER: {e}\n====================")
        sys.exit(2)
    full_later.to_parquet(meta_path, index=False)
    chk = pd.read_parquet(meta_path)
    assert len(chk) == 6000 and list(chk.columns[BASE_COLS : BASE_COLS + len(NEW_COLS)]) == NEW_COLS
    runtime = time.time() - t0
    m = summarize(chk, cfg, runtime)
    m["idempotence_sample"] = idempotence_check(chk, cfg)
    arts = [
        "data/processed/metadata.parquet",
        cfg["standardize"]["out_images"],
        cfg["standardize"]["out_masks"],
        "reports/figures/p2_preprocess_before_after.png",
        "reports/figures/p2_lowbrain_review.png",
    ]
    figs.make_figures(chk, cfg)
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p2_preprocess.json",
        run_id="P2-PRE-003",
        phase=2,
        task="PRE",
        cfg=cfg,
        split="all_6000",
        artifacts=arts,
        metrics=m,
    )
    f = m["fallback"]
    print(
        f"processed {m['n_images_processed']} images, {m['n_masks_processed']} masks in {runtime:.0f}s | lost px {m['mask_pixels_lost_total']} | emptied {m['masks_emptied_after_resize']}"
    )
    print(
        f"fallback {f['n']} {f['by_reason']} | noop {m['crop_is_noop_total']} | fg_outside >1%: {m['fg_outside_crop_frac']['n_gt_1pct']} | idempotent {m['idempotence_sample']}"
    )
    print(
        "area ratio",
        {k: m["area_ratio"][k] for k in ("min", "median", "max")},
        "| dice agreement",
        m["annotation_agreement"]["all_pairs"],
    )


if __name__ == "__main__":
    main()
