"""P1.1 step 9 (run P1-AUD-002): link every segmentation image to its classification copy.
``python -m btmri.audit.p1_cls_seg_mapping --config configs/audit.yaml`` -> reports/metrics/p1_cls_seg_mapping.json

Why (D-005): the two task folders hold the same slices. They are a MAPPING, not duplicates, but we must know
whether the copies are byte-identical, pixel-identical or different, and whether any pair crosses train/test
(a cross-task split mismatch would be leakage). Match key = file stem; fallback = sha256.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from btmri.utils.metrics_io import load_config, manifest_hash, repo_path, write_metrics_json

RUN_ID = "P1-AUD-002"


def _stem(rel_path: str) -> str:
    return rel_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def _compare(args: tuple[str, str]) -> dict:
    """Decode both files; return shape/mode info and |diff| stats (shape mismatch -> no pixel stats)."""
    a, b = args
    with Image.open(a) as ia, Image.open(b) as ib:
        ia.load()
        ib.load()
        xa, xb = np.asarray(ia), np.asarray(ib)
        out = {"shape_a": list(xa.shape), "shape_b": list(xb.shape), "mode_a": ia.mode, "mode_b": ib.mode}
    if xa.shape != xb.shape:
        out.update(shape_mismatch=True, max_diff=None, mean_diff=None)
    else:
        d = np.abs(xa.astype(np.int16) - xb.astype(np.int16))
        out.update(shape_mismatch=False, max_diff=int(d.max()), mean_diff=float(d.mean()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    cap = cfg["mapping"]["list_cap"]
    raw = repo_path(cfg["paths"]["raw_dir"])
    df = pd.read_csv(repo_path(cfg["paths"]["manifest_csv"]), keep_default_na=False, na_values=[""])
    cls = df[(df["task"] == "classification") & (df["role"] == "image")].copy()
    seg = df[(df["task"] == "segmentation") & (df["role"] == "image")].copy()
    msk = df[(df["task"] == "segmentation") & (df["role"] == "mask")].copy()
    for d in (cls, seg, msk):
        d["stem"] = d["rel_path"].map(_stem)

    cls_stem_unique = bool(cls["stem"].is_unique)
    cls_by_stem = cls.drop_duplicates("stem").set_index("stem")
    cls_by_sha: dict[str, list[str]] = cls.groupby("sha256")["stem"].apply(list).to_dict()

    rows, unmatched = [], []
    for r in seg.itertuples():
        if r.stem in cls_by_stem.index:
            rows.append((r, cls_by_stem.loc[r.stem], "stem"))
        elif r.sha256 in cls_by_sha:  # fallback: same bytes under another name
            rows.append((r, cls_by_stem.loc[cls_by_sha[r.sha256][0]], "sha256"))
        else:
            unmatched.append(r.rel_path)

    byte_identical, need_pixels = [], []
    for r, c, how in rows:
        (byte_identical if r.sha256 == c["sha256"] else need_pixels).append((r, c, how))
    jobs = [(str(raw / r.rel_path), str(raw / c["rel_path"])) for r, c, _ in need_pixels]
    with ProcessPoolExecutor(cfg["mapping"]["pixel_compare_workers"]) as ex:
        cmp = list(ex.map(_compare, jobs, chunksize=16))
    pix_identical, pix_different = [], []
    for (r, c, how), res in zip(need_pixels, cmp):
        item = {"seg": r.rel_path, "cls": c["rel_path"], "matched_by": how, **res}
        (pix_identical if (not res["shape_mismatch"] and res["max_diff"] == 0) else pix_different).append(item)

    # split / class / plane agreement between the two copies (filename codes + folder labels)
    def disagreements(field_s: str, field_c: str) -> list[dict]:
        return [
            {"seg": r.rel_path, "cls": c["rel_path"], "seg_value": getattr(r, field_s), "cls_value": c[field_c]}
            for r, c, _ in rows
            if getattr(r, field_s) != c[field_c]
        ]

    split_mm = disagreements("split", "split")
    folder_split_mm = [
        {"seg": r.rel_path, "cls": c["rel_path"]} for r, c, _ in rows if r.folder_split != c["folder_split"]
    ]
    class_mm = disagreements("class_code", "class_code")
    plane_mm = disagreements("plane_code", "plane_code")

    matched_cls_stems = {c.name for _, c, _ in rows}
    tumor_cls = cls[cls["class_code"] != "no"]
    tumor_no_seg = tumor_cls[~tumor_cls["stem"].isin(set(seg["stem"]))]
    nt_cls = cls[cls["class_code"] == "no"]
    nt_with_seg = seg[seg["class_code"] == "no"]
    nt_with_mask = msk[msk["class_code"] == "no"]
    nt_stem_has_seg = nt_cls[nt_cls["stem"].isin(set(seg["stem"]) | set(msk["stem"]))]

    n_seg = len(seg)
    total_check = len(byte_identical) + len(pix_identical) + len(pix_different) + len(unmatched)
    diff_stats = {
        "max_of_max_abs_diff": max((i["max_diff"] for i in pix_different if i["max_diff"] is not None), default=None),
        "mean_of_mean_abs_diff": (
            float(np.mean([i["mean_diff"] for i in pix_different if i["mean_diff"] is not None]))
            if any(i["mean_diff"] is not None for i in pix_different)
            else None
        ),
        "n_shape_mismatch": sum(i["shape_mismatch"] for i in pix_different),
    }
    metrics = {
        "n_cls_images": len(cls),
        "n_seg_images": n_seg,
        "n_seg_masks": len(msk),
        "cls_stems_unique": cls_stem_unique,
        "matched_by": {
            "stem": sum(h == "stem" for _, _, h in rows),
            "sha256_fallback": sum(h == "sha256" for _, _, h in rows),
        },
        "n_byte_identical": len(byte_identical),
        "n_not_byte_identical_but_pixel_identical": len(pix_identical),
        "n_pixel_different": len(pix_different),
        "pixel_different_stats": diff_stats,
        "n_seg_images_without_cls_counterpart": len(unmatched),
        "seg_images_without_cls": unmatched[:cap],
        "mapping_total_check": {"sum": total_check, "n_seg_images": n_seg, "ok": total_check == n_seg},
        "pixel_identical_pairs": pix_identical[:cap],
        "pixel_different_pairs": pix_different[:cap],
        "n_tumor_cls_images": len(tumor_cls),
        "n_tumor_cls_without_seg": len(tumor_no_seg),
        "tumor_cls_without_seg": tumor_no_seg["rel_path"].tolist()[:cap],
        "n_no_tumor_cls_images": len(nt_cls),
        "no_tumor_seg_images": len(nt_with_seg),
        "no_tumor_masks": len(nt_with_mask),
        "no_tumor_cls_images_whose_stem_has_seg_or_mask": len(nt_stem_has_seg),
        "split_agreement": {
            "n_pairs_checked": len(rows),
            "n_filename_split_mismatch": len(split_mm),
            "n_folder_split_mismatch": len(folder_split_mm),
            "mismatches": (split_mm + folder_split_mm)[:cap],
            "note": "cross-task split mismatch would be a leakage flag; expected 0",
        },
        "class_agreement": {"n_mismatch": len(class_mm), "mismatches": class_mm[:cap]},
        "plane_agreement": {"n_mismatch": len(plane_mm), "mismatches": plane_mm[:cap]},
        "list_cap": cap,
        "data_manifest_hash": manifest_hash(cfg),
    }
    out = repo_path(cfg["paths"]["metrics_dir"]) / "p1_cls_seg_mapping.json"
    write_metrics_json(
        out, run_id=RUN_ID, phase=1, task="AUD", cfg=cfg, metrics=metrics, artifacts=[cfg["paths"]["manifest_csv"]]
    )
    print("wrote", out)
    assert total_check == n_seg, "mapping categories do not add up to the segmentation image count"


if __name__ == "__main__":
    main()
