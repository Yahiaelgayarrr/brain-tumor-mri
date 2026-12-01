"""P1.4 step 3a-c: missing-value audit (rubric Step 3). ``python -m btmri.audit.missing``
-> reports/metrics/p1_missing_summary.json (run P1-AUD-011) and reports/figures/p1_missing_heatmap.png

Why: for images, "missing values" are metadata cells that are empty and image-level problems (unreadable files, masks that
are absent / empty / misaligned, labels that disagree). D-003 rule 1: never invent a problem, so every category is counted
even when it is 0, and structural NA (a cell that does not apply, e.g. chroma JPEG tables of a grayscale JPEG) is kept apart
from TRUE missing. Read-only: nothing is deleted or modified; every action is a RECOMMENDATION for P2.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P1-AUD-011"
SPLITS, CLASSES = ("train", "test"), ("gl", "me", "pi", "no")
RUBRIC_DELETE_PCT = 5.0  # rubric rule: delete the affected rows if the category is < 5% of the population
MASK_COLS = [
    "seg_image_rel_path",
    "mask_rel_path",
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
]


def structural_na_mask(meta: pd.DataFrame) -> pd.DataFrame:
    """Boolean frame (same shape as meta): True where an NA is STRUCTURAL (the cell does not apply to that row)."""
    s = pd.DataFrame(False, index=meta.index, columns=meta.columns)
    s["jpeg_qt_chroma_mean"] = meta["pil_mode"].eq("L")  # grayscale JPEG has no chroma tables
    for c in MASK_COLS:
        s[c] = meta["class_code"].eq("no")  # no-tumor images have no mask (D-013 generates empty ones later)
    s["test_has_train_match_t1"] = meta["split"].eq("train")  # the question only applies to test images
    return s


def column_missingness(meta: pd.DataFrame) -> list[dict]:
    """Per column: n NA, % NA, structural part, TRUE missing part (expected 0)."""
    struct = structural_na_mask(meta)
    rows = []
    for c in meta.columns:
        na = meta[c].isna()
        st = na & struct[c]
        rows.append(
            {
                "column": c,
                "n_na": int(na.sum()),
                "pct_na": 100 * na.mean(),
                "n_structural": int(st.sum()),
                "n_true_missing": int((na & ~struct[c]).sum()),
                "structural_reason": _reason(c),
            }
        )
    return rows


def _reason(c: str) -> str | None:
    if c == "jpeg_qt_chroma_mean":
        return "grayscale (mode L) JPEG has no chroma quantisation table"
    if c in MASK_COLS:
        return "no-tumor image: no mask exists (D-013 generates empty masks later)"
    if c == "test_has_train_match_t1":
        return "question applies to test images only (NA on train rows)"
    return None


def verify_files(meta: pd.DataFrame, raw_dir) -> dict[str, list[str]]:
    """Open every classification image and mask with PIL (verify + load). Returns basenames of unreadable ones."""
    bad_img, bad_mask = [], []
    for r in meta.itertuples():
        try:
            with Image.open(raw_dir / r.rel_path) as im:
                im.verify()
            with Image.open(raw_dir / r.rel_path) as im:
                im.load()
        except Exception:  # noqa: BLE001 - any failure to decode = unreadable
            bad_img.append(r.basename)
        if r.has_mask:
            try:
                with Image.open(raw_dir / r.mask_rel_path) as im:
                    im.load()
            except Exception:  # noqa: BLE001
                bad_mask.append(r.basename)
    return {"images": bad_img, "masks": bad_mask}


def orphan_masks(raw_dir) -> list[str]:
    """Masks in segmentation_task/*/masks whose image stem is absent from segmentation_task/*/images."""
    out = []
    for sp in SPLITS:
        base = raw_dir / "brisc2025" / "segmentation_task" / sp
        imgs = {p.stem for p in (base / "images").glob("*")}
        out += [p.name for p in (base / "masks").glob("*") if p.stem not in imgs]
    return sorted(out)


def category_table(
    meta: pd.DataFrame, bad: dict[str, list[str]], orphans: list[str], lc: pd.DataFrame, xplane: set[str]
) -> list[dict]:
    """One row per image-issue category: flag Series -> n, %, split x class counts, examples, rubric rule, P2 action."""
    tumor = meta["class_code"].ne("no")
    allm = pd.Series(True, index=meta.index)
    bn = meta["basename"]
    orphan_stems = {o.rsplit(".", 1)[0] for o in orphans}
    folder_code = meta["folder_label"].map({"glioma": "gl", "meningioma": "me", "pituitary": "pi", "no_tumor": "no"})
    cats = [
        (
            "unreadable_or_corrupt_image",
            bn.isin(bad["images"]) | bn.isin(bad["masks"]),
            allm,
            "none found; if any: exclude and list (D-003)",
        ),
        (
            "tumor_image_without_mask",
            tumor & ~meta["has_mask"],
            tumor,
            "none found; if any: exclude from segmentation only",
        ),
        ("mask_without_image", bn.str.rsplit(".", n=1).str[0].isin(orphan_stems), tumor, "none found"),
        (
            "empty_mask_on_tumor_image",
            meta["mask_empty"].astype(bool),
            tumor,
            "none found; D-013 generates empty masks for no-tumor images in data/processed/ only",
        ),
        (
            "raw_mask_non_binary_ringing",
            meta["mask_is_binary_raw"].eq(False),
            tumor,
            "resolved by binarizing at 127 (CLAUDE.md §5); 0 ambiguous pixels in the 32-223 band",
        ),
        ("mask_ambiguous_pixels", meta["mask_ambiguous_px"].fillna(0).gt(0), tumor, "none found"),
        ("mask_image_size_mismatch", meta["mask_size_matches_image"].eq(False), tumor, "none found"),
        (
            "folder_vs_filename_label_disagreement",
            folder_code.ne(meta["class_code"]),
            allm,
            "none found; if any: list, never silently fix (CLAUDE.md §5)",
        ),
        (
            "label_conflict_same_picture_two_labels",
            bn.isin(lc["basename"]),
            allm,
            "exclude from training, dev folds, internal-test and clean sets (D-018); stay in the official test row only",
        ),
        (
            "plane_label_inconsistency_cross_plane_pair_ge_0.98",
            bn.isin(xplane),
            allm,
            "none in P2 (no relabelling); flag for the D-014 plane evaluation",
        ),
        (
            "brain_frac_below_0.20",
            meta["brain_frac"].lt(0.20),
            allm,
            "D-004 crop-fallback candidates: check the fallback fires and the crop is sane in P2",
        ),
        (
            "mask_multi_component",
            meta["mask_n_components"].fillna(0).gt(1),
            tumor,
            "informational: relevant for the D-015 location description (largest component vs union)",
        ),
    ]
    out = []
    for name, flag, pop, action in cats:
        flag = flag.fillna(False).astype(bool)
        n, d = int(flag.sum()), int(pop.sum())
        sc = {
            sp: {c: int((flag & meta["split"].eq(sp) & meta["class_code"].eq(c)).sum()) for c in CLASSES}
            for sp in SPLITS
        }
        pct = 100 * n / d
        out.append(
            {
                "category": name,
                "n": n,
                "population": d,
                "pct_of_population": pct,
                "per_split_class": sc,
                "examples": bn[flag].head(10).tolist(),
                "rubric_delete_if_lt_5pct": {
                    "pct": pct,
                    "rule_would_allow_deletion": bool(0 < pct < RUBRIC_DELETE_PCT),
                    "note": "nothing to delete"
                    if n == 0
                    else "rule allows deletion"
                    if pct < RUBRIC_DELETE_PCT
                    else "rule does NOT allow deletion",
                },
                "recommended_p2_action": action,
            }
        )
    return out


def structural_rows(meta: pd.DataFrame) -> list[dict]:
    """Structural-NA counts per split x class for the three structural families (used by the heatmap)."""
    struct = structural_na_mask(meta)
    fam = {
        "jpeg_qt_chroma_mean (grayscale JPEG)": ["jpeg_qt_chroma_mean"],
        "mask_* columns (no-tumor image)": ["mask_area_px"],
        "test_has_train_match_t1 (train row)": ["test_has_train_match_t1"],
    }
    rows = []
    for name, cols in fam.items():
        c = cols[0]
        flag = meta[c].isna() & struct[c]
        rows.append(
            {
                "label": name,
                **{
                    f"{sp}/{cl}": int((flag & meta["split"].eq(sp) & meta["class_code"].eq(cl)).sum())
                    for sp in SPLITS
                    for cl in CLASSES
                },
            }
        )
    return rows


def heatmap(cats: list[dict], srows: list[dict], out) -> None:
    """Rows = categories, columns = split/class, every cell annotated. Structural NA rows use a separate (blue) colormap."""
    cols = [f"{sp}/{cl}" for sp in SPLITS for cl in CLASSES]
    labels = [s["label"] for s in srows] + [c["category"] for c in cats]
    mat = np.array(
        [[s[c] for c in cols] for s in srows]
        + [[c["per_split_class"][sp][cl] for sp in SPLITS for cl in CLASSES] for c in cats],
        float,
    )
    ns = len(srows)
    fig, ax = plt.subplots(figsize=(13, 8.5))
    issue, struct = (
        np.ma.masked_array(mat, mask=np.arange(len(mat))[:, None].repeat(len(cols), 1) < ns),
        np.ma.masked_array(mat, mask=np.arange(len(mat))[:, None].repeat(len(cols), 1) >= ns),
    )
    ax.imshow(np.log1p(issue), cmap="Oranges", vmin=0, vmax=np.log1p(max(mat[ns:].max(), 1)), aspect="auto")
    ax.imshow(np.log1p(struct), cmap="Blues", vmin=0, vmax=np.log1p(max(mat[:ns].max(), 1)), aspect="auto")
    for i in range(len(mat)):
        for j in range(len(cols)):
            ax.text(j, i, f"{int(mat[i, j]):,}", ha="center", va="center", fontsize=9, color="black")
    ax.axhline(ns - 0.5, color="black", lw=1.5)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels, fontsize=8.5)
    ax.set_xlabel("split / class (counts of images)")
    ax.set_ylabel("category")
    ax.set_title(
        "Missing / image-issue categories: 0 = checked and clean\n"
        "blue rows (top) = STRUCTURAL NA (cell does not apply, not a defect); orange rows = image issues (colour = log count)",
        fontsize=11,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    meta = pd.read_parquet(repo_path(cfg["metadata"]["parquet"]))
    raw = repo_path(cfg["paths"]["raw_dir"])
    pdir = repo_path(cfg["paths"]["processed_dir"])
    lc = pd.read_csv(pdir / "label_conflicts.csv")
    pairs = pd.read_parquet(pdir / "dup_pairs_t1.parquet")
    hi = pairs[(pairs["ncc"] >= cfg["duplicates"]["locked_threshold"]) & pairs["cross_plane"]]
    xplane = set(hi["basename_a"]) | set(hi["basename_b"])

    cols = column_missingness(meta)
    bad = verify_files(meta, raw)
    orphans = orphan_masks(raw)
    cats = category_table(meta, bad, orphans, lc, xplane)
    by = {c["category"]: c for c in cats}
    # reconciliation with earlier JSONs (self-check in the task)
    assert by["unreadable_or_corrupt_image"]["n"] == 0 and by["empty_mask_on_tumor_image"]["n"] == 0
    assert by["label_conflict_same_picture_two_labels"]["n"] == 6 and by["brain_frac_below_0.20"]["n"] == 24
    assert by["mask_multi_component"]["n"] == 238 and by["raw_mask_non_binary_ringing"]["n"] == 4793
    srows = structural_rows(meta)
    fig = repo_path("reports/figures/p1_missing_heatmap.png")
    heatmap(cats, srows, fig)

    actions = {
        "label_conflict_same_picture_two_labels": "exclude per D-018 (6 images; official-test row only)",
        "unreadable_or_corrupt_image": "none found",
        "raw_mask_non_binary_ringing": "binarize at 127 in the P2 loader (already the rule); no file change",
        "brain_frac_below_0.20": "D-004 crop fallback check on the 24 images (P2 preprocessing sanity figure)",
        "plane_label_inconsistency_cross_plane_pair_ge_0.98": "no relabelling in P2; flag for D-014 plane evaluation",
        "mask_multi_component": "informational for D-015",
        "delete_if_lt_5pct": "no category needs deletion in P1; the only deletion P2 will do is the D-018 label-conflict exclusion",
    }
    n_true = sum(c["n_true_missing"] for c in cols)
    metrics = {
        "note": "Structural NA is not missing data; TRUE missing = NA that is not structural. 0 = checked and clean.",
        "n_rows": len(meta),
        "n_columns": meta.shape[1],
        "metadata_columns": cols,
        "total_true_missing_cells": n_true,
        "total_structural_na_cells": sum(c["n_structural"] for c in cols),
        "image_issue_categories": cats,
        "file_verification": {
            "images_checked": len(meta),
            "masks_checked": int(meta["has_mask"].sum()),
            "unreadable_images": bad["images"],
            "unreadable_masks": bad["masks"],
            "orphan_masks": orphans,
        },
        "structural_na_by_split_class": srows,
        "rubric_delete_rule": f"delete affected rows if category < {RUBRIC_DELETE_PCT}% of its population; recommended action follows our decisions instead; nothing deleted in P1",
        "recommended_p2_actions": actions,
    }
    out = repo_path(cfg["paths"]["metrics_dir"]) / "p1_missing_summary.json"
    write_metrics_json(
        out,
        run_id=RUN_ID,
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        artifacts=[
            cfg["metadata"]["parquet"],
            "data/processed/label_conflicts.csv",
            "reports/figures/p1_missing_heatmap.png",
        ],
    )
    print(f"wrote {out}; true missing cells = {n_true}")
    for c in cats:
        print(f"  {c['category']:55s} n={c['n']:5d} ({c['pct_of_population']:.2f}% of {c['population']})")


if __name__ == "__main__":
    main()
