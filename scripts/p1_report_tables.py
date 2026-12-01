"""Generate the Results table of docs/phases/PHASE_1_REPORT.md from the P1 JSON files (no hand-typed numbers).

Usage: .venv/bin/python scripts/p1_report_tables.py > $TMP/p1_results_table.md
Each row = quantity, value read from the JSON, JSON path. A missing path raises, so a stale table cannot be produced silently.
"""

from __future__ import annotations

import json
from pathlib import Path

M = Path(__file__).resolve().parents[1] / "reports" / "metrics"
_cache: dict[str, dict] = {}


def get(f: str, *keys):
    """Value at ``metrics`` -> keys (ints index lists; a (key, value) tuple selects the list element whose key == value)."""
    d = _cache.setdefault(f, json.loads((M / f"{f}.json").read_text()))["metrics"]
    for k in keys:
        d = next(x for x in d if x[k[0]] == k[1]) if isinstance(k, tuple) else d[k]
    return d


def pct(x, nd=1):
    return f"{x:.{nd}f}%"


def sweep(thr):
    return ("threshold", thr)


ROWS = []  # (label, value, file, path-string)


def add(label, f, *keys, fmt=str):
    v = get(f, *keys)
    ROWS.append(
        (
            label,
            fmt(v),
            f"reports/metrics/{f}.json",
            "metrics." + ".".join(f"[{k[0]}={k[1]}]" if isinstance(k, tuple) else str(k) for k in keys),
        )
    )


# --- P1.1 download / mapping
add("Classification images (train 5,000 + test 1,000)", "p1_cls_seg_mapping", "n_cls_images")
add("Segmentation images = masks", "p1_cls_seg_mapping", "n_seg_images")
add(
    "Release-manifest files verified (sha256 / size / dimensions)",
    "p1_dataset_summary",
    "release_manifest",
    "n_verified_pairs",
)
add("  … sha256 mismatches", "p1_dataset_summary", "release_manifest", "n_sha256_mismatch")
add("Seg images byte-identical to their classification copy", "p1_cls_seg_mapping", "n_byte_identical")
add("Tumor classification images without a seg image", "p1_cls_seg_mapping", "n_tumor_cls_without_seg")
add(
    "Plane-total cells (train/test × ax/co/sa) that differ from the paper (E-1)",
    "p1_dataset_summary",
    "counts_vs_paper",
    "n_cells_differing",
)
add(
    "  … largest |difference| (%)",
    "p1_dataset_summary",
    "counts_vs_paper",
    "max_abs_pct_diff",
    fmt=lambda x: f"{x:.2f}",
)
# --- P1.2 / P1.4 integrity
add("Unreadable files", "p1_dataset_summary", "unreadable_files", "n")
add("Non-identical RGB channels", "p1_type_checks", "rgb_non_identical", "n")
add("Masks with size mismatch", "p1_type_checks", "mask_size_mismatch", "n")
add("Empty masks", "p1_type_checks", "mask_empty", "n")
add("Folder-vs-filename class mismatches", "p1_type_checks", "folder_vs_filename_class_mismatch", "n")
add("Metadata cells truly missing", "p1_missing_summary", "total_true_missing_cells")
add("Images with brain_frac < 0.20 (D-004 fallback candidates)", "p1_metadata_describe", "brain_frac_below_0.20")
# --- P1.3 duplicates
add("Exact duplicate groups (file sha256)", "p1_duplicates_exact", "sha256_file", "n_groups")
add("Exact duplicate groups (decoded pixels)", "p1_duplicates_exact", "pixel_hash", "n_groups")
add("NCC threshold (locked)", "p1_dup_threshold_decision", "threshold")
add("Near-duplicate pairs at 0.98, train-train", "p1_duplicates_near", "sweep", sweep(0.98), "pairs", "train-train")
add("  … test-test", "p1_duplicates_near", "sweep", sweep(0.98), "pairs", "test-test")
add("  … train↔test", "p1_duplicates_near", "sweep", sweep(0.98), "pairs", "train-test")
add(
    "Official-test images with a train near-duplicate (n)",
    "p1_dup_threshold_decision",
    "leakage_at_0.98",
    "overall",
    "nn_rule_train_match",
    "n",
)
add(
    "  … share of official test (%)",
    "p1_dup_threshold_decision",
    "leakage_at_0.98",
    "overall",
    "nn_rule_train_match",
    "pct",
    fmt=pct,
)
for c, name in (("gl", "glioma"), ("me", "meningioma"), ("pi", "pituitary"), ("no", "no tumor")):
    add(
        f"  … {name} (%)",
        "p1_dup_threshold_decision",
        "leakage_at_0.98",
        "per_class",
        c,
        "nn_rule_train_match",
        "pct",
        fmt=pct,
    )
add(
    "Train images in a non-singleton cluster (%)",
    "p1_duplicates_near",
    "sweep",
    sweep(0.98),
    "clusters",
    "train_images_in_non_singleton",
    "pct",
    fmt=pct,
)
add("Largest cluster (images)", "p1_duplicates_near", "sweep", sweep(0.98), "clusters", "largest_cluster_size")
add("Cross-class pairs (label conflicts)", "p1_duplicates_near", "sweep", sweep(0.98), "cross_class_pairs", "total")
add("Cross-plane pairs", "p1_duplicates_near", "sweep", sweep(0.98), "cross_plane_pairs", "total")
add(
    "Clean-t1 preview kept (n of 1,000)",
    "p1_dup_threshold_decision",
    "leakage_at_0.98",
    "overall",
    "clean_t1_preview_kept",
    "n",
)
# --- P1.4 outliers
add("IsolationForest flagged, train (%)", "p1_outliers", "isolation_forest", "train", "pct", fmt=pct)
add("IsolationForest flagged, test (%)", "p1_outliers", "isolation_forest", "test", "pct", fmt=pct)
# --- P1.5 balance
add(
    "Binary tumor share, train (%)",
    "p1_class_balance",
    "binary_tumor_vs_no_tumor",
    "train",
    "share_pct",
    "tumor",
    fmt=lambda x: pct(x),
)
add(
    "Binary tumor share, test (%)",
    "p1_class_balance",
    "binary_tumor_vs_no_tumor",
    "test",
    "share_pct",
    "tumor",
    fmt=lambda x: pct(x),
)
add("4-class verdict (train)", "p1_class_balance", "four_class", "train", "verdict")
add(
    "Background : foreground pixels (train tumor images)",
    "p1_pixel_balance",
    "pooled_pixel_shares",
    "train",
    "tumor_images_only",
    "background_to_foreground",
    fmt=lambda x: f"{x:.1f} : 1",
)
# --- P1.6 probes
for key, name in (
    ("a-binary-lr", "(a) binary LR"),
    ("a-binary-hgb", "(a) binary HGB"),
    ("b-4class-hgb", "(b) 4-class HGB"),
    ("c-binary-hgb", "(c) binary HGB"),
    ("c-4class-hgb", "(c) 4-class HGB"),
):
    add(
        f"Probe {name}: CV balanced accuracy",
        "p1_probe_cv",
        "configs",
        key,
        "mean",
        "balanced_accuracy",
        fmt=lambda x: f"{x:.3f}",
    )
    run = next(r for r in get("p1_probe_test_audit", "runs") if r["config"] == key)
    ROWS.append(
        (
            f"Probe {name}: official-test balanced accuracy",
            f"{run['metrics']['balanced_accuracy']:.3f}",
            "reports/metrics/p1_probe_test_audit.json",
            f"metrics.runs[config={key}].metrics.balanced_accuracy",
        )
    )
add(
    "Label-shuffle sanity (binary (a) LR)",
    "p1_probe_cv",
    "label_shuffle",
    "mean",
    "balanced_accuracy",
    fmt=lambda x: f"{x:.3f}",
)
# --- P1.7
add("Test meningioma with JPEG 4:4:4", "p1_probe_error_analysis", "test_meningioma", "with_444")
add(
    "Binary header-probe errors (tumor called no-tumor)",
    "p1_probe_error_analysis",
    "tumor_called_no_tumor_counts_distinct",
    0,
)
add(
    "Train images with 4:4:4 — classes",
    "p1_probe_error_analysis",
    "train_images_with_444",
    "classes",
    fmt=lambda x: json.dumps(x),
)
add(
    "Reproducibility: files identical / compared",
    "p1_reproducibility_check",
    "n_identical",
    fmt=lambda x: f"{x} / {get('p1_reproducibility_check', 'n_compared')}",
)

if __name__ == "__main__":
    print("| Quantity | Value | JSON path |\n|---|---|---|")
    for lab, val, f, p in ROWS:
        print(f"| {lab} | {val} | `{f}` `{p}` |")
