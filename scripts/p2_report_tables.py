"""Generate the Results table of docs/phases/PHASE_2_REPORT.md from the P2 JSON files (no hand-typed numbers).

Usage: .venv/bin/python scripts/p2_report_tables.py > $TMP/p2_results_table.md
Each row = quantity, value read from the JSON, JSON path. A missing path raises (KeyError / StopIteration), so a stale table
cannot be produced silently. Outside ``src/`` on purpose (like scripts/p1_report_tables.py): it only formats JSON for docs.
"""

from __future__ import annotations

import json
from pathlib import Path

M = Path(__file__).resolve().parents[1] / "reports" / "metrics"
_cache: dict[str, dict] = {}
ROWS: list[tuple[str, str, str, str]] = []  # (label, value, file, path)


def get(f: str, *keys):
    """Value at ``metrics`` -> keys (ints index lists; a (key, value) tuple selects the list element whose key == value)."""
    d = _cache.setdefault(f, json.loads((M / f"{f}.json").read_text()))["metrics"]
    for k in keys:
        d = next(x for x in d if x[k[0]] == k[1]) if isinstance(k, tuple) else d[k]
    return d


def add(label: str, f: str, *keys, fmt=str) -> None:
    v = get(f, *keys)
    path = "metrics." + ".".join(f"[{k[0]}={k[1]}]" if isinstance(k, tuple) else str(k) for k in keys)
    ROWS.append((label, fmt(v), f"reports/metrics/{f}.json", path))


def f3(x) -> str:
    return f"{x:.3f}"


def pct(x, nd=2) -> str:
    return f"{x:.{nd}f}%"


def sh(x) -> str:
    return f"{100 * x:.1f}%"


# --- P2.1 exclusions, flags, exact duplicates
add(
    "Excluded images (6 label conflicts + 4 c00260 + 63 confirmed CT = 73; A10/A11)",
    "p2_dedup_actions",
    "exclusions",
    "n",
)
add("  … train / non-MRI CT", "p2_dedup_actions", "exclusions", "per_split_reason", "train/non_mri_ct")
add("  … train / label conflict", "p2_dedup_actions", "exclusions", "per_split_reason", "train/label_conflict")
add("  … test / non-MRI CT", "p2_dedup_actions", "exclusions", "per_split_reason", "test/non_mri_ct")
add("  … test / label conflict", "p2_dedup_actions", "exclusions", "per_split_reason", "test/label_conflict")
add("Confirmed CT incl. c00260 (A10/A11)", "p2_ct_candidates", "closure", "n_confirmed_total")
add("  … train no-tumor CT", "p2_ct_candidates", "closure", "final_counts_by_split_class_incl_c00260", "train/no")
add(
    "Unreviewed round-3 CT-screen candidates (cosine < 0.54, screen closed by A11)",
    "p2_ct_candidates",
    "closure",
    "unreviewed_round3_candidates",
)
add("plane_label_noisy images (cross-plane duplicate pairs)", "p2_dedup_actions", "plane_label_noisy", "n_images")
add("Exact-duplicate groups in the pool (sha256 ∪ pixel)", "p2_dedup_actions", "n_groups_union")
add("Exact duplicates dropped (keep first by index)", "p2_dedup_actions", "n_dropped")
add("Train arithmetic: remaining pool", "p2_dedup_actions", "arithmetic", "remaining")
add(
    "No-tumor train share before → pool (pp change)",
    "p2_exclusion_effect",
    "delta_pct_points_no_tumor_binary",
    fmt=lambda x: f"{x:+.2f} pp",
)
add(
    "Annotation agreement on identical images: Dice mean (29 pairs)",
    "p2_preprocess",
    "annotation_agreement",
    "all_pairs",
    "mean",
    fmt=f3,
)
add("  … Dice min", "p2_preprocess", "annotation_agreement", "all_pairs", "min", fmt=f3)
# --- P2.2 standardization
add("Images standardized", "p2_preprocess", "n_images_processed")
add("Masks standardized", "p2_preprocess", "n_masks_processed")
add("Fallbacks to the full image", "p2_preprocess", "fallback", "n")
add("Mask pixels lost to cropping", "p2_preprocess", "mask_pixels_lost_total")
add("Masks emptied by the resize", "p2_preprocess", "masks_emptied_after_resize")
add("Area ratio (processed / raw·scale²): min", "p2_preprocess", "area_ratio", "min", fmt=f3)
add("Images whose crop is a near no-op (box > 95%)", "p2_preprocess", "crop_is_noop_total")
add("Images with brain_frac < 0.20 reviewed", "p2_preprocess", "low_brain_frac_images", "n")
# --- P2.3 split groups
add("Split-grouping NCC threshold", "p2_split_groups", "final_choice", "split_ncc_threshold")
add("Tier-2 centered cosine threshold", "p2_split_groups", "final_choice", "tier2_cosine")
add("Split-group pool (official train − excluded − dropped)", "p2_split_groups", "pool", "n")
add("Largest group limit (2% of pool)", "p2_split_groups", "pool", "limit_2pct")
add("Largest split group (pool images; NCC 0.93 alone: 19)", "p2_split_groups", "largest_group", "pool_images")
add("Largest group without tier-2", "p2_split_groups", "final_choice", "largest_group_ncc_only_pool_images")
add(
    "Split groups (official-train graph)",
    "p2_split_groups",
    "final_group_stats",
    "split_group_official_train",
    "n_groups",
)
add(
    "Pool images in non-singleton groups (%)",
    "p2_split_groups",
    "final_group_stats",
    "split_group_official_train",
    "pool_pct_in_non_singleton_groups",
    fmt=pct,
)
add(
    "Tier-2 pairs added beyond NCC 0.93, cross-class share",
    "p2_split_groups",
    "final_choice",
    "added_cross_class_share",
)
add(
    "Groups that mix tumor classes (e.g. g00029)",
    "p2_split_groups",
    "mixed_class_groups",
    "n_groups_with_more_than_one_class",
)
# --- P2.4 splits
add("Dev images (5 folds)", "p2_splits", "arithmetic", "dev")
add("Internal-test images", "p2_splits", "arithmetic", "internal_test")
add("Internal-test candidate fold chosen", "p2_splits", "internal_test_choice", "chosen_candidate_fold")
add("Smallest class n in the internal-test (≥ 150)", "p2_splits", "balance", "min_class_n_internal_test")
add(
    "Max |Δ class share| internal-test vs dev (pp; ≤ 2)",
    "p2_splits",
    "balance",
    "internal_test_vs_dev_max_abs_class_delta_pp",
    fmt=lambda x: f"{x:.2f}",
)
add("Clean-t1 images (of 990 non-excluded official test)", "p2_splits", "clean", "tables", "clean_t1", "n")
add("Clean-t2 images", "p2_splits", "clean", "tables", "clean_t2", "n")
add("  … clean-t1 meningioma", "p2_splits", "clean", "tables", "clean_t1", "class", "me", "n")
add("  … clean-t2 meningioma", "p2_splits", "clean", "tables", "clean_t2", "class", "me", "n")
add("  … clean-t1 pituitary", "p2_splits", "clean", "tables", "clean_t1", "class", "pi", "n")
add("  … clean-t2 pituitary", "p2_splits", "clean", "tables", "clean_t2", "class", "pi", "n")
add(
    "Grouping edges crossing dev ↔ internal-test or two dev folds",
    "p2_splits",
    "edge_level_audit",
    "modelling_set",
    "total_violations",
)
add(
    "Edges from clean-t1 / clean-t2 to official train",
    "p2_splits",
    "edge_level_audit",
    "clean_lists",
    "clean_t2_edges_total",
)
# --- P2.5 probes (dev grouped CV unless stated)
add("Source-trace probe (ii*, A12 criterion) binary: LR", "p2_probe_cv", "criterion_a12", "binary", "lr", fmt=f3)
add("  … binary HGB (limit 0.65)", "p2_probe_cv", "criterion_a12", "binary", "hgb", fmt=f3)
add("  … 4-class LR", "p2_probe_cv", "criterion_a12", "four_class", "lr", fmt=f3)
add("  … 4-class HGB (limit 0.40)", "p2_probe_cv", "criterion_a12", "four_class", "hgb", fmt=f3)
add("  … criterion (ii*) passes", "p2_probe_cv", "criterion_a12", "pass")
add("History: A9 criterion (ii), unzeroed, binary max", "p2_probe_cv", "criterion", "binary", "max", fmt=f3)
add(
    "History: A9 criterion (ii), zeroed, binary max (fails 0.65)",
    "p2_probe_cv",
    "criterion_zeroed",
    "binary",
    "max",
    fmt=f3,
)
add("History: A9 criterion (ii), zeroed, 4-class max", "p2_probe_cv", "criterion_zeroed", "four_class", "max", fmt=f3)
add(
    "Residual shortcut: scale-only probe, binary HGB",
    "p2_probe_cv",
    "residual_shortcut",
    "probes",
    "scale_only",
    "balanced_accuracy",
    "binary-hgb",
    fmt=f3,
)
add(
    "  … scale-only 4-class HGB",
    "p2_probe_cv",
    "residual_shortcut",
    "probes",
    "scale_only",
    "balanced_accuracy",
    "4class-hgb",
    fmt=f3,
)
add("JPEG traces survive PNG conversion?", "p2_jpeg_traces", "traces_survive")
add(
    "  … share of the raw blockiness gain retained after processing",
    "p2_jpeg_traces",
    "retained_share_of_raw_gain",
    fmt=f3,
)
add("Zeroing d (px, fixed by A12)", "p2_zeroing", "safety_after_fixing", "fixed_dilation_px")
add("Tumor pixels zeroed at d = 10 (all roles)", "p2_zeroing", "safety_after_fixing", "total_tumor_px_zeroed")
# --- official-test audit (one scoring per configuration; paper-comparable, leakage-affected)
for cfg, lab in (("ii_a12-binary-hgb", "binary HGB"), ("ii_a12-4class-hgb", "4-class HGB")):
    v = next(r for r in get("p2_probe_test_audit", "runs") if r["config"] == cfg)["metrics"]["all_1000"][
        "balanced_accuracy"
    ]
    ROWS.append(
        (
            f"Official-test audit (ii*) {lab}: balanced accuracy",
            f3(v),
            "reports/metrics/p2_probe_test_audit.json",
            f"metrics.runs[config={cfg}].metrics.all_1000.balanced_accuracy",
        )
    )
# --- P2.6 outliers, loaders
add(
    "Outliers after preprocessing: flagged by ≥ 2 methods (%)",
    "p2_outliers_after",
    "overall",
    "flagged_by_ge2_methods",
    "pct",
    fmt=pct,
)
add("  … Isolation Forest alone (%)", "p2_outliers_after", "overall", "isolation_forest", "pct", fmt=pct)
add("  … verdict", "p2_outliers_after", "verdict", "verdict")
add("Loader smoke tests passed (classification, segmentation, plane)", "p2_loader_smoke", "all_passed")
add("  … peak VRAM (GB; budget 8)", "p2_loader_smoke", "peak_vram_gb_max", fmt=lambda x: f"{x:.2f}")
# --- P2.6b resolution reference + counterfactual
add(
    "Resolution reference: no-tumor dev median original crop side (px)",
    "p2_resolution_reference",
    "counterfactual_target_side_px",
)
add(
    "  … share of dev tumor images with side ≤ target (identity)",
    "p2_resolution_reference",
    "share_dev_tumor_side_le_target",
    fmt=f3,
)
add("Counterfactual validity (probe level, dev): verdict", "p2_counterfactual_validity", "verdict")
add(
    "  … mean P(no tumor) shift A1, HGB",
    "p2_counterfactual_validity",
    "results",
    "hgb",
    "A1",
    "all",
    "overall",
    "delta_mean_p_no",
    fmt=f3,
)
add(
    "  … flip rate A1, HGB", "p2_counterfactual_validity", "results", "hgb", "A1", "all", "overall", "flip_rate", fmt=f3
)
# --- P2.7 reproducibility (present after `make p2-reproduce`)
add(
    "Reproducibility: split / exclusion files and group hashes identical",
    "p2_reproducibility_check",
    "all_split_and_exclusion_files_identical",
)
add("Reproducibility: JSON files compared", "p2_reproducibility_check", "n_compared")
add("Reproducibility: JSON files identical", "p2_reproducibility_check", "n_identical")


def probe_table() -> list[str]:
    """P1 -> P2 shortcut-probe table (balanced accuracy; dev grouped CV, official test only where stated), from p2_probe_comparison.json."""
    rows = get("p2_probe_comparison", "rows")
    out = [
        "| Probe | Task / model | P1 CV | P1 official | P2 CV (unzeroed) | P2 CV (zeroed) | P2 official (zeroed, audit) |",
        "|---|---|---|---|---|---|---|",
    ]

    def cv(x):
        return "–" if x is None else f"{x['mean']:.3f}"

    def num(x):
        return "–" if x is None else f"{x:.3f}"

    for r in rows:
        off = r["p2_zeroed_official"]
        out.append(
            f"| {r['probe']} | {r['task']} {r['model']} | {cv(r['p1_cv'])} | {num(r['p1_official'])} | {cv(r['p2_cv'])} | "
            f"{cv(r['p2_zeroed_cv'])} | {num(None if off is None else off['all_1000'])} |"
        )
    out.append("")
    out.append(
        "Source: `reports/metrics/p2_probe_comparison.json` `metrics.rows[*]` (`p1_cv.mean`, `p1_official`, `p2_cv.mean`, `p2_zeroed_cv.mean`, `p2_zeroed_official.all_1000`)."
    )
    return out


def main() -> None:
    print("| Quantity | Value | JSON path |\n|---|---|---|")
    for label, v, f, p in ROWS:
        print(f"| {label} | {v} | `{f}` `{p}` |")
    print("\n" + "\n".join(probe_table()))


if __name__ == "__main__":
    main()
