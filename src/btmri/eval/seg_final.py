"""P4.4: summaries of the four ``--final`` segmentation runs (D-012, D-013, D-018; CLAUDE.md L1, L5, L8).

``python -m btmri.eval.seg_final``

Post-processing only: no model is loaded and nothing is chosen. Everything is read from what the single ``--final`` pass per set
saved (run JSON, per-image parquet) and from metadata. Every aggregate recomputed here must equal the run JSON, otherwise it stops.

Two rows are always reported side by side:

* ``primary``: components smaller than the pre-registered min_area (chosen on fold-0 val, P4.3) are removed;
* ``min_area_0``: the raw masks of the same pass, shown for transparency; it is not a second candidate.

Writes ``p4_seg_eval_<set>.json`` (x4), ``p4_brisc_comparison.json``, ``p4_seg_metrics.json`` and ``p4_seg_headline_table.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from btmri.eval import final_report as p3
from btmri.eval import gate, seg_metrics
from btmri.eval.bootstrap import cluster_bootstrap, cluster_bootstrap_difference
from btmri.eval.seg_runner import PP, confidence_intervals
from btmri.utils.metrics_io import json_safe, repo_path, write_metrics_json
from btmri.utils.paths import METRICS, MODELS, REPORTS

RUN = "P4-SEG-005"
SETS = ("internal_test", "official", "clean_t1", "clean_t2")
ROWS = {"primary": PP, "min_area_0": ""}  # row name -> column prefix in the prediction table
ROW_KEYS = {"primary": ("post_processed", "ci95_post_processed"), "min_area_0": ("raw", "ci95_raw")}
REP_IDS = {"internal_test": "P4-REP-009", "official": "P4-REP-010", "clean_t1": "P4-REP-011", "clean_t2": "P4-REP-012"}
BRISC_REP_ID, SUMMARY_REP_ID = "P4-REP-013", "P4-REP-014"
BRISC_UNET = 75.7  # literature value, not computed here (docs/05_LITERATURE.md)
BRISC_SOURCE = "Fateh et al., BRISC, arXiv 2506.14318 (preprint), as recorded in docs/05_LITERATURE.md"
GAP_TRIGGER = 0.03  # official - internal mean Dice (Phase 4 brief)
RED_DICE, RED_ACCURACY = 0.95, 0.99  # CLAUDE.md L8 (A16)
N_BOOT, SEED = 1000, 42
TABLE_NAME = "p4_seg_headline_table.md"
PREFLIGHT = "p4_preflight.json"


@dataclass(frozen=True)
class Paths:
    """Where the run outputs are read and the summaries written (the pre-flight rehearsal redirects all of them)."""

    metrics: Path = METRICS
    predictions: Path = REPORTS / "predictions"
    models: Path = MODELS
    figures: Path = REPORTS / "figures"


def rel(path: Path) -> str:
    return p3.rel(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_hashes(models: Path = MODELS) -> dict:
    """The frozen model: weights and the post-processing choice."""
    return {
        "best_pt_sha256": sha256(models / RUN / "best.pt"),
        "postprocess_json_sha256": sha256(models / RUN / "postprocess.json"),
    }


def run_json(paths: Paths, split: str) -> dict:
    return json.loads((paths.metrics / f"{RUN}_{split}_seg.json").read_text())


def predictions(paths: Paths, split: str) -> pd.DataFrame:
    return pd.read_parquet(paths.predictions / f"{RUN}_{split}_seg.parquet")


def masks_path(paths: Paths, split: str) -> Path:
    """The committed location, or models/<run>/preds/ when the file was over the git size limit."""
    p = paths.predictions / f"{RUN}_{split}_seg_masks.npz"
    return p if p.is_file() else paths.models / RUN / "preds" / p.name


def row_label(row: str, min_area: int) -> str:
    if row == "primary":
        return f"primary: min_area {min_area} px (pre-registered rule, fold-0 val)"
    return "secondary: min_area 0 (raw masks of the same pass; transparency, not a re-selection)"


# ------------------------------------------------------------------ checks on the saved files
def check_against_run(rec: dict, df: pd.DataFrame, ci: dict[str, dict]) -> None:
    """The table, the run's aggregates and its intervals must describe the same numbers."""
    m = rec["metrics"]
    cut = m["size_tertiles"]["size_tertile_cutpoints_px"]
    for row, prefix in ROWS.items():
        agg_key, ci_key = ROW_KEYS[row]
        for name, new, old in (
            (agg_key, seg_metrics.aggregate(df, cut, prefix), m[agg_key]),
            (ci_key, ci[row], m[ci_key]),
        ):
            if json.loads(json.dumps(json_safe(new), sort_keys=True)) != json.loads(json.dumps(old, sort_keys=True)):
                raise RuntimeError(f"{m['split']}: {name} recomputed from the predictions differs from the run JSON")
        missed = df[df["is_tumor"] & (df[f"{prefix}pred_area"] == 0) & (df["gt_area"] > 0)]
        if len(missed) and not (missed[f"{prefix}dice"] == 0).all():
            raise RuntimeError("an empty prediction on a tumor image must score Dice 0 (D-012)")


# ------------------------------------------------------------------ per-set blocks
def derived_binary(df: pd.DataFrame, prefix: str) -> dict:
    """Image-level "tumor if the mask is not empty": only used for the L8 red-flag check, it is not the classifier."""
    pred, truth = (df[f"{prefix}pred_area"] > 0).to_numpy(), df["is_tumor"].to_numpy(bool)
    tp, tn = int((pred & truth).sum()), int((~pred & ~truth).sum())
    n_t, n_h = int(truth.sum()), int((~truth).sum())
    return {
        "definition": "predicted tumor = non-empty mask",
        "n": int(len(df)),
        "tp": tp,
        "fn": n_t - tp,
        "tn": tn,
        "fp": n_h - tn,
        "accuracy": (tp + tn) / len(df) if len(df) else float("nan"),
        "sensitivity": tp / n_t if n_t else float("nan"),
        "specificity": tn / n_h if n_h else float("nan"),
    }


def excluded_block(df: pd.DataFrame, reasons: dict[str, str]) -> dict:
    """The official images listed in exclusions.csv, which stay inside the as-released row."""
    x = df[df["is_excluded"].astype(bool)]
    why = x["image_id"].map(lambda n: reasons.get(n, "not listed"))

    def block(sub: pd.DataFrame) -> dict:
        t, h = sub[sub["is_tumor"]], sub[~sub["is_tumor"]]
        return {
            "n": int(len(sub)),
            "n_tumor": int(len(t)),
            "n_no_tumor": int(len(h)),
            **{
                row: {
                    "mean_dice_tumor": float(t[f"{p}dice"].mean()) if len(t) else float("nan"),
                    "n_fp_no_tumor": int(h[f"{p}is_fp"].sum()),
                }
                for row, p in ROWS.items()
            },
        }

    return {
        "note": "listed in data/processed/exclusions.csv (CT, label conflicts); included in the as-released official row",
        **block(x),
        "by_reason": {str(r): block(x[why == r]) for r in sorted(why.unique())},
    }


def _cf_stats(orig: str, cf: str) -> Callable[[pd.DataFrame], dict[str, float]]:
    def fn(d: pd.DataFrame) -> dict[str, float]:
        a, b = d[f"{orig}pred_area"].to_numpy(float), d[f"{cf}pred_area"].to_numpy(float)
        d0, d1 = d[f"{orig}dice"].to_numpy(float), d[f"{cf}dice"].to_numpy(float)
        has = a > 0
        return {
            "share_became_empty": float(((a > 0) & (b == 0)).mean()),
            "share_empty_original": float((a == 0).mean()),
            "share_empty_counterfactual": float((b == 0).mean()),
            "mean_area_original_px": float(a.mean()),
            "mean_area_counterfactual_px": float(b.mean()),
            "mean_area_change_px": float((b - a).mean()),
            "mean_area_change_pct": float(100.0 * (b.sum() - a.sum()) / a.sum()) if a.sum() else float("nan"),
            "median_area_change_pct_per_image": float(np.median(100.0 * (b[has] - a[has]) / a[has]))
            if has.any()
            else float("nan"),
            "mean_dice_original": float(d0.mean()),
            "mean_dice_counterfactual": float(d1.mean()),
            "delta_mean_dice": float((d1 - d0).mean()),
        }

    return fn


def counterfactual_block(df: pd.DataFrame, cluster_col: str, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """G6: what happens to the mask when a tumor image is degraded to the no-tumor source's resolution (A1, non-identity images)."""
    tumor = df[df["is_tumor"]]
    if tumor["cf_identity"].isna().any():
        raise ValueError("tumor images without a counterfactual flag")
    sub = tumor[tumor["cf_identity"] == 0.0]

    def block(d: pd.DataFrame, orig: str, cf: str) -> dict:
        if not len(d):
            return {"n": 0}
        return {
            "n": int(len(d)),
            "n_clusters": int(d[cluster_col].nunique()),
            "n_became_empty": int(((d[f"{orig}pred_area"] > 0) & (d[f"{cf}pred_area"] == 0)).sum()),
            **cluster_bootstrap(_cf_stats(orig, cf), d, cluster_col, n_boot, seed),
        }

    out = {
        "variant": "A1 (downscale to 344 px, back to 256)",
        "images": "internal-test tumor images that the downscale changes",
        "n_tumor": int(len(tumor)),
        "n_identity": int(len(tumor) - len(sub)),
        "n_non_identity": int(len(sub)),
        "definitions": {
            "share_became_empty": "non-empty on the original and empty on the counterfactual, over non-identity images",
            "mean_area_change_pct": "100 x (sum of counterfactual areas - sum of original areas) / sum of original areas",
            "delta_mean_dice": "mean per-image Dice(counterfactual) - Dice(original)",
        },
        "cluster_col": cluster_col,
        "bootstrap": {"n_resamples": n_boot, "seed": seed, "level": 0.95},
    }
    for row, orig in ROWS.items():
        cf = "cf_" + orig
        out[row] = {
            "overall": block(sub, orig, cf),
            "per_class": {str(c): block(s, orig, cf) for c, s in sub.groupby("class_code")},
        }
    return out


def overlap_check(df: pd.DataFrame) -> dict:
    """LEAKAGE CHECK facts: how much of this set touches the model's own training images (dev folds != 0). Metadata only."""
    meta = pd.read_parquet(
        repo_path("data/processed/metadata.parquet"),
        columns=["basename", "role", "fold", "sha256", "split_group", "split_group_all"],
    ).set_index("basename")
    train = meta[(meta["role"] == "dev") & (meta["fold"] != 0).fillna(False)]
    here = meta.loc[df["image_id"]]
    pairs = pd.read_parquet(
        repo_path("data/processed/dup_pairs_t1.parquet"), columns=["basename_a", "basename_b", "ncc"]
    )
    pairs = pairs[pairs["ncc"] >= 0.98]
    names, trained = set(here.index), set(train.index)
    a_here = pairs["basename_a"].isin(names) & pairs["basename_b"].isin(trained)
    b_here = pairs["basename_b"].isin(names) & pairs["basename_a"].isin(trained)
    partnered = set(pairs.loc[a_here, "basename_a"]) | set(pairs.loc[b_here, "basename_b"])
    return {
        "n_images": int(len(here)),
        "n_training_images": int(len(train)),
        "n_basename_in_training": int(len(names & trained)),
        "n_sha256_identical_to_a_training_image": int(here["sha256"].isin(set(train["sha256"])).sum()),
        "n_sharing_split_group_with_training": int(
            here["split_group"].dropna().isin(set(train["split_group"].dropna())).sum()
        ),
        "n_sharing_split_group_all_with_training": int(
            here["split_group_all"].dropna().isin(set(train["split_group_all"].dropna())).sum()
        ),
        "n_with_tier1_near_duplicate_in_training": int(len(partnered)),
        "source_confound": "all no-tumor images come from a different source than the tumor images (D-018 context), and the model "
        "was trained on no-tumor images of that source with empty masks",
        "sources": "data/processed/metadata.parquet, dup_pairs_t1.parquet (NCC >= 0.98)",
    }


def red_flags(rows: dict) -> dict:
    dice = any(r["tumor"]["overall"]["dice"]["mean"] >= RED_DICE for r in rows.values())
    acc = any(r["derived_binary"]["accuracy"] >= RED_ACCURACY for r in rows.values())
    return {
        "mean_dice_ge_0_95": bool(dice),
        "derived_binary_accuracy_ge_0_99": bool(acc),
        "leakage_check_required": bool(dice or acc),
    }


def annotation_ceiling(source: Path = METRICS / "p2_preprocess.json") -> dict:
    a = json.loads(source.read_text())["metrics"]["annotation_agreement"]
    return {
        "mean_dice": a["all_pairs"]["mean"],
        "n_pairs": a["all_pairs"]["n"],
        "mean_dice_differing_pairs": a["differing_pairs"]["mean"],
        "n_differing_pairs": a["differing_pairs"]["n"],
        "source": "reports/metrics/p2_preprocess.json",
        "label": a["label"],
    }


def set_summary(paths: Paths, split: str, ceiling: dict, hashes: dict, n_boot: int = N_BOOT) -> dict:
    rec = run_json(paths, split)
    m = rec["metrics"]
    df = predictions(paths, split)
    if (m["checkpoint_sha256"], m["postprocess_sha256"]) != (
        hashes["best_pt_sha256"],
        hashes["postprocess_json_sha256"],
    ):
        raise RuntimeError(f"{split}: the model files changed after the run")
    cluster, cut = m["cluster_col"], m["size_tertiles"]["size_tertile_cutpoints_px"]
    ci = {row: confidence_intervals(df, cluster, cut, prefix, n_boot, SEED) for row, prefix in ROWS.items()}
    check_against_run(rec, df, ci)
    rows = {}
    for row, prefix in ROWS.items():
        agg = seg_metrics.aggregate(df, cut, prefix)
        rows[row] = {
            "label": row_label(row, m["min_area"]),
            "min_area": m["min_area"] if row == "primary" else 0,
            "tumor": agg["tumor"],
            "no_tumor": agg["no_tumor"],
            "brisc_weighted_miou": agg["brisc_weighted_miou"],
            "ci95": ci[row],
            "derived_binary": derived_binary(df, prefix),
            "distance_to_annotation_ceiling": ceiling["mean_dice"] - agg["tumor"]["overall"]["dice"]["mean"],
        }
    out = {
        "model_run_id": RUN,
        "set": split,
        "set_label": m["split_label"],
        "model_sha256": hashes,
        "source_json": rel(paths.metrics / f"{RUN}_{split}_seg.json"),
        "predictions": rel(paths.predictions / f"{RUN}_{split}_seg.parquet"),
        "masks": rel(masks_path(paths, split)),
        "run_timestamp": rec["timestamp"],
        "run_git_hash": rec["git_hash"],
        "run_git_dirty": rec["git_dirty"],
        **{
            k: m[k]
            for k in (
                "n_listed",
                "n",
                "n_tumor",
                "n_no_tumor",
                "n_excluded_removed",
                "n_excluded_flagged_kept",
                "n_tumor_with_empty_gt",
                "cluster_col",
                "sigmoid_threshold",
                "brain_area_source",
            )
        },
        "min_area": m["min_area"],
        "size_tertile_cutpoints_px": cut,
        "annotation_ceiling": ceiling,
        "rows": rows,
    }
    out["red_flags"] = red_flags(rows)
    if out["red_flags"]["leakage_check_required"]:
        out["leakage_check"] = overlap_check(df)
    if split == "official":
        ref = p3.leakage_reference()
        out["row_label"], out["leakage_reference"] = p3.official_label(ref), ref
        reasons = pd.read_csv(repo_path("data/processed/exclusions.csv")).set_index("basename")["reason"].to_dict()
        out["excluded_images"] = excluded_block(df, reasons)
    if "cf_identity" in df:
        cf = counterfactual_block(df, cluster, n_boot)
        # same images, same seed: must agree with what the run itself computed
        for row, key in (("primary", "post_processed"), ("min_area_0", "raw")):
            if (
                abs(
                    cf[row]["overall"]["delta_mean_dice"]["point"]
                    - m["counterfactual"][key]["delta_mean_dice"]["point"]
                )
                > 1e-12
            ):
                raise RuntimeError("counterfactual recomputation differs from the run JSON")
        out["counterfactual"] = cf
    return out


# ------------------------------------------------------------------ official vs internal
def gap_official_minus_internal(paths: Paths, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    off, internal = predictions(paths, "official"), predictions(paths, "internal_test")
    off, internal = off[off["is_tumor"]], internal[internal["is_tumor"]]
    rows = {}
    for row, p in ROWS.items():

        def fn(d: pd.DataFrame, p=p) -> dict[str, float]:
            return {"mean_dice": float(d[f"{p}dice"].mean()), "mean_iou": float(d[f"{p}iou"].mean())}

        rows[row] = cluster_bootstrap_difference(fn, off, "split_group_all", internal, "split_group", n_boot, seed)
    gap = rows["primary"]["mean_dice"]["point"]
    return {
        "definition": "official minus internal-test, tumor images; positive = higher on the leakage-affected official test",
        "rows": rows,
        "trigger": GAP_TRIGGER,
        "trigger_fired": bool(gap > GAP_TRIGGER),
        "gap_positive": bool(gap > 0),
        "bootstrap": {"method": "clusters of each set resampled independently", "n_resamples": n_boot, "seed": seed},
        "caveat": "the two sets also differ in class mix and sources, so the gap is not only the effect of leakage",
    }


def partner_split(df: pd.DataFrame, places: pd.Series, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Dice by where the official image's tier-1 train partner sits (P3 groups a-e, same assignment code). Post-hoc, exploratory."""
    where = places.reindex(df["image_id"]).fillna(p3.NO_PARTNER).to_numpy()
    groups = {}
    for group, label in p3.PARTNER_GROUPS.items():
        sub = df[where == group]
        t, h = sub[sub["is_tumor"]], sub[~sub["is_tumor"]]
        rec = {
            "label": label,
            "n": int(len(sub)),
            "n_tumor": int(len(t)),
            "n_no_tumor": int(len(h)),
            "n_per_class": {str(c): int(n) for c, n in sub["class_code"].value_counts().sort_index().items()},
        }
        if group != "else_only_excluded_or_dropped" and len(t):
            rec["n_clusters_tumor"] = int(t["split_group_all"].nunique())
            for row, p in ROWS.items():

                def fn(d: pd.DataFrame, p=p) -> dict[str, float]:
                    return {
                        "mean_dice": float(d[f"{p}dice"].mean()),
                        "median_dice": float(d[f"{p}dice"].median()),
                        "mean_iou": float(d[f"{p}iou"].mean()),
                    }

                rec[row] = cluster_bootstrap(fn, t, "split_group_all", n_boot, seed)
        groups[group] = rec
    if sum(g["n"] for g in groups.values()) != len(df):
        raise ValueError("partner groups do not add up to the set")
    comparison = {"a": "in_model_training_rows", "e": p3.NO_PARTNER, "metric": "mean_dice, tumor images"}
    a, e = groups[comparison["a"]], groups[comparison["e"]]
    for row in ROWS:
        if row in a and row in e:
            x, y = a[row]["mean_dice"], e[row]["mean_dice"]
            overlap = x["lo"] <= y["hi"] and y["lo"] <= x["hi"]
            comparison[row] = {
                "difference": x["point"] - y["point"],
                "intervals_overlap": bool(overlap),
                "reading": "no clear evidence" if overlap else "intervals do not overlap",
            }
    return {
        "status": "post-hoc, exploratory (split defined after the overall score was known); groups differ in class mix",
        "cluster_col": "split_group_all",
        "groups": groups,
        "comparison": comparison,
    }


# ------------------------------------------------------------------ BRISC comparison
def _x100(rec: dict) -> dict:
    return {k: (100.0 * v if k in ("point", "lo", "hi") else v) for k, v in rec.items()}


def brisc_row(row: dict) -> dict:
    """Weighted mIoU x100 of one set/row: per-image and pooled-pixel, with the cluster-bootstrap intervals."""
    point, ci = row["brisc_weighted_miou"], row["ci95"]["brisc_weighted_miou"]
    return {
        "per_image": _x100(ci["per_image_weighted_miou"]),
        "pooled_pixel": _x100(ci["pooled_pixel_weighted_miou"]),
        "weights": {c: v["n"] for c, v in point["per_class"].items()},
        "per_class": {
            c: {
                "n": v["n"],
                "mean_per_image_iou": 100.0 * v["mean_per_image_iou"],
                "pooled_pixel_iou": 100.0 * v["pooled_pixel_iou"],
            }
            for c, v in point["per_class"].items()
        },
    }


def brisc_comparison(summaries: dict) -> dict:
    sets = {
        s: {
            "label": m["set_label"],
            "n_tumor": m["n_tumor"],
            "cluster_col": m["cluster_col"],
            **{row: brisc_row(m["rows"][row]) for row in ROWS},
        }
        for s, m in summaries.items()
    }
    off = sets["official"]
    return {
        "scale": "x100",
        "reference": {
            "model": "U-Net",
            "weighted_miou": BRISC_UNET,
            "source": BRISC_SOURCE,
            "definition": "foreground IoU weighted by tumor-type counts; per-image vs pooled not stated",
            "set": "official BRISC test",
        },
        "sets": sets,
        "official_vs_brisc": {
            "label": off["label"],
            "brisc_unet": BRISC_UNET,
            **{
                row: {
                    v: {"ours": off[row][v], "difference_ours_minus_brisc": off[row][v]["point"] - BRISC_UNET}
                    for v in ("per_image", "pooled_pixel")
                }
                for row in ROWS
            },
        },
        "caveats": [
            "BRISC does not say whether its IoU is per image or pooled over pixels; both are given and neither is "
            "claimed to be the matching variant",
            "our IoU is computed on 256x256 brain crops, not on the paper's image resolution",
            "architecture and training differ (ResNet34 encoder, fold-0 model trained on part of the training set, "
            "tumor + empty masks, BCE)",
            "the official test is leakage-affected (near-duplicates of training images)",
        ],
    }


# ------------------------------------------------------------------ summary + table
def _compact_row(row: dict) -> dict:
    t, h, ci = row["tumor"]["overall"], row["no_tumor"]["overall"], row["ci95"]
    return {
        "label": row["label"],
        "min_area": row["min_area"],
        "n_tumor": t["n"],
        "n_no_tumor": h["n"],
        "n_empty_prediction_tumor": t["n_empty_prediction"],
        "dice": t["dice"],
        "iou": t["iou"],
        "ci95": {
            **{k: ci["tumor"]["overall"][k] for k in ("mean_dice", "median_dice", "mean_iou", "median_iou")},
            "fp_rate": ci["no_tumor"]["overall"]["fp_rate"],
        },
        "no_tumor": h,
        "weighted_miou_x100": {
            v: _x100(ci["brisc_weighted_miou"][f"{v}_weighted_miou"]) for v in ("per_image", "pooled_pixel")
        },
        "derived_binary": row["derived_binary"],
        "distance_to_annotation_ceiling": row["distance_to_annotation_ceiling"],
    }


def summary(
    summaries: dict, brisc: dict, gap: dict, partner: dict | None, dev_share: dict | None, hashes: dict
) -> dict:
    internal = summaries["internal_test"]
    return {
        "model": {
            "run_id": RUN,
            "sha256": hashes,
            "min_area": internal["min_area"],
            "sigmoid_threshold": internal["sigmoid_threshold"],
        },
        "sets": {
            s: {
                "set_label": m["set_label"],
                "source_json": f"reports/metrics/p4_seg_eval_{s}.json",
                "run_timestamp": m["run_timestamp"],
                "run_git_dirty": m["run_git_dirty"],
                "n": m["n"],
                "n_tumor": m["n_tumor"],
                "n_no_tumor": m["n_no_tumor"],
                "cluster_col": m["cluster_col"],
                "rows": {row: _compact_row(m["rows"][row]) for row in ROWS},
                "red_flags": m["red_flags"],
            }
            for s, m in summaries.items()
        },
        "brisc": {
            "reference": brisc["reference"],
            "official_vs_brisc": brisc["official_vs_brisc"],
            "caveats": brisc["caveats"],
            "source_json": "reports/metrics/p4_brisc_comparison.json",
        },
        "counterfactual": internal.get("counterfactual"),
        "annotation_ceiling": internal["annotation_ceiling"],
        "gap_official_minus_internal": gap,
        "leakage_by_partner_location": partner,
        "dev_small_mask_share": dev_share,
    }


def _ci(rec: dict, digits: int = 4) -> str:
    if rec["point"] is None:
        return "undefined"
    return f"{rec['point']:.{digits}f} [{rec['lo']:.{digits}f}, {rec['hi']:.{digits}f}]"


def headline_table(s: dict) -> str:
    """Markdown from the ``metrics`` block of p4_seg_metrics.json only."""
    lines = [
        "# P4 segmentation headline results",
        "",
        f"Generated by `python -m btmri.eval.seg_final` from `reports/metrics/p4_seg_metrics.json`; do not edit. Model "
        f"{s['model']['run_id']}, sigmoid threshold {s['model']['sigmoid_threshold']}. Brackets are 95% cluster-bootstrap intervals "
        "(1,000 resamples, seed 42). Dice and IoU: per image, tumor images only (a missed tumor scores 0). FP: no-tumor images "
        "with any predicted component. Weighted mIoU: x100, weights = tumor-class counts of the set.",
        "",
        "| set | row | n tumor / no-tumor | mean Dice | median Dice | mean IoU | FP k/n | FP rate | weighted mIoU per-image | weighted mIoU pooled |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in s["sets"].items():
        for row, r in m["rows"].items():
            ci, h = r["ci95"], r["no_tumor"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        m["set_label"] if name == "official" else name,
                        f"{row} (min_area {r['min_area']})",
                        f"{r['n_tumor']} / {r['n_no_tumor']}",
                        _ci(ci["mean_dice"]),
                        _ci(ci["median_dice"]),
                        _ci(ci["mean_iou"]),
                        f"{h['n_fp']}/{h['n']}",
                        _ci(ci["fp_rate"]),
                        _ci(r["weighted_miou_x100"]["per_image"], 2),
                        _ci(r["weighted_miou_x100"]["pooled_pixel"], 2),
                    ]
                )
                + " |"
            )
    ref = s["brisc"]["reference"]
    lines += [
        "",
        f"BRISC {ref['model']} weighted mIoU {ref['weighted_miou']} on the official test ({ref['definition']}); "
        f"source: {ref['source']}. Not a like-for-like comparison, see `p4_brisc_comparison.json` → caveats.",
        f"Annotation ceiling (not a model result): mean Dice {s['annotation_ceiling']['mean_dice']:.4f} on "
        f"{s['annotation_ceiling']['n_pairs']} identical image pairs (`{s['annotation_ceiling']['source']}`).",
    ]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ build
def build(
    paths: Paths,
    cfg: dict,
    hashes: dict,
    dev_share: dict | None,
    n_boot: int = N_BOOT,
    places: pd.Series | None = None,
    force_partner: bool = False,
) -> dict:
    """All P4.4 JSON files and the table. ``force_partner`` is for the rehearsal, to run that branch on dev rows."""
    ceiling = annotation_ceiling()
    summaries = {s: set_summary(paths, s, ceiling, hashes, n_boot) for s in SETS}
    gap = gap_official_minus_internal(paths, n_boot)
    partner = None
    if gap["gap_positive"] or force_partner:
        places = p3.partner_locations(p3.leakage_reference())[0] if places is None else places
        partner = {
            "label": summaries["official"]["row_label"],
            "reason": "official minus internal-test mean Dice is positive",
            "trigger_fired": gap["trigger_fired"],
            **partner_split(predictions(paths, "official"), places, n_boot),
        }
    summaries["official"]["gap_official_minus_internal"] = gap
    summaries["official"]["leakage_by_partner_location"] = partner

    def write(name: str, rep_id: str, metrics: dict, artifacts: list[str], split: str) -> None:
        write_metrics_json(
            paths.metrics / name,
            run_id=rep_id,
            phase=4,
            task="REP",
            cfg=cfg,
            metrics=metrics,
            artifacts=[rel(paths.metrics / name), *artifacts],
            split=split,
        )

    for s, m in summaries.items():
        write(f"p4_seg_eval_{s}.json", REP_IDS[s], m, [m["source_json"], m["predictions"], m["masks"]], m["set_label"])
    brisc = {"model_run_id": RUN, "model_sha256": hashes, **brisc_comparison(summaries)}
    sources = [f"reports/metrics/p4_seg_eval_{s}.json" for s in SETS]
    write("p4_brisc_comparison.json", BRISC_REP_ID, brisc, sources, "internal_test, official, clean_t1, clean_t2")
    total = summary(summaries, brisc, gap, partner, dev_share, hashes)
    write(
        "p4_seg_metrics.json",
        SUMMARY_REP_ID,
        total,
        [*sources, "reports/metrics/p4_brisc_comparison.json", rel(paths.metrics / TABLE_NAME)],
        "internal_test, official, clean_t1, clean_t2",
    )
    written = json.loads((paths.metrics / "p4_seg_metrics.json").read_text())["metrics"]
    (paths.metrics / TABLE_NAME).write_text(headline_table(written), encoding="utf-8")
    return total


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    paths = Paths()
    logged = gate.logged_pairs(repo_path("docs/03_EXPERIMENTS.md"))
    for s in SETS:
        if logged.count((RUN, s)) != 1:
            raise SystemExit(f"expected exactly one test-set log row for {RUN} on {s}, found {logged.count((RUN, s))}")
    pre = json.loads((paths.metrics / PREFLIGHT).read_text())["metrics"]
    hashes = model_hashes(paths.models)
    if hashes != pre["model_sha256"]:
        raise SystemExit("the model files differ from the ones recorded by the pre-flight")
    cfg = run_json(paths, "internal_test")["config"]
    total = build(paths, cfg, hashes, pre["dev_small_mask_share"])
    print(headline_table(json.loads(json.dumps(json_safe(total)))))
    from btmri.eval.seg_final_figures import make_figures

    for f in make_figures(paths):
        print("->", f)


if __name__ == "__main__":
    main()
