"""P4.5: end-to-end pipeline metrics on internal-test from the saved P3 classifier and P4 segmentation predictions.

``python -m btmri.eval.pipeline``

The pipeline is a gate followed by a segmenter: if the classifier says "tumor", the answer is the U-Net mask; otherwise the answer is
an empty mask. A gate can only remove masks, so it can cost tumor Dice (missed tumors) and can remove false masks on healthy brains.

No model is loaded, no image is opened, nothing is chosen or tuned: every input is a file written by the single ``--final`` runs of P3
and P4. Decision rule: A15 (calibrated P(tumor) >= 0.5) is primary; plain argmax and the pre-registered t_rule are secondary rows.

Writes ``p4_pipeline_metrics.json``, ``p4_pipeline.png`` and appends a pipeline section to ``p4_seg_headline_table.md``.
Run after ``btmri.eval.seg_final`` (which rewrites that table).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from btmri.eval.bootstrap import cluster_bootstrap
from btmri.eval.metrics import decide_argmax, decide_threshold
from btmri.eval.seg_metrics import TUMOR_CLASSES, remove_small_components
from btmri.eval.seg_predict import load_masks
from btmri.utils.metrics_io import json_safe, repo_path, write_metrics_json
from btmri.utils.paths import FIGURES, METRICS, MODELS, REPORTS

CLS_RUN, SEG_RUN, REP_ID = "P3-CLS-006", "P4-SEG-005", "P4-REP-015"
ORDER = ["gl", "me", "pi", "no"]
EXPECTED_N = {"n": 979, "n_tumor": 779, "n_no_tumor": 200}
EXPECTED_ERRORS = {
    "threshold": (2, 1),
    "argmax": (2, 1),
    "t_rule": (13, 0),
}  # (FN, FP) of P3's internal-test evaluation
# row -> (classifier decision column, U-Net column prefix, rule name in P3, min component area)
ROWS = {
    "primary_A15": ("pred_threshold", "pp_", "threshold", 42),
    "argmax": ("pred_argmax", "pp_", "argmax", 42),
    "t_rule": ("pred_t_rule", "pp_", "t_rule", 42),
    "primary_A15_min_area_0": ("pred_threshold", "", "threshold", 0),
}
ROW_LABELS = {
    "primary_A15": "A15 (t = 0.5), min_area 42 (primary)",
    "argmax": "argmax, min_area 42",
    "t_rule": "t_rule 0.969 (pre-registered), min_area 42",
    "primary_A15_min_area_0": "A15 (t = 0.5), min_area 0",
}
USEFUL = 0.5  # "useful localization": pipeline Dice >= this (Phase 4 brief)
CURVE = (0.3, 0.5, 0.7, 0.9)
N_BOOT, SEED = 1000, 42
CLUSTER = "split_group"
SECTION = "## End-to-end pipeline"
TABLE = METRICS / "p4_seg_headline_table.md"
PREDICTIONS = REPORTS / "predictions"


def _rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(repo_path(".").resolve()))


def key(t: float) -> str:
    return f"{t:.1f}"


# ------------------------------------------------------------------ inputs
def join_predictions(cls: pd.DataFrame, seg: pd.DataFrame, expected: dict | None = None) -> pd.DataFrame:
    """One row per image, classifier and segmenter side by side. Stops unless the match is 1:1 with the same class and group."""
    for name, df in (("classifier", cls), ("segmentation", seg)):
        if df["image_id"].duplicated().any():
            raise ValueError(f"duplicated image_id in the {name} predictions")
    if set(cls["image_id"]) != set(seg["image_id"]):
        raise ValueError("classifier and segmentation predictions do not cover the same images")
    keep = ["image_id", "true_label", "true_idx", "pred_argmax", "pred_threshold", "pred_t_rule", CLUSTER]
    j = seg.merge(cls[keep].rename(columns={CLUSTER: "cls_split_group"}), on="image_id", how="inner", validate="1:1")
    if not (j["true_label"] == j["class_code"]).all():
        raise ValueError("true class differs between the two prediction files")
    if not (j["is_tumor"] == (j["true_label"] != "no")).all():
        raise ValueError("is_tumor disagrees with the true class")
    if not (j[CLUSTER] == j["cls_split_group"]).all():
        raise ValueError("split_group differs between the two prediction files")
    if expected:
        got = {"n": len(j), "n_tumor": int(j["is_tumor"].sum()), "n_no_tumor": int((~j["is_tumor"]).sum())}
        if got != expected:
            raise ValueError(f"joined counts {got}, expected {expected}")
    return j


def recompute_decisions(
    cls: pd.DataFrame, temperature: float, thresholds: dict[str, float]
) -> tuple[dict[str, np.ndarray], float]:
    """Class names per rule from the stored logits / T, and the largest difference to the stored (calibrated) probabilities."""
    logits = cls[[f"logit_{c}" for c in ORDER]].to_numpy(float) / temperature
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    stored = cls[[f"prob_{c}" for c in ORDER]].to_numpy(float)
    names = np.array(ORDER)
    out = {"argmax": names[decide_argmax(stored)]}
    out.update({rule: names[decide_threshold(stored, t, ORDER.index("no"))] for rule, t in thresholds.items()})
    return out, float(np.abs(probs - stored).max())


def verify_decisions(cls: pd.DataFrame, temperature: float, thresholds: dict[str, float], p3_rules: dict) -> dict:
    """The saved decision columns must equal the recomputed ones and give P3's FN/FP; any difference stops the task."""
    decisions, diff = recompute_decisions(cls, temperature, thresholds)
    if diff > 1e-6:
        raise RuntimeError(f"stored probabilities are not softmax(logits / {temperature}); max difference {diff}")
    truth_tumor = (cls["true_label"] != "no").to_numpy()
    out = {"temperature": temperature, "thresholds": thresholds, "max_probability_difference": diff, "rules": {}}
    for rule, column in (("threshold", "pred_threshold"), ("argmax", "pred_argmax"), ("t_rule", "pred_t_rule")):
        n_diff = int((decisions[rule] != cls[column].to_numpy()).sum())
        says_tumor = cls[column].to_numpy() != "no"
        fn, fp = int((truth_tumor & ~says_tumor).sum()), int((~truth_tumor & says_tumor).sum())
        p3 = p3_rules[rule]["overall"]["panel"]["binary_tumor"]
        if n_diff or (fn, fp) != (p3["fn"], p3["fp"]) or (fn, fp) != EXPECTED_ERRORS[rule]:
            raise RuntimeError(
                f"rule {rule}: {n_diff} decisions differ; FN/FP {fn}/{fp}, P3 JSON {p3['fn']}/{p3['fp']}, "
                f"expected {EXPECTED_ERRORS[rule]}"
            )
        out["rules"][rule] = {
            "column": column,
            "n_equal_to_recomputed": int(len(cls)),
            "fn": fn,
            "fp": fp,
            "equals_p3": True,
        }
    return out


def check_masks(seg: pd.DataFrame, masks: dict[str, np.ndarray], min_area: int) -> dict:
    """The saved masks must give the saved areas, so gating the table is the same as gating the masks."""
    if set(masks) != set(seg["image_id"]):
        raise RuntimeError("the mask file and the prediction table list different images")
    for r in seg.itertuples():
        raw = masks[r.image_id]
        if int(raw.sum()) != r.pred_area or int(remove_small_components(raw, min_area).sum()) != r.pp_pred_area:
            raise RuntimeError(f"{r.image_id}: mask area differs from the prediction table")
    return {"n_masks": len(masks), "areas_equal_to_table": True, "min_area": min_area}


# ------------------------------------------------------------------ the gate
def apply_gate(df: pd.DataFrame, decision_col: str, prefix: str) -> pd.DataFrame:
    """Pipeline result per image: the U-Net mask if the classifier says tumor, else an empty mask.

    A missed tumor therefore scores Dice 0 and IoU 0. ``unet_*`` keep the segmenter-alone values for paired comparisons.
    """
    gate = (df[decision_col] != "no").to_numpy()
    tumor = df["is_tumor"].to_numpy(bool)
    area = np.where(gate, df[f"{prefix}pred_area"].to_numpy(), 0)
    out = df[["image_id", "class_code", "plane", "is_tumor", CLUSTER]].copy()
    out["gate"] = gate
    out["pred_class"] = df[decision_col].to_numpy()
    out["pred_area"] = area
    for m in ("dice", "iou"):
        alone = df[f"{prefix}{m}"].to_numpy(float)
        out[f"unet_{m}"] = alone
        out[m] = np.where(tumor, np.where(gate, alone, 0.0), np.nan)
    out["unet_pred_area"] = df[f"{prefix}pred_area"].to_numpy()
    out["false_mask"] = ~tumor & (area > 0)
    out["type_correct"] = tumor & (out["pred_class"] == out["class_code"]).to_numpy()
    return out


# ------------------------------------------------------------------ tumor images
def tumor_stats(d: pd.DataFrame) -> dict[str, float]:
    """All tumor-image numbers on one sample, so the paired differences come from the same bootstrap resamples."""
    dice, alone = d["dice"].to_numpy(float), d["unet_dice"].to_numpy(float)
    q1, med, q3 = np.percentile(dice, [25, 50, 75])
    out = {
        "mean_dice": float(dice.mean()),
        "median_dice": float(med),
        "q1_dice": float(q1),
        "q3_dice": float(q3),
        "mean_iou": float(d["iou"].mean()),
        "unet_mean_dice": float(alone.mean()),
        "unet_mean_iou": float(d["unet_iou"].mean()),
        "diff_mean_dice": float((dice - alone).mean()),
        "diff_mean_iou": float((d["iou"].to_numpy(float) - d["unet_iou"].to_numpy(float)).mean()),
        "fully_correct": float((d["type_correct"].to_numpy(bool) & (dice >= USEFUL)).mean()),
    }
    for t in CURVE:
        k = key(t)
        out[f"useful_{k}"] = float((dice >= t).mean())
        out[f"unet_useful_{k}"] = float((alone >= t).mean())
        out[f"diff_useful_{k}"] = out[f"useful_{k}"] - out[f"unet_useful_{k}"]
    return out


def tumor_block(d: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    ci = cluster_bootstrap(tumor_stats, d, CLUSTER, n_boot, seed)
    dice, alone = d["dice"].to_numpy(float), d["unet_dice"].to_numpy(float)
    return {
        "n": int(len(d)),
        "n_clusters": int(d[CLUSTER].nunique()),
        "n_missed_by_classifier": int((~d["gate"]).sum()),
        "iqr_dice": ci["q3_dice"]["point"] - ci["q1_dice"]["point"],
        "counts": {
            "fully_correct": int((d["type_correct"] & (d["dice"] >= USEFUL)).sum()),
            "type_correct": int(d["type_correct"].sum()),
            **{f"useful_{key(t)}": int((dice >= t).sum()) for t in CURVE},
            **{f"unet_useful_{key(t)}": int((alone >= t).sum()) for t in CURVE},
        },
        "stats": ci,
    }


def loss_cause(gate: bool, unet_pred_area: float, dice: float) -> str:
    if not gate:
        return "classifier_miss"
    if unet_pred_area == 0:
        return "unet_empty_mask"
    return "unet_no_overlap" if dice == 0 else "unet_low_overlap"


def lost_images(d: pd.DataFrame) -> dict:
    """Every tumor image without a useful mask: classifier miss, or pipeline Dice below the threshold."""
    lost = d[d["is_tumor"] & (~d["gate"] | (d["dice"] < USEFUL))].sort_values("image_id")
    rows = [
        {
            "image_id": r.image_id,
            "class": r.class_code,
            "plane": r.plane,
            "cause": loss_cause(r.gate, r.unet_pred_area, r.unet_dice),
            "predicted_class": r.pred_class,
            "pipeline_dice": float(r.dice),
            "unet_alone_dice": float(r.unet_dice),
        }
        for r in lost.itertuples()
    ]
    causes = pd.Series([r["cause"] for r in rows], dtype=str).value_counts().sort_index()
    return {"n": len(rows), "by_cause": {str(k): int(v) for k, v in causes.items()}, "images": rows}


# ------------------------------------------------------------------ no-tumor images
def no_tumor_block(d: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """False masks on healthy brains, and which of the two stages said "tumor"."""
    clf, unet = d["gate"].to_numpy(bool), (d["unet_pred_area"] > 0).to_numpy()

    def fn(x: pd.DataFrame) -> dict[str, float]:
        return {"false_mask_rate": float(x["false_mask"].mean())}

    return {
        "n": int(len(d)),
        "n_clusters": int(d[CLUSTER].nunique()),
        "k_false_mask": int(d["false_mask"].sum()),
        "rate": cluster_bootstrap(fn, d, CLUSTER, n_boot, seed)["false_mask_rate"],
        "breakdown": {
            "classifier_fp": int(clf.sum()),
            "unet_fp": int(unet.sum()),
            "both": int((clf & unet).sum()),
            "classifier_only_unet_empty": int((clf & ~unet).sum()),
            "unet_only_gate_closed": int((~clf & unet).sum()),
        },
        "images": [
            {
                "image_id": r.image_id,
                "plane": r.plane,
                "classifier_says_tumor": bool(r.gate),
                "unet_mask_px": int(r.unet_pred_area),
                "pipeline_false_mask": bool(r.false_mask),
            }
            for r in d[clf | unet].sort_values("image_id").itertuples()
        ],
    }


def derived_binary(d: pd.DataFrame) -> dict:
    """Image-level "tumor if the pipeline returns a mask": only for the L8 red-flag check."""
    pred, truth = (d["pred_area"] > 0).to_numpy(), d["is_tumor"].to_numpy(bool)
    return {
        "n": int(len(d)),
        "fn": int((truth & ~pred).sum()),
        "fp": int((~truth & pred).sum()),
        "accuracy": float((pred == truth).mean()),
    }


def row_block(joined: pd.DataFrame, row: str, n_boot: int = N_BOOT) -> dict:
    column, prefix, rule, min_area = ROWS[row]
    d = apply_gate(joined, column, prefix)
    tumor = d[d["is_tumor"]]
    return {
        "label": ROW_LABELS[row],
        "decision_rule": rule,
        "min_area": min_area,
        "tumor": {
            "overall": tumor_block(tumor, n_boot),
            "per_class": {c: tumor_block(tumor[tumor["class_code"] == c], n_boot) for c in TUMOR_CLASSES},
        },
        "no_tumor": no_tumor_block(d[~d["is_tumor"]], n_boot),
        "derived_binary": derived_binary(d),
    }


# ------------------------------------------------------------------ table + figure
def _ci(rec: dict) -> str:
    return f"{rec['point']:.4f} [{rec['lo']:.4f}, {rec['hi']:.4f}]"


def table_section(m: dict) -> str:
    """Markdown from the ``metrics`` block of p4_pipeline_metrics.json only."""
    p = m["rows"]["primary_A15"]["tumor"]["overall"]
    lines = [
        f"{SECTION} (internal-test, from saved predictions)",
        "",
        "Generated by `python -m btmri.eval.pipeline` from `reports/metrics/p4_pipeline_metrics.json`; do not edit. Classifier "
        f"{CLS_RUN} gates U-Net {SEG_RUN}: mask only if the classifier says tumor, so a missed tumor scores Dice 0. Brackets: 95% "
        "cluster bootstrap on `split_group` (1,000 resamples, seed 42). Type correct and Dice >= 0.5 is descriptive.",
        "",
        "| row | mean Dice | median Dice | useful localization (Dice >= 0.5) | type correct and Dice >= 0.5 | "
        "mean Dice minus U-Net alone | no-tumor false masks | false-mask rate |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in m["rows"].values():
        s, h = r["tumor"]["overall"]["stats"], r["no_tumor"]
        lines.append(
            "| "
            + " | ".join(
                [
                    r["label"],
                    _ci(s["mean_dice"]),
                    _ci(s["median_dice"]),
                    _ci(s["useful_0.5"]),
                    _ci(s["fully_correct"]),
                    _ci(s["diff_mean_dice"]),
                    f"{h['k_false_mask']}/{h['n']}",
                    _ci(h["rate"]),
                ]
            )
            + " |"
        )
    lines += [
        "",
        f"U-Net alone, same {p['n']} tumor images (min_area 42): mean Dice {_ci(p['stats']['unet_mean_dice'])}, "
        f"useful localization {_ci(p['stats']['unet_useful_0.5'])}.",
    ]
    return "\n".join(lines) + "\n"


def append_section(table: Path, section: str) -> None:
    """Replace any earlier pipeline section, so re-running does not duplicate it."""
    base = table.read_text(encoding="utf-8").split(f"\n{SECTION}")[0].rstrip("\n")
    table.write_text(f"{base}\n\n{section}", encoding="utf-8")


def make_figure(m: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(m["rows"])
    primary = m["rows"]["primary_A15"]["tumor"]["overall"]["stats"]
    min0 = m["rows"]["primary_A15_min_area_0"]["tumor"]["overall"]["stats"]
    names = ["A15\n(primary)", "argmax", "t_rule\n0.969", "A15\nmin_area 0"]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, stat, title, ylabel in (
        (axes[0], "mean_dice", "Mean Dice, tumor images", "mean Dice (0 to 1)"),
        (axes[1], "useful_0.5", "Useful localization", "share of tumor images with Dice ≥ 0.5"),
    ):
        for offset, prefix, color, label, marker in (
            (-0.15, "unet_", "#E69F00", "U-Net alone", "s"),
            (0.15, "", "#0072B2", "pipeline", "o"),
        ):
            recs = [m["rows"][r]["tumor"]["overall"]["stats"][prefix + stat] for r in rows]
            point = np.array([r["point"] for r in recs])
            err = np.array([[r["point"] - r["lo"] for r in recs], [r["hi"] - r["point"] for r in recs]])
            ax.errorbar(x + offset, point, yerr=err, fmt=marker, color=color, capsize=4, label=label)
            for xi, v in zip(x + offset, point):
                ax.annotate(
                    f"{v:.3f}",
                    (xi, v),
                    textcoords="offset points",
                    xytext=(-6 if offset < 0 else 6, 0),
                    ha="right" if offset < 0 else "left",
                    va="center",
                    fontsize=7,
                )
        lows = [s[stat]["lo"] for s in (primary, min0)] + [
            m["rows"][r]["tumor"]["overall"]["stats"][stat]["lo"] for r in rows
        ]
        highs = [m["rows"][r]["tumor"]["overall"]["stats"]["unet_" + stat]["hi"] for r in rows]
        ax.set_ylim(min(lows) - 0.02, max(highs) + 0.03)
        ax.set_xticks(x, names)
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("classifier rule / post-processing")
        ax.legend(loc="lower center", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    ax = axes[2]
    parts = (
        ("classifier_fp", "classifier says tumor", "#0072B2"),
        ("unet_fp", "U-Net draws a mask", "#E69F00"),
        ("both", "both = pipeline false mask", "#009E73"),
    )
    width = 0.26
    top = 0
    for i, (field, label, color) in enumerate(parts):
        vals = [m["rows"][r]["no_tumor"]["breakdown"][field] for r in rows]
        top = max(top, *vals)
        bars = ax.bar(x + (i - 1) * width, vals, width, color=color, label=label)
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylim(0, top + 2)
    ax.set_title(f"False masks on {m['rows']['primary_A15']['no_tumor']['n']} no-tumor images")
    ax.set_ylabel("number of no-tumor images (count)")
    ax.set_xlabel("classifier rule / post-processing")
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(
        f"End-to-end pipeline vs U-Net alone, internal-test ({m['n_tumor']} tumor images); bars = 95% cluster bootstrap. "
        "The two left panels do not start at 0.",
        fontsize=11,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------ build
def build(n_boot: int = N_BOOT) -> dict:
    cls_path = PREDICTIONS / f"{CLS_RUN}_internal_test.parquet"
    seg_path = PREDICTIONS / f"{SEG_RUN}_internal_test_seg.parquet"
    mask_path = PREDICTIONS / f"{SEG_RUN}_internal_test_seg_masks.npz"
    threshold = json.loads((MODELS / CLS_RUN / "threshold.json").read_text())
    temperature = json.loads((MODELS / CLS_RUN / "calibration.json").read_text())["temperature"]
    min_area = json.loads((MODELS / SEG_RUN / "postprocess.json").read_text())["min_area"]
    if min_area != 42 or abs(threshold["temperature"] - temperature) > 1e-12:
        raise RuntimeError("model files differ from the frozen choices (min_area 42, one temperature)")
    cls, seg = pd.read_parquet(cls_path), pd.read_parquet(seg_path)
    joined = join_predictions(cls, seg, EXPECTED_N)
    p3_rules = json.loads((METRICS / "p3_eval_internal_test.json").read_text())["metrics"]["rules"]
    verified = verify_decisions(
        cls, temperature, {"threshold": threshold["threshold"], "t_rule": threshold["t_rule"]}, p3_rules
    )
    masks = check_masks(seg, load_masks(mask_path), min_area)
    rows = {r: row_block(joined, r, n_boot) for r in ROWS}
    p4 = json.loads((METRICS / "p4_seg_eval_internal_test.json").read_text())["metrics"]["rows"]
    for row, p4_row in (("primary_A15", "primary"), ("primary_A15_min_area_0", "min_area_0")):
        alone = rows[row]["tumor"]["overall"]["stats"]["unet_mean_dice"]["point"]
        if abs(alone - p4[p4_row]["tumor"]["overall"]["dice"]["mean"]) > 1e-12:
            raise RuntimeError("U-Net alone mean Dice differs from the P4.4 internal-test row")
    lost = {r: lost_images(apply_gate(joined, ROWS[r][0], ROWS[r][1])) for r in ROWS}
    mean_dice = max(r["tumor"]["overall"]["stats"]["mean_dice"]["point"] for r in rows.values())
    accuracy = max(r["derived_binary"]["accuracy"] for r in rows.values())
    inputs = (
        cls_path,
        seg_path,
        mask_path,
        MODELS / CLS_RUN / "threshold.json",
        MODELS / CLS_RUN / "calibration.json",
        MODELS / SEG_RUN / "postprocess.json",
    )
    return {
        "set": "internal_test",
        "classifier_run_id": CLS_RUN,
        "segmenter_run_id": SEG_RUN,
        "inference_run": False,
        "definition": "pipeline mask = U-Net mask (components below min_area removed) if the classifier says tumor, else empty; "
        "missed tumor = Dice 0; U-Net alone uses the same min_area as the row",
        "n": len(joined),
        "n_tumor": int(joined["is_tumor"].sum()),
        "n_no_tumor": int((~joined["is_tumor"]).sum()),
        "cluster_col": CLUSTER,
        "bootstrap": {"n_resamples": n_boot, "seed": SEED, "level": 0.95},
        "useful_threshold": USEFUL,
        "curve_thresholds": list(CURVE),
        "curve_note": "thresholds other than 0.5 are descriptive",
        "fully_correct_note": "descriptive: tumor type correct AND Dice >= 0.5",
        "inputs_sha256": {_rel(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "decision_check": verified,
        "mask_check": masks,
        "rows": rows,
        "lost_tumor_images": lost["primary_A15"],
        "lost_tumor_images_other_rows": {
            r: {"n": v["n"], "by_cause": v["by_cause"]} for r, v in lost.items() if r != "primary_A15"
        },
        "red_flags": {
            "mean_dice_ge_0_95": bool(mean_dice >= 0.95),
            "derived_binary_accuracy_ge_0_99": bool(accuracy >= 0.99),
            "max_derived_binary_accuracy": accuracy,
            "leakage_check": "docs/phases/PHASE_4_LOG.md (P4.5)",
        },
    }


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    metrics = build()
    cfg = json.loads((METRICS / f"{SEG_RUN}_internal_test_seg.json").read_text())["config"]
    out, figure = METRICS / "p4_pipeline_metrics.json", FIGURES / "p4_pipeline.png"
    write_metrics_json(
        out,
        run_id=REP_ID,
        phase=4,
        task="REP",
        cfg={**cfg, "report": "pipeline"},
        metrics=metrics,
        artifacts=[_rel(out), _rel(figure), _rel(TABLE), *metrics["inputs_sha256"]],
        split="internal_test (headline, D-018)",
    )
    written = json.loads(json.dumps(json_safe(metrics)))
    make_figure(written, figure)
    section = table_section(json.loads(out.read_text())["metrics"])
    append_section(TABLE, section)
    print(section)
    print("lost:", metrics["lost_tumor_images"]["n"], metrics["lost_tumor_images"]["by_cause"])
    print("red flags:", metrics["red_flags"])


if __name__ == "__main__":
    main()
