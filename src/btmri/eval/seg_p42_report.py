"""P4.2: the two pre-registered selection rules and their reports (D-013, D-012; PHASE_4_BRIEF).

``python -m btmri.eval.seg_p42_report [--docs-out <file>]``

Reads only saved fold-0 **validation** outputs (``reports/metrics/P4-SEG-00N*.json``, ``reports/predictions/*_val_seg.parquet``);
no model is run and no test set is touched. Writes ``p4_loss_ablation.json``, ``p4_trainset_comparison.json``,
``p4_seg_replicate.json`` and the P4.2 rows of ``docs/03_EXPERIMENTS.md``.

"Val Dice" = mean per-image Dice over the fold-0 val tumor images at the best checkpoint, threshold 0.5, min_area 0
(an empty prediction on a tumor image scores 0). Both rules compare point estimates; the intervals are reported, never used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from btmri.eval import seg_metrics
from btmri.eval.bootstrap import cluster_bootstrap, cluster_bootstrap_difference
from btmri.utils.config import load_seg_config
from btmri.utils.metrics_io import write_metrics_json
from btmri.utils.paths import DOCS, METRICS, MODELS, REPORTS

MARGIN = 0.010  # pre-registered: 1 percentage point of mean Dice, switch only if strictly larger
TOL = 1e-9  # floating point: 0.80 - 0.79 is 0.010000000000000009, which must count as "exactly 0.010"
N_BOOT, SEED = 1000, 42
CLUSTER = "split_group"
N_VAL_TUMOR, N_VAL_NO_TUMOR = 624, 160
FP_FLAG_RATE = 0.20  # P4.2 step 5: flag (do not stop) above this at min_area 0
REVISIT_DICE = 0.75  # D-013 "revisit if"

BCE_RUN, DICE_BCE_RUN, EMPTY_RUN, REPLICATE_RUN = "P4-SEG-003", "P4-SEG-004", "P4-SEG-005", "P4-SEG-006"
RUNS = (BCE_RUN, DICE_BCE_RUN, EMPTY_RUN, REPLICATE_RUN)
WALL_CLOCK = "wall_clock.json"  # written by the driver next to the weights

LOSS_RULE_TEXT = (
    "keep dice_bce unless val mean Dice(P4-SEG-003, bce) - val mean Dice(P4-SEG-004, dice_bce) > 0.010 (strict); "
    "the winner is L*"
)
TRAINSET_RULE_TEXT = (
    "D-013: choose include_empty (P4-SEG-005) unless val mean Dice(arm a) - val mean Dice(P4-SEG-005) > 0.010 "
    "(strict), arm a = the tumor-only run with loss L*"
)


# ------------------------------------------------------------------ rules
def exceeds_margin(difference: float, margin: float = MARGIN) -> bool:
    """``difference > margin``, strictly, with a tolerance so that rounding noise never turns "equal" into "greater"."""
    if not math.isfinite(difference):
        raise ValueError("a rule cannot be applied to a non-finite difference")
    return difference > margin + TOL


def loss_rule(dice_bce_only: float, dice_dice_bce: float) -> str:
    """L*: ``bce`` only if BCE alone is better by more than the margin, otherwise ``dice_bce`` stays."""
    return "bce" if exceeds_margin(dice_bce_only - dice_dice_bce) else "dice_bce"


def arm_a_run(winning_loss: str) -> str:
    """The tumor-only run trained with L* (training-set arm a)."""
    return {"bce": BCE_RUN, "dice_bce": DICE_BCE_RUN}[winning_loss]


def trainset_rule(dice_arm_a: float, dice_include_empty: float) -> str:
    """``include_empty`` unless it costs more than the margin in tumor Dice."""
    return "tumor_only" if exceeds_margin(dice_arm_a - dice_include_empty) else "include_empty"


# ------------------------------------------------------------------ saved outputs of one run
def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def val_table(run_id: str) -> pd.DataFrame:
    df = pd.read_parquet(REPORTS / "predictions" / f"{run_id}_val_seg.parquet")
    n_t, n_h = int(df["is_tumor"].sum()), int((~df["is_tumor"]).sum())
    if (n_t, n_h) != (N_VAL_TUMOR, N_VAL_NO_TUMOR):
        raise RuntimeError(
            f"{run_id}: val has {n_t} tumor / {n_h} no-tumor images, expected {N_VAL_TUMOR} / {N_VAL_NO_TUMOR}"
        )
    return df


def tumor_dice(run_id: str) -> pd.DataFrame:
    """image_id, split_group, dice of the val tumor images (min_area 0), sorted so that runs line up."""
    df = val_table(run_id)
    return df[df["is_tumor"]][["image_id", CLUSTER, "dice"]].sort_values("image_id").reset_index(drop=True)


def best_dice(run_id: str) -> float:
    """The number the rules compare."""
    d = tumor_dice(run_id)["dice"].to_numpy(float)
    if np.isnan(d).any():
        raise RuntimeError(f"{run_id}: NaN Dice on a tumor image")
    return float(d.mean())


def history_is_finite(history: list[dict]) -> bool:
    """Every recorded number of every epoch is present and finite (JSON writes NaN as null)."""
    return bool(history) and all(v is not None and math.isfinite(v) for h in history for v in h.values())


def run_panel(run_id: str) -> dict:
    """Everything P4.2 reports for one run, copied from its saved JSONs (the CIs are the eval's cluster bootstrap)."""
    train = _load(METRICS / f"{run_id}.json")
    ev = _load(METRICS / f"{run_id}_val_seg.json")["metrics"]
    m, tm = ev["raw"], train["metrics"]
    if ev["split"] != "val" or ev["sigmoid_threshold"] != 0.5 or train["config"]["eval"]["min_area"] != 0:
        raise RuntimeError(f"{run_id}: not a val evaluation at threshold 0.5 / min_area 0")
    best = tm["history"][tm["best_epoch"] - 1]

    def cell(s: dict) -> dict:
        return {"n": s["n"], "dice": s["dice"], "iou": s["iou"], "n_empty_prediction": s["n_empty_prediction"]}

    wall = MODELS / run_id / WALL_CLOCK
    return {
        "run_id": run_id,
        "loss": tm["loss"]["name"],
        "bce_weight": tm["loss"]["bce_weight"],
        "include_empty": tm["include_empty"],
        "train_set": "tumor + empty masks" if tm["include_empty"] else "tumor-only",
        "n_train_tumor": tm["train"]["tumor"],
        "n_train_no_tumor": tm["train"]["no_tumor"],
        "best_epoch": tm["best_epoch"],
        "stop_epoch": tm["stop_epoch"],
        "early_stopped": tm["early_stop_epoch"] is not None,
        "wall_clock": _load(wall) if wall.is_file() else None,
        "train_seconds_total": tm["timing"]["train_seconds_total"],
        "peak_vram_gb": tm["timing"]["peak_vram_gb"],
        "train_dice_at_best_epoch": best["train_dice"],
        "train_loss_at_best_epoch": best["train_loss"],
        "val_loss_at_best_epoch": best["val_loss"],
        "val_dice_at_best_epoch_training_time": best["val_dice"],
        "val_tumor": cell(m["tumor"]["overall"]),
        "val_mean_dice_ci95": ev["ci95_raw"]["tumor"]["overall"]["mean_dice"],
        "val_mean_iou_ci95": ev["ci95_raw"]["tumor"]["overall"]["mean_iou"],
        "per_class": {k: cell(v) for k, v in m["tumor"]["per_class"].items()},
        "per_plane": {k: cell(v) for k, v in m["tumor"]["per_plane"].items()},
        "per_size_tertile": {k: cell(v) for k, v in m["tumor"]["per_size_tertile"].items()},
        "size_tertile_cutpoints_px": m["size_tertile_cutpoints_px"],
        "no_tumor": m["no_tumor"]["overall"],
        "no_tumor_fp_rate_ci95": ev["ci95_raw"]["no_tumor"]["overall"]["fp_rate"],
        "history_finite": history_is_finite(tm["history"]),
        "red_flag_val_dice_ge_95": tm["red_flag_val_dice_ge_95"],
        "sources": [
            f"reports/metrics/{run_id}.json",
            f"reports/metrics/{run_id}_val_seg.json",
            f"reports/predictions/{run_id}_val_seg.parquet",
        ],
    }


# ------------------------------------------------------------------ comparisons
def _mean(col: str):
    return lambda d: {"mean": float(d[col].mean())}


def dice_difference(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """mean Dice(a) - mean Dice(b) on the same images, with two cluster-bootstrap intervals.

    ``paired``: whole split groups are resampled once and both runs are read on the same draw (the interval of the per-image
    difference) - the right one here, because both runs scored the same images. ``unpaired``: ``cluster_bootstrap_difference``,
    which draws the two sides independently and is therefore wider; kept because the task names that function.
    """
    if a["image_id"].tolist() != b["image_id"].tolist() or a[CLUSTER].tolist() != b[CLUSTER].tolist():
        raise RuntimeError("the two runs were not scored on the same images")
    d = pd.DataFrame({CLUSTER: a[CLUSTER], "delta": a["dice"].to_numpy(float) - b["dice"].to_numpy(float)})
    paired = cluster_bootstrap(_mean("delta"), d, CLUSTER, n_boot, seed)["mean"]
    unpaired = cluster_bootstrap_difference(_mean("dice"), a, CLUSTER, b, CLUSTER, n_boot, seed)["mean"]
    return {
        "point": paired["point"],
        "paired_ci95": paired,
        "unpaired_ci95_cluster_bootstrap_difference": unpaired,
        "n_images": int(len(d)),
        "n_clusters": int(d[CLUSTER].nunique()),
        "n_resamples": n_boot,
        "seed": seed,
    }


def replicate_stats(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """How much two identically configured runs differ (GPU nondeterminism): means and per-image agreement."""
    if a["image_id"].tolist() != b["image_id"].tolist():
        raise RuntimeError("the two runs were not scored on the same images")
    x, y = a["dice"].to_numpy(float), b["dice"].to_numpy(float)
    return {
        "abs_delta_mean_dice": float(abs(x.mean() - y.mean())),
        "per_image_dice_pearson_r": float(np.corrcoef(x, y)[0, 1]),
        "per_image_dice_spearman_r": float(pd.Series(x).corr(pd.Series(y), method="spearman")),
        "per_image_mean_abs_diff": float(np.abs(x - y).mean()),
        "per_image_max_abs_diff": float(np.abs(x - y).max()),
    }


def common_checks() -> dict:
    """Self-checks that span the four runs."""
    ids = {r: hashlib.sha256("\n".join(sorted(val_table(r)["image_id"])).encode()).hexdigest() for r in RUNS}
    panels = {r: run_panel(r) for r in RUNS}
    walls = [panels[r]["wall_clock"] for r in RUNS]
    sequential = None
    if all(walls):
        sequential = all(
            datetime.fromisoformat(p["end"]) <= datetime.fromisoformat(q["start"]) for p, q in zip(walls, walls[1:])
        )
    return {
        "n_val_images": len(val_table(RUNS[0])),
        "same_val_images_all_runs": len(set(ids.values())) == 1,
        "val_image_ids_sha256": ids[RUNS[0]],
        "all_histories_finite": all(p["history_finite"] for p in panels.values()),
        "runs_sequential_no_overlap": sequential,
        "same_size_tertile_cutpoints": len({tuple(p["size_tertile_cutpoints_px"]) for p in panels.values()}) == 1,
        "test_set_touched": any(
            (METRICS / f"{r}_{s}_seg.json").exists()
            for r in RUNS
            for s in ("internal_test", "official", "clean_t1", "clean_t2")
        ),
    }


def outcomes() -> dict:
    """Both rules applied to the saved runs."""
    d3, d4 = best_dice(BCE_RUN), best_dice(DICE_BCE_RUN)
    winner = loss_rule(d3, d4)
    arm_a = arm_a_run(winner)
    da, de = best_dice(arm_a), best_dice(EMPTY_RUN)
    chosen_set = trainset_rule(da, de)
    chosen_run = EMPTY_RUN if chosen_set == "include_empty" else arm_a
    return {
        "winning_loss": winner,
        "arm_a": arm_a,
        "chosen_train_set": chosen_set,
        "selected_p4_model": chosen_run,
        "dice": {BCE_RUN: d3, DICE_BCE_RUN: d4, EMPTY_RUN: de},
    }


def build_reports() -> dict[str, dict]:
    """{file name: metrics section} of the three P4.2 JSONs."""
    o = outcomes()
    checks = common_checks()
    empty = run_panel(EMPTY_RUN)
    if empty["loss"] != o["winning_loss"] or not empty["include_empty"]:
        raise RuntimeError(f"{EMPTY_RUN} was trained with loss {empty['loss']}, the rule chose {o['winning_loss']}")
    chosen = run_panel(o["selected_p4_model"])
    selected = {
        "selected_p4_model": o["selected_p4_model"],
        "selected_loss": o["winning_loss"],
        "selected_train_set": o["chosen_train_set"],
        "selected_val_mean_dice": chosen["val_tumor"]["dice"]["mean"],
        "selected_val_fp_rate_min_area_0": chosen["no_tumor"]["fp_rate"],
        "flag_selected_fp_rate_gt_20pct": bool(chosen["no_tumor"]["fp_rate"] > FP_FLAG_RATE),
        "d013_revisit_val_dice_lt_075": bool(chosen["val_tumor"]["dice"]["mean"] < REVISIT_DICE),
    }
    base = {
        "definition": "val mean Dice = mean per-image Dice over the 624 fold-0 val tumor images at the best checkpoint, "
        "threshold 0.5, min_area 0, empty prediction = 0",
        "margin": MARGIN,
        "rules_use": "point estimates",
        **selected,
        "checks": checks,
    }

    loss = {
        **base,
        "rule": LOSS_RULE_TEXT,
        "runs": {r: run_panel(r) for r in (BCE_RUN, DICE_BCE_RUN)},
        "difference_bce_minus_dice_bce": dice_difference(tumor_dice(BCE_RUN), tumor_dice(DICE_BCE_RUN)),
        "outcome": o["winning_loss"],
    }
    trainset = {
        **base,
        "rule": TRAINSET_RULE_TEXT,
        "arm_a_run": o["arm_a"],
        "include_empty_run": EMPTY_RUN,
        "runs": {r: run_panel(r) for r in (o["arm_a"], EMPTY_RUN)},
        "val_no_tumor_fp": {
            r: {k: run_panel(r)["no_tumor"][k] for k in ("n_fp", "n", "fp_rate")} for r in (o["arm_a"], EMPTY_RUN)
        },
        "difference_arm_a_minus_include_empty": dice_difference(tumor_dice(o["arm_a"]), tumor_dice(EMPTY_RUN)),
        "outcome": o["chosen_train_set"],
        "chosen_run": o["selected_p4_model"],
    }
    a, b = run_panel(DICE_BCE_RUN), run_panel(REPLICATE_RUN)
    same_cfg = _config_differences(DICE_BCE_RUN, REPLICATE_RUN)
    replicate = {
        **base,
        "purpose": "run-to-run noise from GPU nondeterminism; reported only, never changes a rule outcome",
        "runs": {DICE_BCE_RUN: a, REPLICATE_RUN: b},
        "config_keys_that_differ": same_cfg,
        **replicate_stats(tumor_dice(DICE_BCE_RUN), tumor_dice(REPLICATE_RUN)),
        "abs_delta_fp_count": abs(a["no_tumor"]["n_fp"] - b["no_tumor"]["n_fp"]),
        "difference_004_minus_006": dice_difference(tumor_dice(DICE_BCE_RUN), tumor_dice(REPLICATE_RUN)),
        "best_epochs": {DICE_BCE_RUN: a["best_epoch"], REPLICATE_RUN: b["best_epoch"]},
    }
    return {"p4_loss_ablation.json": loss, "p4_trainset_comparison.json": trainset, "p4_seg_replicate.json": replicate}


def _config_differences(a: str, b: str) -> list[str]:
    ca, cb = (_load(METRICS / f"{r}.json")["config"] for r in (a, b))
    return sorted(k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k))


# ------------------------------------------------------------------ docs (generated, never typed)
def _ci(c: dict) -> str:
    return f"{c['point']:.4f} [{c['lo']:.4f}, {c['hi']:.4f}]"


def experiment_rows(o: dict) -> list[str]:
    rows = []
    for r in RUNS:
        p = run_panel(r)
        role = {
            BCE_RUN: "loss ablation: BCE arm",
            DICE_BCE_RUN: "loss ablation: Dice+BCE arm",
            EMPTY_RUN: "training-set arm b (empty masks)",
            REPLICATE_RUN: f"replicate of {DICE_BCE_RUN} (noise only)",
        }[r]
        if r == o["arm_a"]:
            role += "; training-set arm a"
        if r == o["selected_p4_model"]:
            role += " — **selected P4 model**"
        loss = f"dice_bce w {p['bce_weight']}" if p["loss"] == "dice_bce" else "bce"
        rows.append(
            f"| {r} | {_load(METRICS / f'{r}.json')['timestamp'][:10]} | U-Net resnet34 (ImageNet) | fold 0, train {p['train_set']}, "
            f"loss {loss}, batch 16, lr 3e-4, ≤ 60 epochs, patience 8, seed 42, deterministic off; best/stop epoch "
            f"{p['best_epoch']}/{p['stop_epoch']} | mean Dice {_ci(p['val_mean_dice_ci95'])} (tumor, n={p['val_tumor']['n']}); "
            f"no-tumor FP {p['no_tumor']['n_fp']}/{p['no_tumor']['n']}; min_area 0 | — | — | `reports/metrics/{r}.json`, "
            f"`reports/metrics/{r}_val_seg.json` | {role} |"
        )
    return rows


def update_experiments(path: Path, rows: list[str]) -> None:
    """Replace (or add) the P4.2 rows right after the P4-SEG-002 row; running twice gives the same file."""
    prefixes = tuple(f"| {r} |" for r in RUNS)
    lines = [ln for ln in path.read_text().split("\n") if not ln.startswith(prefixes)]
    at = next(i for i, ln in enumerate(lines) if ln.startswith("| P4-SEG-002 |"))
    path.write_text("\n".join(lines[: at + 1] + rows + lines[at + 1 :]))


def log_tables(reports: dict[str, dict]) -> str:
    """Markdown tables for PHASE_4_LOG, every number taken from the three JSONs."""
    loss, trainset, rep = (
        reports[k] for k in ("p4_loss_ablation.json", "p4_trainset_comparison.json", "p4_seg_replicate.json")
    )
    panels = {r: run_panel(r) for r in RUNS}
    out = [
        "| run | loss | train set | best/stop epoch | minutes | train Dice @ best | val mean Dice [CI] | median Dice (IQR) | "
        "val mean IoU | median IoU (IQR) | FP k/160 | false area px (% brain), all / FP only |",
        "|" + "---|" * 12,
    ]
    for r, p in panels.items():
        t, h = p["val_tumor"], p["no_tumor"]
        fp_only = (
            "—"
            if not h["n_fp"]
            else f"{h['mean_false_area_px_fp_only']:.0f} ({h['mean_false_area_pct_brain_fp_only']:.2f}%)"
        )
        wall = "—" if not p["wall_clock"] else f"{p['wall_clock']['seconds'] / 60:.1f}"
        out.append(
            f"| {r} | {p['loss']} | {p['train_set']} | {p['best_epoch']}/{p['stop_epoch']} | {wall} | "
            f"{p['train_dice_at_best_epoch']:.4f} | {_ci(p['val_mean_dice_ci95'])} | {t['dice']['median']:.4f} ({t['dice']['iqr']:.4f}) | "
            f"{t['iou']['mean']:.4f} | {t['iou']['median']:.4f} ({t['iou']['iqr']:.4f}) | {h['n_fp']}/{h['n']} | "
            f"{h['mean_false_area_px_all']:.1f} ({h['mean_false_area_pct_brain_all']:.3f}%) / {fp_only} |"
        )
    out += [
        "",
        "Mean Dice / mean IoU of tumor images per group (n):",
        "",
        "| group | " + " | ".join(RUNS) + " |",
        "|" + "---|" * 5,
    ]
    for section, keys in (
        ("per_class", seg_metrics.TUMOR_CLASSES),
        ("per_plane", ("ax", "co", "sa")),
        ("per_size_tertile", seg_metrics.TERTILES),
    ):
        for k in keys:
            cells = [
                f"{panels[r][section][k]['dice']['mean']:.4f} / {panels[r][section][k]['iou']['mean']:.4f}"
                for r in RUNS
            ]
            out.append(f"| {k} (n={panels[RUNS[0]][section][k]['n']}) | " + " | ".join(cells) + " |")
    out.append("")
    for name, rec, key in (
        ("p4_loss_ablation.json", loss, "difference_bce_minus_dice_bce"),
        ("p4_trainset_comparison.json", trainset, "difference_arm_a_minus_include_empty"),
    ):
        d = rec[key]
        out.append(
            f"- `reports/metrics/{name}` — {key}: {d['point']:+.4f}; paired 95% CI [{d['paired_ci95']['lo']:+.4f}, "
            f"{d['paired_ci95']['hi']:+.4f}]; unpaired CI [{d['unpaired_ci95_cluster_bootstrap_difference']['lo']:+.4f}, "
            f"{d['unpaired_ci95_cluster_bootstrap_difference']['hi']:+.4f}] → outcome **{rec['outcome']}**."
        )
    out.append(
        f"- `reports/metrics/p4_seg_replicate.json` — |Δ mean Dice| {rep['abs_delta_mean_dice']:.4f}, |Δ FP count| "
        f"{rep['abs_delta_fp_count']}, per-image Dice Pearson r {rep['per_image_dice_pearson_r']:.4f}, per-image mean |Δ| "
        f"{rep['per_image_mean_abs_diff']:.4f}."
    )
    out.append(
        f"- Selected P4 model: **{loss['selected_p4_model']}** (val mean Dice {loss['selected_val_mean_dice']:.4f}, FP rate at "
        f"min_area 0 {loss['selected_val_fp_rate_min_area_0']:.4f})."
    )
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs-out", default=None, help="also write the markdown tables for the phase log to this file")
    a = ap.parse_args(argv)
    cfg = load_seg_config("configs/seg_base.yaml")
    reports = build_reports()
    for i, (name, metrics) in enumerate(reports.items(), start=1):
        sources = sorted({s for p in metrics["runs"].values() for s in p["sources"]})
        write_metrics_json(
            METRICS / name,
            run_id=f"P4-REP-{i:03d}",
            phase=4,
            task="REP",
            cfg=cfg,
            metrics=metrics,
            artifacts=[f"reports/metrics/{name}", *sources],
            split="dev fold 0 validation",
        )
        print("->", METRICS / name)
    update_experiments(DOCS / "03_EXPERIMENTS.md", experiment_rows(outcomes()))
    tables = log_tables(reports)
    if a.docs_out:
        Path(a.docs_out).write_text(tables)
    print(tables)
    print("checks:", json.dumps(reports["p4_loss_ablation.json"]["checks"], indent=2))


if __name__ == "__main__":
    main()
