"""P3.5 cross-validation report: the final recipe on folds 0-4 (rubric step 7).

``python -m btmri.eval.cv_report --runs <fold-0 run> <fold-1 run> <fold-2 run> <fold-3 run> <fold-4 run>``
``python -m btmri.eval.cv_report --replicates <replicate run>:<original run> ... [--aborted <run> ...]``  (unplanned repeat runs)

Nothing is fitted or re-scored: numbers are copied from each run's JSONs. Checks (leakage, identical recipe, clean tree, finite
history, recomputed macro-F1) are recomputed here and fail the script. Dev rows only (``load_folds``).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import yaml

from btmri.data.datasets import fold_split
from btmri.data.splits import load_folds
from btmri.eval import comparison_report as cr
from btmri.utils.paths import METRICS, MODELS, REPORTS

REP_ID, REPLICATE_REP_ID = "P3-REP-008", "P3-REP-012"
RED_FLAG_ACCURACY = 0.99
FINAL_RECIPE = {"model": "resnet50", "imbalance": "none", "aug": {"enabled": True, "downscale": True}}
SUMMARY_KEYS = (
    "val_macro_f1",
    "val_balanced_accuracy",
    "val_accuracy",
    "f1_gl",
    "f1_me",
    "f1_pi",
    "f1_no",
    "tumor_sensitivity",
    "tumor_specificity",
    "ece",
    "train_eval_macro_f1",
    "train_minus_val_macro_f1",
)


def mean_std(rows: list[dict], keys: tuple[str, ...] = SUMMARY_KEYS) -> dict:
    """{key: mean, std (ddof = 1), min, max, n} over the given folds."""
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        out[k] = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)),
            "min": float(v.min()),
            "max": float(v.max()),
            "n": int(len(v)),
        }
    return out


def leakage_checks(fold: int) -> dict:
    """Train and validation of one fold share no image and no split group."""
    train, val = fold_split(fold)
    shared_ids = set(train["basename"]) & set(val["basename"])
    shared_groups = set(train["split_group"]) & set(val["split_group"])
    if shared_ids or shared_groups:
        raise ValueError(
            f"fold {fold}: train and val share {len(shared_ids)} images and {len(shared_groups)} split groups"
        )
    return {"train_val_shared_images": 0, "train_val_shared_split_groups": 0}


def fold_row(fold: int, run_id: str) -> dict:
    """Everything reported about one fold, with its checks."""
    s = cr.run_summary(run_id)
    fit = json.loads((METRICS / f"{run_id}.json").read_text())
    m = fit["metrics"]
    ev = json.loads((METRICS / f"{run_id}_val.json").read_text())["metrics"]
    panel = ev["rules"]["argmax"]["overall"]["panel"]
    cfg = yaml.safe_load((MODELS / run_id / "config.yaml").read_text())
    train, val = fold_split(fold)
    pred = pd.read_parquet(REPORTS / "predictions" / f"{run_id}_val.parquet")
    checks = {
        **s["checks"],
        **leakage_checks(fold),
        "config_fold_matches": cfg["fold"] == fold and m["fold"] == fold and ev["fold"] == fold,
        "recipe_is_final": cfg["model"]["name"] == FINAL_RECIPE["model"]
        and cfg["train"]["imbalance"] == FINAL_RECIPE["imbalance"]
        and cfg["aug"] == FINAL_RECIPE["aug"]
        and float(cfg["train"]["train_fraction"]) == 1.0,
        "val_rows_are_the_fold": pred["image_id"].tolist() == val["basename"].tolist(),
        "counts_match_folds": m["n_train"] == len(train) and m["n_val"] == len(val),
        "temperature_is_one": bool((pred["temperature"] == 1.0).all()),
    }
    for key in (
        "config_fold_matches",
        "recipe_is_final",
        "val_rows_are_the_fold",
        "counts_match_folds",
        "temperature_is_one",
    ):
        if not checks[key]:
            raise ValueError(f"{run_id} (fold {fold}): check failed: {key}")
    return {
        "fold": fold,
        "run_id": run_id,
        "train_json": s["train_json"],
        "val_json": s["val_json"],
        "n_train": m["n_train"],
        "n_val": m["n_val"],
        "val_macro_f1": s["macro_f1"],
        "val_macro_f1_ci95": s["macro_f1_ci95"],
        "val_balanced_accuracy": s["balanced_accuracy"],
        "val_accuracy": s["accuracy"],
        **{f"f1_{c}": panel["per_class"][c]["f1"] for c in s["class_order"]},
        "tumor_sensitivity": s["tumor_sensitivity"],
        "tumor_specificity": s["tumor_specificity"],
        "ece": s["ece"],
        "best_epoch": s["best_epoch"],
        "early_stop_epoch": s["early_stop_epoch"],
        "epochs_run": s["epochs_run"],
        "train_eval_macro_f1": s["train_eval_no_aug_macro_f1"],
        "train_minus_val_macro_f1": s["train_minus_val_macro_f1"],
        "red_flag_val_accuracy_ge_99": bool(s["accuracy"] >= RED_FLAG_ACCURACY),
        "checks": checks,
    }


def report(runs: list[str]) -> dict:
    if len(runs) != 5:
        raise ValueError("pass five runs, folds 0 to 4 in order")
    diffs = {}
    for run_id in runs[1:]:
        diff = cr.config_diff(runs[0], run_id)
        if set(diff) != {"fold", "run_id"}:
            raise ValueError(f"{runs[0]} and {run_id} must differ only in fold and run_id: {diff}")
        diffs[run_id] = diff
    folds = load_folds()
    vals = [fold_split(k)[1]["basename"] for k in range(5)]
    if sorted(pd.concat(vals)) != sorted(folds["basename"]):
        raise ValueError("the five validation folds must cover every dev image exactly once")
    rows = [fold_row(k, run_id) for k, run_id in enumerate(runs)]
    out = {
        "recipe": FINAL_RECIPE,
        "decision_rule": "argmax",
        "n_dev": int(len(folds)),
        "folds": rows,
        "summary_all_5_folds": mean_std(rows),
        "summary_folds_1_to_4": mean_std(rows[1:]),
        "std_ddof": 1,
        "note": "Fold 0 was also the selection fold (backbone, imbalance and Downscale choices), so its value is slightly "
        "optimistic; folds 1-4 took no part in those choices. In every fold the best epoch was chosen on that fold's "
        "own validation images (early stopping), so all five values carry that smaller optimism. The CV measures the "
        "stability of the recipe; it is not a test result.",
        "config_diffs_vs_fold0": diffs,
        "red_flag_folds": [r["fold"] for r in rows if r["red_flag_val_accuracy_ge_99"]],
    }
    cr._write(
        "p3_cv5_resnet50.json",
        REP_ID,
        out,
        [r["val_json"] for r in rows],
        {"report": "cross_validation", "run_ids": runs, "decision_rule": "argmax", "folds": [0, 1, 2, 3, 4]},
    )
    return out


def replicates(pairs: list[tuple[str, str]], aborted: list[str]) -> dict:
    """Compare unplanned repeat runs with the originals (same config except run_id). They are recorded, never used."""
    rows = []
    for rep, orig in pairs:
        diff = cr.config_diff(orig, rep)
        if set(diff) != {"run_id"}:
            raise ValueError(f"{rep} is not a repeat of {orig}: {diff}")
        a, b = (pd.read_parquet(REPORTS / "predictions" / f"{r}_val.parquet") for r in (orig, rep))
        cols = [c for c in a.columns if c.startswith("logit_")]
        ma, mb = (json.loads((METRICS / f"{r}.json").read_text()) for r in (orig, rep))
        rows.append(
            {
                "replicate": rep,
                "original": orig,
                "fold": mb["metrics"]["fold"],
                "config_diff": ["run_id"],
                "same_val_rows": a["image_id"].tolist() == b["image_id"].tolist(),
                "max_abs_logit_diff": float(np.abs(a[cols].to_numpy() - b[cols].to_numpy()).max()),
                "val_macro_f1_original": ma["metrics"]["val"]["macro_f1"],
                "val_macro_f1_replicate": mb["metrics"]["val"]["macro_f1"],
                "best_epoch_original": ma["metrics"]["best_epoch"],
                "best_epoch_replicate": mb["metrics"]["best_epoch"],
                "git_dirty": [ma["git_dirty"], mb["git_dirty"]],
                "git_hash": [ma["git_hash"], mb["git_hash"]],
            }
        )
    for run_id in aborted:
        if (METRICS / f"{run_id}.json").exists():
            raise ValueError(f"{run_id} has a metrics file, so it was not aborted")
    out = {
        "why": "the P3.5 run script was started a second time while the first was running; these runs are duplicates and are not used",
        "used_in_any_result": False,
        "replicates": rows,
        "aborted_without_metrics": aborted,
    }
    cr._write(
        "p3_cv_replicates.json",
        REPLICATE_REP_ID,
        out,
        [f"reports/metrics/{r['replicate']}.json" for r in rows],
        {"report": "cv_replicates", "pairs": [list(p) for p in pairs], "aborted": aborted},
    )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs", nargs=5)
    mode.add_argument("--replicates", nargs="+", metavar="REPLICATE:ORIGINAL")
    ap.add_argument("--aborted", nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.replicates:
        for r in replicates([tuple(x.split(":")) for x in a.replicates], a.aborted)["replicates"]:
            print(r["replicate"], "vs", r["original"], "max |logit diff|", r["max_abs_logit_diff"])
        return
    out = report(a.runs)
    for r in out["folds"]:
        print(r["fold"], r["run_id"], f"macro-F1 {r['val_macro_f1']:.4f} acc {r['val_accuracy']:.4f}")
    for name in ("summary_all_5_folds", "summary_folds_1_to_4"):
        s = out[name]["val_macro_f1"]
        print(f"{name}: macro-F1 {s['mean']:.4f} ± {s['std']:.4f}")
    print("red-flag folds:", out["red_flag_folds"] or "none")


if __name__ == "__main__":
    main()
