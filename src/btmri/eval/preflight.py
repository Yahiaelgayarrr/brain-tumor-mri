"""P3.6 pre-flight, before the first ``--final`` call; no test row, image or label is read.

``python -m btmri.eval.preflight``  (after ``btmri.eval --run-id P3-CLS-006 --split val --counterfactual --tag a15``)

a) the A15 dry run on fold-0 val: primary-rule sensitivity / specificity equal p3_threshold.json, and argmax equals the saved
   P3-CLS-006_val.json. That file was written before calibration existed (T = 1), so its probability-based numbers are compared on
   the dry run's logits at T = 1; the decisions are compared directly.
b) the checkpoints equal the recorded sha256.
c) the test-set log has no row for any model evaluated in this task.
Writes reports/metrics/p3_preflight.json; any failed check raises.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from btmri.eval import comparison_report as cr
from btmri.eval import final_checks as C
from btmri.eval import final_report as F
from btmri.eval import gate
from btmri.eval.calibration import apply_temperature
from btmri.eval.metrics import classification_panel, decide_argmax
from btmri.utils.metrics_io import json_safe, sha256_file, write_metrics_json
from btmri.utils.paths import METRICS, MODELS, REPORTS

REP_ID = "P3-REP-014"


def dry_run_check() -> dict:
    old = json.loads((METRICS / f"{F.CLS_RUN}_val.json").read_text())["metrics"]
    new_rec = json.loads((METRICS / f"{F.CLS_RUN}_val_a15.json").read_text())
    new = new_rec["metrics"]
    expected = json.loads((METRICS / "p3_threshold.json").read_text())["metrics"]["val_at_chosen_threshold"]
    primary = new["rules"][new["primary_rule"]]["overall"]["panel"]["binary_tumor"]
    if new["primary_rule"] != "threshold" or any(
        primary[k] != expected[k] for k in ("sensitivity", "specificity", "fn", "fp")
    ):
        raise AssertionError(f"primary rule on val {primary} differs from p3_threshold.json {expected}")
    df = pd.read_parquet(REPORTS / "predictions" / f"{F.CLS_RUN}_val_a15.parquet")
    saved = pd.read_parquet(REPORTS / "predictions" / f"{F.CLS_RUN}_val.parquet")
    order = new["class_order"]
    if (
        df["image_id"].tolist() != saved["image_id"].tolist()
        or df["pred_argmax"].tolist() != saved["pred_argmax"].tolist()
    ):
        raise AssertionError("argmax predictions differ from the saved val predictions")
    unscaled = apply_temperature(df[[f"logit_{c}" for c in order]].to_numpy(np.float32))
    again = json.loads(
        json.dumps(json_safe(classification_panel(df["true_idx"], unscaled, decide_argmax(unscaled), order)))
    )
    n_numbers = C._same(old["rules"]["argmax"]["overall"]["panel"], again, "argmax panel at T = 1")
    if old["ece"]["uncalibrated"] != new["ece"]["uncalibrated"]:
        raise AssertionError("uncalibrated ECE differs")
    a, b = old["rules"]["argmax"]["overall"]["panel"], new["rules"]["argmax"]["overall"]["panel"]
    differ = {
        "macro_roc_auc_ovr": [a["macro_roc_auc_ovr"], b["macro_roc_auc_ovr"]],
        **{f"roc_auc_ovr_{c}": [a["per_class"][c]["roc_auc_ovr"], b["per_class"][c]["roc_auc_ovr"]] for c in order},
        "binary_roc_auc": [a["binary_tumor"]["roc_auc"], b["binary_tumor"]["roc_auc"]],
        "binary_pr_auc": [a["binary_tumor"]["pr_auc"], b["binary_tumor"]["pr_auc"]],
    }
    return {
        "json": f"reports/metrics/{F.CLS_RUN}_val_a15.json",
        "git_hash": new_rec["git_hash"],
        "git_dirty": new_rec["git_dirty"],
        "primary_val": {k: primary[k] for k in ("sensitivity", "specificity", "fn", "fp")},
        "primary_equals_p3_threshold": True,
        "argmax_predictions_identical": True,
        "argmax_panel_at_T1_identical": True,
        "argmax_numbers_compared": n_numbers,
        "uncalibrated_ece_identical": True,
        "probability_ranking_metrics_saved_T1_vs_calibrated": {
            k: v for k, v in differ.items() if abs(v[0] - v[1]) > 1e-12
        },
        "reproduces_saved_val": new["reproduces_saved_val"],
    }


def checkpoint_check() -> dict:
    out = {}
    for run_id in sorted({r for r, _ in F.EXPECTED_PAIRS}):
        recorded = json.loads((METRICS / f"{run_id}_val.json").read_text())["metrics"]["checkpoint_sha256"]
        path = MODELS / run_id / ("best.pt" if (MODELS / run_id / "best.pt").exists() else "model.joblib")
        now = sha256_file(path)
        if now != recorded:
            raise AssertionError(f"{run_id}: checkpoint sha256 {now} != recorded {recorded}")
        out[run_id] = {"sha256": now, "recorded_in": f"reports/metrics/{run_id}_val.json", "equal": True}
    return out


def log_check() -> dict:
    pairs = gate.logged_pairs(F.Paths().experiments_md)
    models = {r for r, _ in F.EXPECTED_PAIRS}
    mine = [p for p in pairs if p[0] in models]
    audit = [p for p in pairs if p[0].startswith(("P1-", "P2-"))]
    other = [p for p in pairs if p[0].startswith("P3-") and p[0] not in models]
    if mine or other:
        raise AssertionError(f"the test-set log already has rows of P3 models: {mine + other}")
    return {"rows_for_the_models_of_this_task": 0, "rows_for_any_p3_model": 0, "rows_of_p1_p2_audit_probes": len(audit)}


def main() -> None:
    out = {"dry_run": dry_run_check(), "checkpoints": checkpoint_check(), "test_set_log": log_check()}
    path = METRICS / "p3_preflight.json"
    write_metrics_json(
        path,
        run_id=REP_ID,
        phase=3,
        task="REP",
        cfg=cr.comparison_config({"report": "preflight"}),
        metrics=out,
        artifacts=[F.rel(path), out["dry_run"]["json"]],
        split="dev fold 0 validation",
    )
    print(json.dumps(out, indent=2))
    print("->", F.rel(path))


if __name__ == "__main__":
    main()
