"""P3.6 self-checks on the finished ``--final`` runs -> reports/metrics/p3_final_checks.json.  ``python -m btmri.eval.final_checks``

Nothing is scored with a model: every number of every run JSON is recomputed from that run's prediction table (same functions), and
the headline ones once more with scikit-learn as independent code. Also: exactly one log row per (model, set), the rows each table
holds, temperature / thresholds equal to the val-fitted files, clean code and equal checkpoints. Any failure raises.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from btmri.data.splits import load_folds
from btmri.eval import comparison_report as cr
from btmri.eval import counterfactual as cfx
from btmri.eval import final_report as F
from btmri.eval import gate
from btmri.eval.calibration import CALIBRATION_FILE, apply_temperature, load_calibration, load_rule_set
from btmri.eval.metrics import decide_argmax, decide_threshold, ece
from btmri.eval.runner import evaluate_rule, load_exclusions
from btmri.utils.metrics_io import json_safe, sha256_file, write_metrics_json
from btmri.utils.paths import MODELS

REP_ID = "P3-REP-021"
TOL = 1e-9


def _same(a, b, where: str) -> int:
    """Recursive equality of a stored and a recomputed JSON value (floats within 1e-9); returns how many numbers were compared."""
    if isinstance(a, dict):
        if set(a) != set(b):
            raise AssertionError(f"{where}: keys differ {set(a) ^ set(b)}")
        return sum(_same(a[k], b[k], f"{where}.{k}") for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            raise AssertionError(f"{where}: lengths differ")
        return sum(_same(x, y, f"{where}[{i}]") for i, (x, y) in enumerate(zip(a, b)))
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None or abs(a - b) > TOL:
            raise AssertionError(f"{where}: {a} != {b}")
        return 1
    if a != b:
        raise AssertionError(f"{where}: {a!r} != {b!r}")
    return int(isinstance(a, int))


def _json(x):
    return json.loads(json.dumps(json_safe(x)))


def independent_check(df: pd.DataFrame, panel: dict, pred: np.ndarray, order: list[str]) -> None:
    """The headline point values again with scikit-learn."""
    y, probs = df["true_idx"].to_numpy(), df[[f"prob_{c}" for c in order]].to_numpy(float)
    labels = list(range(len(order)))
    pairs = [
        (panel["accuracy"], accuracy_score(y, pred)),
        (panel["macro_f1"], f1_score(y, pred, labels=labels, average="macro")),
        (panel["balanced_accuracy"], balanced_accuracy_score(y, pred)),
    ]
    pairs += [(panel["per_class"][c]["roc_auc_ovr"], roc_auc_score(y == i, probs[:, i])) for i, c in enumerate(order)]
    if "binary_tumor" in panel:
        no = order.index("no")
        b, score = panel["binary_tumor"], 1.0 - probs[:, no]
        t, p = y != no, pred != no
        pairs += [
            (b["sensitivity"], p[t].mean()),
            (b["specificity"], (~p[~t]).mean()),
            (b["roc_auc"], roc_auc_score(t, score)),
            (b["pr_auc"], average_precision_score(t, score)),
        ]
    if (
        any(abs(a - v) > 1e-6 for a, v in pairs)
        or panel["confusion_matrix"] != confusion_matrix(y, pred, labels=labels).tolist()
    ):
        raise AssertionError(f"scikit-learn disagrees: {pairs}")


def recompute_run(paths: F.Paths, run_id: str, split: str) -> dict:
    """Rebuild every metric of one run JSON from its parquet."""
    rec, df = F.run_json(paths, run_id, split), F.predictions(paths, run_id, split)
    m = rec["metrics"]
    order, n_boot, seed = m["class_order"], m["bootstrap"]["n_resamples"], m["bootstrap"]["seed"]
    logits = df[[f"logit_{c}" for c in order]].to_numpy(np.float32)
    probs = df[[f"prob_{c}" for c in order]].to_numpy(float)
    # tolerance 1e-6, not 1e-9: baseline "logits" are float64 log-probabilities but the table stores them as float32
    if (
        np.abs(apply_temperature(logits, m["temperature"]) - probs).max() > 1e-6
        or len(df) != m["n"]
        or df["image_id"].duplicated().any()
    ):
        raise AssertionError(f"{run_id} {split}: probabilities, row count or ids do not match")
    preds = F.rule_predictions(df, order, m["rule_thresholds"])
    n_numbers = 0
    for rule, stored in m["rules"].items():
        if rule != "argmax" and df[f"pred_{rule}"].tolist() != [order[i] for i in preds[rule]]:
            raise AssertionError(f"{run_id} {split}: saved {rule} predictions differ")
        again = _json(evaluate_rule(df, preds[rule], order, m["cluster_col"], m["task"], n_boot, seed))
        n_numbers += _same(stored, again, f"{run_id}.{split}.{rule}")
        independent_check(df, stored["overall"]["panel"], preds[rule], order)
    ece_t = ece(probs, df["true_idx"])[0] if m["temperature"] else None
    n_numbers += _same(
        [m["ece"]["uncalibrated"], m["ece"]["temperature_scaled"]],
        [ece(apply_temperature(logits), df["true_idx"])[0], ece_t],
        f"{run_id}.{split}.ece",
    )
    return {
        "run_id": run_id,
        "split": split,
        "rows": int(len(df)),
        "rules": list(m["rules"]),
        "numbers_recomputed": n_numbers,
        "git_hash": rec["git_hash"],
        "git_dirty": rec["git_dirty"],
        "timestamp": rec["timestamp"],
        "temperature": m["temperature"],
        "rule_thresholds": m["rule_thresholds"],
        "checkpoint_sha256": m["checkpoint_sha256"],
        "n_plane_noisy_dropped": m["n_plane_noisy_dropped"],
        "n_excluded_removed": m["n_excluded_removed"],
        "n_excluded_flagged_kept": m["n_excluded_flagged_kept"],
        "predictions_sha256": sha256_file(paths.predictions / f"{run_id}_{split}.parquet"),
    }


def recompute_counterfactual(paths: F.Paths) -> int:
    """Flip rates and ΔP(no) of both rules again from the per-image columns of the internal-test parquet."""
    m = F.run_json(paths, F.CLS_RUN, "internal_test")["metrics"]
    cf, order = m["counterfactual"], m["class_order"]
    df = F.predictions(paths, F.CLS_RUN, "internal_test")
    no = order.index("no")
    tum = df[df["true_idx"] != no]
    rules = {cf["rule"]: cf["variants"], **{r: v["variants"] for r, v in cf["other_rules"].items()}}
    n_numbers = 0
    for rule, variants in rules.items():
        suffix = "" if rule == cf["rule"] else f"_{rule}"
        t = None if rule == "argmax" else m["rule_thresholds"][rule]
        orig = F.rule_predictions(tum, order, {} if t is None else {rule: t})[rule]
        for name, stored in variants.items():
            logits = tum[[f"cf_{name}_logit_{c}" for c in order]].to_numpy(np.float32)
            p_cf = apply_temperature(logits, m["temperature"])
            cf_pred = decide_argmax(p_cf) if t is None else decide_threshold(p_cf, t, no)
            if tum[f"cf_{name}_pred{suffix}"].tolist() != [order[i] for i in cf_pred]:
                raise AssertionError(f"counterfactual {rule} {name}: saved predictions differ")
            d = pd.DataFrame(
                {
                    "class_code": tum["true_label"].to_numpy(),
                    "identity": tum["cf_identity"].to_numpy().astype(bool),
                    "orig_is_no": orig == no,
                    "cf_is_no": cf_pred == no,
                    "p_no_orig": tum["prob_no"].to_numpy(),
                    "p_no_cf": p_cf[:, no],
                    m["cluster_col"]: tum[m["cluster_col"]].to_numpy(),
                    "scale_bin": tum["orig_side_bin"].astype(str).to_numpy(),
                }
            )
            again = _json(
                {
                    "jpeg_quality": stored["jpeg_quality"],
                    **cfx.summarize(d, m["cluster_col"], m["bootstrap"]["n_resamples"], m["bootstrap"]["seed"]),
                }
            )
            n_numbers += _same(stored, again, f"counterfactual.{rule}.{name}")
    return n_numbers


def test_log_check(paths: F.Paths, runs: list[dict]) -> dict:
    """One row per (model, set), none incomplete; no other row of these models anywhere in the log."""
    pairs = gate.logged_pairs(paths.experiments_md)
    models = {r for r, _ in F.EXPECTED_PAIRS}
    mine = [p for p in pairs if p[0] in models]
    rows = F.log_rows(paths.experiments_md)
    if (
        sorted(mine) != sorted(F.EXPECTED_PAIRS)
        or len(rows) != len(F.EXPECTED_PAIRS)
        or any("INCOMPLETE" in r or "ABORTED" in r for r in rows)
    ):
        raise AssertionError(f"test-set log: expected {len(F.EXPECTED_PAIRS)} complete rows, found {mine}")
    return {
        "n_rows": len(rows),
        "pairs": [f"{r} × {s}" for r, s in mine],
        "duplicates": len(mine) - len(set(mine)),
        "rows_of_earlier_audit_probes": len([p for p in pairs if p[0].startswith(("P1-", "P2-"))]),
    }


def set_checks(paths: F.Paths, runs: list[dict]) -> dict:
    """What the prediction tables hold: no dev image on a test set, the official rows complete, exclusions only on official."""
    dev, excluded = set(load_folds()["basename"]), load_exclusions()
    out = {}
    for r in runs:
        ids = set(F.predictions(paths, r["run_id"], r["split"])["image_id"])
        entry = {
            "rows": len(ids),
            "dev_ids": len(ids & dev),
            "excluded_ids": len(ids & excluded),
            "plane_noisy_listed_apart": r["n_plane_noisy_dropped"],
        }
        if entry["dev_ids"]:
            raise AssertionError(f"{r['run_id']} {r['split']}: dev ids in a test table")
        if r["split"] != "official" and entry["excluded_ids"]:
            raise AssertionError(f"{r['run_id']} {r['split']}: excluded ids outside the official row")
        if r["split"] == "official" and entry["rows"] + entry["plane_noisy_listed_apart"] != 1000:
            raise AssertionError(
                f"{r['run_id']} official: {entry['rows']} rows + {entry['plane_noisy_listed_apart']} noisy != 1000"
            )
        out[f"{r['run_id']}_{r['split']}"] = entry
    return out


def fitted_on_val_check(runs: list[dict]) -> dict:
    """T and thresholds of every run equal the files in models/, which were written from fold-0 val before the first test run."""
    first = min(datetime.fromisoformat(r["timestamp"]) for r in runs)
    model_dir = MODELS / F.CLS_RUN
    temperature, threshold = load_calibration(model_dir)
    extra = load_rule_set(model_dir)["extra_thresholds"]
    expected = {"threshold": threshold, **extra}
    for r in runs:
        want_t, want_rules = (temperature, expected) if r["run_id"] == F.CLS_RUN else (None, {})
        if r["temperature"] != want_t or r["rule_thresholds"] != want_rules:
            raise AssertionError(
                f"{r['run_id']} {r['split']}: temperature / thresholds differ from models/{r['run_id']}"
            )
    files = {}
    for name in (CALIBRATION_FILE, "threshold.json"):
        path = model_dir / name
        written = datetime.fromtimestamp(path.stat().st_mtime, tz=first.tzinfo)
        if written >= first:
            raise AssertionError(f"{path.name} was written after the first test evaluation")
        files[name] = {"written": written.isoformat(timespec="seconds"), "sha256": sha256_file(path)}
    cal = json.loads((F.METRICS / "p3_calibration.json").read_text())
    if cal["split"] != "dev fold 0 validation" or cal["metrics"]["temperature"] != temperature:
        raise AssertionError("p3_calibration.json does not describe a val fit of this temperature")
    return {
        "temperature": temperature,
        "thresholds": expected,
        "files": files,
        "first_final_run": first.isoformat(timespec="seconds"),
        "fitted_on": "dev fold 0 validation (p3_calibration.json); threshold 0.5 is fixed by A15, t_rule from p3_threshold.json",
    }


def checkpoint_check(paths: F.Paths, runs: list[dict]) -> dict:
    """Checkpoint of every run = the one recorded at its validation evaluation = the file on disk now."""
    out = {}
    for run_id in sorted({r["run_id"] for r in runs}):
        recorded = F.read(paths, f"{run_id}_val.json")["metrics"]["checkpoint_sha256"]
        path = MODELS / run_id / ("best.pt" if (MODELS / run_id / "best.pt").exists() else "model.joblib")
        now = hashlib.sha256(path.read_bytes()).hexdigest()
        if {recorded, now} != {r["checkpoint_sha256"] for r in runs if r["run_id"] == run_id}:
            raise AssertionError(f"{run_id}: checkpoint hashes differ")
        out[run_id] = now
    return out


def red_flags(paths: F.Paths) -> dict:
    acc = {
        s: {
            r: v["overall"]["panel"]["accuracy"] for r, v in F.run_json(paths, F.CLS_RUN, s)["metrics"]["rules"].items()
        }
        for s in F.SETS
    }
    base = {
        f"{r} {s}": F.run_json(paths, r, s)["metrics"]["rules"]["argmax"]["overall"]["panel"]["accuracy"]
        for r, _ in F.LADDER
        for s in F.BASELINE_SETS
    }
    short = F.read(paths, "p3_shortcut_checks.json")["metrics"]["red_flag"]
    binary = {}
    for s in F.SETS:
        for r, v in F.run_json(paths, F.CLS_RUN, s)["metrics"]["rules"].items():
            b = v["overall"]["panel"]["binary_tumor"]
            binary.setdefault(s, {})[r] = (b["tp"] + b["tn"]) / (b["tp"] + b["tn"] + b["fp"] + b["fn"])
    return {
        "classifier_accuracy": acc,
        "accuracy_ge_99": [f"{s} {r}" for s, v in acc.items() for r, a in v.items() if a >= 0.99],
        "derived_binary_accuracy": binary,
        "derived_binary_accuracy_ge_99": [f"{s} {r}" for s, v in binary.items() for r, a in v.items() if a >= 0.99],
        "baselines_ge_99": [k for k, a in base.items() if a >= 0.99],
        "counterfactual_flip_rate": short,
        "plane_note": "plane accuracy is exempt from the >= 99% rule (CLAUDE.md L8)",
    }


def checks(paths: F.Paths = F.Paths()) -> dict:
    runs = [recompute_run(paths, r, s) for r, s in F.EXPECTED_PAIRS]
    if any(r["git_dirty"] for r in runs):
        raise AssertionError("a --final run was made from a dirty tree")
    return {
        "test_log": test_log_check(paths, runs),
        "runs": runs,
        "sets": set_checks(paths, runs),
        "counterfactual_numbers_recomputed": recompute_counterfactual(paths),
        "fitted_on_val": fitted_on_val_check(runs),
        "checkpoints_sha256": checkpoint_check(paths, runs),
        "red_flags": red_flags(paths),
    }


def main() -> None:
    paths = F.Paths()
    out = checks(paths)
    path = paths.metrics / "p3_final_checks.json"
    write_metrics_json(
        path,
        run_id=REP_ID,
        phase=3,
        task="REP",
        cfg=cr.comparison_config({"report": "final_checks"}),
        metrics=out,
        artifacts=[F.rel(path)],
        split=", ".join(F.SETS),
    )
    log = out["test_log"]
    print(f"test-set log: {log['n_rows']} rows, duplicates {log['duplicates']}")
    for p in log["pairs"]:
        print("  ", p)
    for r in out["runs"]:
        print(
            f"{r['run_id']} {r['split']}: rows {r['rows']}, {r['numbers_recomputed']} numbers recomputed from parquet, git {r['git_hash']} dirty={r['git_dirty']}"
        )
    print("counterfactual numbers recomputed:", out["counterfactual_numbers_recomputed"])
    print("T / thresholds:", out["fitted_on_val"]["temperature"], out["fitted_on_val"]["thresholds"])
    print(
        "red flags: accuracy >= 99%:",
        out["red_flags"]["accuracy_ge_99"] or "none",
        "| baselines:",
        out["red_flags"]["baselines_ge_99"] or "none",
        "| max flip rate:",
        out["red_flags"]["counterfactual_flip_rate"]["max_flip_rate"],
    )
    print("derived binary (tumor vs no tumor) accuracy:", out["red_flags"]["derived_binary_accuracy"])
    print("->", F.rel(path))


if __name__ == "__main__":
    main()
