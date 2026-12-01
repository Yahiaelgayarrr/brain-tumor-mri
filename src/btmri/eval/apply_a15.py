"""Apply the Director's decision A15 (D-011 amendment) to the final classifier. No image and no test file is read.

``python -m btmri.eval.apply_a15``

Why: the pre-registered rule ("highest t with val sensitivity >= 0.98") raised t on fold-0 val and missed more tumors than plain
argmax, against its own purpose. A15 fixes the primary rule at t = 0.5 and keeps argmax and the pre-registered t as labelled rows.

Writes models/P3-CLS-006/threshold.json (read by ``btmri.eval``) and updates reports/metrics/p3_threshold.json: the candidates and
the sweep computed in P3.5 are kept unchanged, the status becomes "final (A15)" and the decision is quoted. Idempotent.
"""

from __future__ import annotations

import json

from btmri.eval import calibration as C
from btmri.eval import comparison_report as cr
from btmri.utils.metrics_io import write_metrics_json
from btmri.utils.paths import METRICS, MODELS

REP_ID = "P3-REP-013"
RUN_ID = "P3-CLS-006"
PRIMARY_T = 0.5
RULE_TEXT = "A15: tumor if calibrated P(tumor) >= 0.5, type = argmax(gl, me, pi)"
SECONDARY = ["argmax", "t_rule 0.969 (pre-registered)"]
STATUS = "final (A15)"
QUOTE = (
    "Option A ACCEPTED. D-011 amended: primary decision rule = tumor if calibrated P(tumor) = 1 − P(no tumor) ≥ 0.5; type = "
    "argmax over the three tumor classes. Secondary labelled rows from the same single --final predictions (no re-evaluation): "
    "plain 4-class argmax and the pre-registered t = 0.969. t_keep rejected (fitted to val). In the report, state openly that "
    "the pre-registered rule contradicted its own purpose on val and was corrected on val evidence before any test access."
)


def threshold_record(metrics: dict, temperature: float) -> dict:
    """The content of threshold.json. The exact pre-registered t comes from the P3.5 candidates, never from its rounded label."""
    if abs(metrics["temperature"] - temperature) > 1e-9:
        raise ValueError("p3_threshold.json was computed at another temperature than calibration.json")
    return {
        "threshold": PRIMARY_T,
        "temperature": temperature,
        "rule": RULE_TEXT,
        "secondary_rules": list(SECONDARY),
        "t_rule": metrics["candidates"]["t_rule"]["threshold"],
        "t_rule_source": "reports/metrics/p3_threshold.json -> metrics.candidates.t_rule.threshold",
    }


def amended_metrics(metrics: dict) -> dict:
    """p3_threshold.json metrics after A15; everything computed in P3.5 stays."""
    chosen = metrics["candidates"]["t_0.5"]
    return {
        **metrics,
        "status": STATUS,
        "pre_registered_status": C.STATUS_ESCALATE,
        "chosen_rule": RULE_TEXT,
        "chosen_threshold": PRIMARY_T,
        "secondary_rules": list(SECONDARY),
        "val_at_chosen_threshold": {k: chosen[k] for k in ("sensitivity", "specificity", "tp", "fn", "fp", "tn")},
        "director_decision": {"id": "A15", "quote": QUOTE},
        "threshold_file": f"models/{RUN_ID}/{C.THRESHOLD_FILE}",
    }


def main() -> None:
    path = METRICS / "p3_threshold.json"
    old = json.loads(path.read_text())
    metrics = old["metrics"]
    temperature = float(json.loads((MODELS / RUN_ID / C.CALIBRATION_FILE).read_text())["temperature"])
    record = threshold_record(metrics, temperature)
    (MODELS / RUN_ID / C.THRESHOLD_FILE).write_text(json.dumps(record, indent=2) + "\n")
    out = amended_metrics(metrics)
    cfg = cr.comparison_config(
        {
            "report": "threshold",
            "run_id_model": RUN_ID,
            "fold": 0,
            "target_sensitivity": metrics["target_sensitivity"],
            "min_specificity": metrics["min_specificity"],
            "amendment": "A15",
            "primary_threshold": PRIMARY_T,
        }
    )
    write_metrics_json(
        path, run_id=REP_ID, phase=3, task="REP", cfg=cfg, metrics=out, artifacts=old["artifacts"], split=old["split"]
    )
    C.load_rule_set(MODELS / RUN_ID)  # the file must be readable by btmri.eval
    v = out["val_at_chosen_threshold"]
    print(
        f"{record}\nstatus: {out['status']}; val at t = {PRIMARY_T}: sensitivity {v['sensitivity']:.4f}, specificity {v['specificity']:.4f}"
    )


if __name__ == "__main__":
    main()
