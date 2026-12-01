"""P4.2 driver: four fold-0 U-Net runs, one after the other, with the two pre-registered rules applied in between.

``nohup .venv/bin/python -m btmri.train.seg_p42 > logs/p4_2.log 2>&1 &``

Order: P4-SEG-003 (tumor-only, BCE) -> 004 (tumor-only, Dice+BCE) -> loss rule gives L* -> 005 (+ empty masks, L*) ->
training-set rule -> 006 (replicate of 004) -> reports. Each run is a separate ``btmri.train.segment`` process (clean RNG and GPU
state, so 006 really repeats 004), which also writes the val predictions. Validation only: nothing here can pass ``--final``.
Any failure (crash, non-finite loss or history) stops the driver; nothing is retried.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from btmri.eval import seg_p42_report as rep
from btmri.utils.paths import METRICS, MODELS, REPO_ROOT, REPORTS

CONFIG = "configs/seg_base.yaml"
FOLD = 0


def _now() -> str:
    return datetime.now(ZoneInfo("Africa/Cairo")).isoformat(timespec="seconds")


def train_command(run_id: str, loss: str, include_empty: bool, label: str) -> list[str]:
    """The ordinary training CLI: only the loss, the training set and the label differ from ``seg_base.yaml``."""
    return [
        sys.executable,
        "-m",
        "btmri.train.segment",
        "--config",
        CONFIG,
        "--fold",
        str(FOLD),
        "--run-id",
        run_id,
        "--override",
        f"loss.name={loss}",
        f"train.include_empty={'true' if include_empty else 'false'}",
        f"label={label}",
    ]


def label_for(loss: str, include_empty: bool) -> str:
    """Same text for 004 and 006, so their configs are identical (no colon: the override value is read as YAML)."""
    return f"P4.2 fold 0, {'tumor + empty masks' if include_empty else 'tumor-only'}, {loss}"


def run_one(run_id: str, loss: str, include_empty: bool) -> None:
    print(f"\n===== {run_id}: loss={loss} include_empty={include_empty} start {_now()} =====", flush=True)
    start, t0 = _now(), time.time()
    code = subprocess.run(
        train_command(run_id, loss, include_empty, label_for(loss, include_empty)), cwd=REPO_ROOT
    ).returncode
    seconds, end = time.time() - t0, _now()
    if code != 0:
        raise SystemExit(f"BLOCKED: {run_id} exited with code {code} after {seconds:.0f} s; no retry, no further runs")
    (MODELS / run_id / rep.WALL_CLOCK).write_text(json.dumps({"start": start, "end": end, "seconds": seconds}) + "\n")
    panel = rep.run_panel(run_id)
    if not panel["history_finite"]:
        raise SystemExit(f"BLOCKED: {run_id} has a non-finite value in its history")
    print(
        f"===== {run_id} done in {seconds / 60:.1f} min: val mean Dice {rep.best_dice(run_id):.4f}, best epoch {panel['best_epoch']}, "
        f"FP {panel['no_tumor']['n_fp']}/{panel['no_tumor']['n']} =====",
        flush=True,
    )


def print_eta() -> None:
    """Planning figure from the P4.1 smoke runs (steady seconds per epoch, tumor-only and + empty masks)."""
    sec = [
        json.loads((METRICS / f"{r}.json").read_text())["metrics"]["timing"]["steady_epoch_seconds_estimate"]
        for r in ("P4-SEG-001", "P4-SEG-002")
    ]
    per_epoch = 3 * sec[0] + sec[1]
    print(
        f"PID {os.getpid()} | ETA: about {per_epoch * 30 / 60:.0f} min if each run stops near epoch 30, at most about "
        f"{per_epoch * 60 / 60:.0f} min for 4 x 60 epochs (plus start-up and evaluation)",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    used = [
        r
        for r in rep.RUNS
        if (METRICS / f"{r}.json").exists()
        or (MODELS / r).exists()
        or (REPORTS / "predictions" / f"{r}_val_seg.parquet").exists()
    ]
    if used:
        raise SystemExit(f"BLOCKED: outputs already exist for {used}; nothing is overwritten")
    print_eta()
    run_one(rep.BCE_RUN, "bce", False)
    run_one(rep.DICE_BCE_RUN, "dice_bce", False)
    winner = rep.loss_rule(rep.best_dice(rep.BCE_RUN), rep.best_dice(rep.DICE_BCE_RUN))
    print(
        f"\nLOSS RULE: {rep.LOSS_RULE_TEXT}\n  Dice(003) - Dice(004) = "
        f"{rep.best_dice(rep.BCE_RUN) - rep.best_dice(rep.DICE_BCE_RUN):+.4f} -> L* = {winner}",
        flush=True,
    )
    run_one(rep.EMPTY_RUN, winner, True)
    o = rep.outcomes()
    print(
        f"\nTRAINING-SET RULE: {rep.TRAINSET_RULE_TEXT}\n  arm a = {o['arm_a']}; Dice(a) - Dice(005) = "
        f"{o['dice'][o['arm_a']] - o['dice'][rep.EMPTY_RUN]:+.4f} -> {o['chosen_train_set']} ({o['selected_p4_model']})",
        flush=True,
    )
    run_one(rep.REPLICATE_RUN, "dice_bce", False)
    print()
    rep.main([])
    print(f"\nDRIVER DONE {_now()}", flush=True)


if __name__ == "__main__":
    main()
