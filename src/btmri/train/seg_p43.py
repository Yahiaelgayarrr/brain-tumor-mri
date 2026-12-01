"""P4.3 step 2: seed-variance runs — the three selection runs repeated with seeds 0 and 1, one after the other.

``nohup .venv/bin/python -m btmri.train.seg_p43 > logs/p4_3_seeds.log 2>&1 &``

Why: the P4.2 bootstrap intervals describe which val patients were drawn, not how much a result moves when training itself is
repeated with another random seed. These runs measure that. They are **reported only**: selection stays on seed 42, as
pre-registered. Validation only; nothing here can pass ``--final``.

Before the first run, every planned config is compared with the saved config of its original: the only keys that may differ are
``seed`` and ``run_id``. Any failure stops the driver; nothing is retried.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import yaml

from btmri.utils.config import load_seg_config
from btmri.utils.paths import METRICS, MODELS, REPO_ROOT, REPORTS

CONFIG = "configs/seg_base.yaml"
FOLD = 0
WALL_CLOCK = "wall_clock.json"
ALLOWED_DIFFERENCES = {"seed", "run_id"}


@dataclass(frozen=True)
class SeedRun:
    run_id: str
    original: str
    seed: int


PLAN = (
    SeedRun("P4-SEG-007", "P4-SEG-003", 0),
    SeedRun("P4-SEG-008", "P4-SEG-003", 1),
    SeedRun("P4-SEG-009", "P4-SEG-004", 0),
    SeedRun("P4-SEG-010", "P4-SEG-004", 1),
    SeedRun("P4-SEG-011", "P4-SEG-005", 0),
    SeedRun("P4-SEG-012", "P4-SEG-005", 1),
)


def config_differences(a: dict, b: dict, prefix: str = "") -> set[str]:
    """Dotted keys on which two nested configs differ (a key missing on one side counts as different)."""
    out: set[str] = set()
    for k in set(a) | set(b):
        key = f"{prefix}{k}"
        if k not in a or k not in b:
            out.add(key)
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            out |= config_differences(a[k], b[k], key + ".")
        elif a[k] != b[k]:
            out.add(key)
    return out


def overrides(original_cfg: dict, seed: int) -> list[str]:
    """The original's loss, training set and label, plus the new seed."""
    return [
        f"loss.name={original_cfg['loss']['name']}",
        f"train.include_empty={'true' if original_cfg['train']['include_empty'] else 'false'}",
        f"label={original_cfg['label']}",
        f"seed={seed}",
    ]


def planned_config(run: SeedRun, original_cfg: dict) -> dict:
    """What the training CLI will save as ``config.yaml`` for this run."""
    return {**load_seg_config(CONFIG, overrides(original_cfg, run.seed)), "run_id": run.run_id, "fold": FOLD}


def saved_config(run_id: str) -> dict:
    return yaml.safe_load((MODELS / run_id / "config.yaml").read_text())


def check_only_seed_differs(run: SeedRun, cfg: dict, original_cfg: dict) -> None:
    diff = config_differences(cfg, original_cfg)
    if diff != ALLOWED_DIFFERENCES:
        raise SystemExit(
            f"BLOCKED: {run.run_id} differs from {run.original} in {sorted(diff)}, expected only {sorted(ALLOWED_DIFFERENCES)}"
        )


def train_command(run: SeedRun, original_cfg: dict) -> list[str]:
    return [
        sys.executable,
        "-m",
        "btmri.train.segment",
        "--config",
        CONFIG,
        "--fold",
        str(FOLD),
        "--run-id",
        run.run_id,
        "--override",
        *overrides(original_cfg, run.seed),
    ]


def _now() -> str:
    return datetime.now(ZoneInfo("Africa/Cairo")).isoformat(timespec="seconds")


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    used = [
        p.run_id
        for p in PLAN
        if (METRICS / f"{p.run_id}.json").exists()
        or (MODELS / p.run_id).exists()
        or (REPORTS / "predictions" / f"{p.run_id}_val_seg.parquet").exists()
    ]
    if used:
        raise SystemExit(f"BLOCKED: outputs already exist for {used}; nothing is overwritten")
    originals = {p.original: saved_config(p.original) for p in PLAN}
    for p in PLAN:  # every config is checked before any GPU time is spent
        check_only_seed_differs(p, planned_config(p, originals[p.original]), originals[p.original])
    seconds = sum(json.loads((MODELS / p.original / WALL_CLOCK).read_text())["seconds"] for p in PLAN)
    print(
        f"PID {os.getpid()} | start {_now()} | ETA about {seconds / 60:.0f} min if each run stops where its seed-42 original did "
        f"(early stopping can move this either way) | configs differ from the originals only in {sorted(ALLOWED_DIFFERENCES)}",
        flush=True,
    )
    for p in PLAN:
        print(f"\n===== {p.run_id}: {p.original} with seed {p.seed}, start {_now()} =====", flush=True)
        start, t0 = _now(), time.time()
        code = subprocess.run(train_command(p, originals[p.original]), cwd=REPO_ROOT).returncode
        took, end = time.time() - t0, _now()
        if code != 0:
            raise SystemExit(
                f"BLOCKED: {p.run_id} exited with code {code} after {took:.0f} s; no retry, no further runs"
            )
        (MODELS / p.run_id / WALL_CLOCK).write_text(json.dumps({"start": start, "end": end, "seconds": took}) + "\n")
        check_only_seed_differs(p, saved_config(p.run_id), originals[p.original])
        m = json.loads((METRICS / f"{p.run_id}.json").read_text())["metrics"]
        print(
            f"===== {p.run_id} done in {took / 60:.1f} min: val mean Dice {m['best_val']['val_dice']:.4f}, best/stop epoch "
            f"{m['best_epoch']}/{m['stop_epoch']} =====",
            flush=True,
        )
    print(f"\nDRIVER DONE {_now()}", flush=True)


if __name__ == "__main__":
    main()
