"""Run the ``make reproduce`` stages in order.  ``python -m btmri.report.reproduce <make target> ...``

Why: a reproduction is only convincing if the stages run in a fixed order, one at a time (never two GPU stages at once), stop at
the first failure so a half-built chain cannot look like a pass, and leave one log with the time each stage took.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TextIO
from zoneinfo import ZoneInfo

from btmri.utils.paths import LOGS, REPO_ROOT


def _now() -> datetime:
    return datetime.now(ZoneInfo("Africa/Cairo"))


def _emit(line: str, log: TextIO) -> None:
    sys.stdout.write(line)
    sys.stdout.flush()
    log.write(line)
    log.flush()


def run_stages(
    stages: list[str],
    log_path: Path,
    make: tuple[str, ...] = ("make", "--no-print-directory"),
    cwd: Path = REPO_ROOT,
    walls: dict[str, float] | None = None,
) -> int:
    """Run each stage as ``make <stage>`` (a stage may carry variables, e.g. "check-docs STRICT=1"), teeing all output to ``log_path``; return the first non-zero exit code, else 0.

    ``walls``, if given, receives the wall time in seconds of every stage that ran."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        _emit(f"reproduce start {_now().isoformat(timespec='seconds')}  log={log_path}\n", log)
        began = time.monotonic()
        code = 0
        for stage in stages:
            start = time.monotonic()
            _emit(f"=== {stage}: start {_now().isoformat(timespec='seconds')}\n", log)
            with subprocess.Popen(
                [*make, *stage.split()],
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            ) as proc:
                for line in proc.stdout:
                    _emit(line, log)
            code = proc.returncode
            if walls is not None:
                walls[stage] = round(time.monotonic() - start, 1)
            _emit(
                f"=== {stage}: end {_now().isoformat(timespec='seconds')}  wall={time.monotonic() - start:.1f}s  "
                f"exit={code}\n",
                log,
            )
            if code:
                break
        verdict = "all stages passed" if not code else f"FAILED at {stage}"
        _emit(
            f"reproduce end {_now().isoformat(timespec='seconds')}  wall={time.monotonic() - began:.1f}s  {verdict}\n",
            log,
        )
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stages", nargs="+", help="make targets, run in the given order")
    args = ap.parse_args(argv)
    return run_stages(args.stages, LOGS / f"reproduce_{_now().strftime('%Y%m%d_%H%M%S')}.log")


if __name__ == "__main__":
    sys.exit(main())
