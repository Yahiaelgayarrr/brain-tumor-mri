"""Check a running build against the golden file by calling its real command line (P8a.5, Brief K5).

Why a module and not a second comparison: the container smoke test must apply exactly the rule of the CI model
contract (probabilities within the stored atol, mask Dice at least the stored limit, decisions, warnings and guard
flags identical). That rule is ``btmri.contract.golden.compare_case``; this module only feeds it. Each synthetic case
is generated here (``btmri.contract.synthetic``), written to a temporary PNG, and sent through
``btmri predict --json --mask-rle`` as a separate process, so what is checked is what a user would run, including
start-up and weight loading.

Run (inside the image): ``python -m btmri.contract.check --golden /golden/contract_v1.json --latency-runs 5``. Prints
one JSON document; exit status 0 when every case agrees with the golden file, 1 when one does not, 2 when the golden
file is unusable.

Latency: ``wall_ms`` is the time of the whole command (process start, imports, loading the three models, the
prediction); ``pipeline_ms`` is the sum of the stages the command reports in ``timings_ms`` (model loading excluded,
as in the app).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

from btmri.contract import golden
from btmri.contract.synthetic import CASES, Case

#: (path of a PNG) -> (process exit status, parsed JSON record, wall-clock milliseconds)
CliRunner = Callable[[Path], tuple[int, dict, float]]


def subprocess_cli(command: list[str]) -> CliRunner:
    """A runner that executes ``<command> predict PATH --json --mask-rle`` and parses what it prints."""

    def run(path: Path) -> tuple[int, dict, float]:
        start = time.perf_counter()
        try:
            done = subprocess.run(
                [*command, "predict", str(path), "--json", "--mask-rle"], capture_output=True, text=True
            )
        except OSError as exc:  # the command does not exist: a failed case, not a traceback
            return 127, golden.error_record("cli_not_found", f"{command[0]}: {exc.strerror or exc}"), 0.0
        wall = (time.perf_counter() - start) * 1000
        try:
            record = json.loads(done.stdout)
        except json.JSONDecodeError:
            record = golden.error_record("no_json", f"exit {done.returncode}: {done.stderr.strip()[-300:]}")
        return done.returncode, record, wall

    return run


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100) of a non-empty list; with few runs the 95th is the slowest one."""
    ordered = sorted(values)
    return ordered[max(1, math.ceil(len(ordered) * q / 100)) - 1]


def pipeline_ms(record: dict) -> float | None:
    """Sum of the stage timings of one record (None for an error record)."""
    timings = record.get("timings_ms")
    return None if not timings else float(sum(v for v in timings.values() if isinstance(v, (int, float))))


def check_cases(golden_doc: dict, run: CliRunner, workdir: Path, cases: tuple[Case, ...] = CASES) -> dict:
    """Run every golden case through ``run`` and compare with ``golden.compare_case``.

    A case that exists in the golden file but not in the generators (or whose pixels changed) is a failure, not a skip.
    """
    by_name = {c.name: c for c in cases}
    out: dict[str, dict] = {}
    for item in golden_doc["cases"]:
        name = item["name"]
        case = by_name.get(name)
        if case is None:
            out[name] = {"ok": False, "mismatches": ["case is not in btmri.contract.synthetic"]}
            continue
        if case.pixel_sha256() != item["pixel_sha256"]:
            out[name] = {"ok": False, "mismatches": ["generated pixels differ from the golden file's pixel_sha256"]}
            continue
        path = workdir / f"{name}.png"
        path.write_bytes(case.file_bytes())
        status, record, wall = run(path)
        result = golden.compare_case(item["expected"], record)
        out[name] = {
            "ok": not result["mismatches"],
            "exit_status": status,
            "max_prob_dev": result["max_prob_dev"],
            "dice": result["dice"],
            "mismatches": result["mismatches"],
            "wall_ms": round(wall, 1),
            "pipeline_ms": pipeline_ms(record),
        }
    dev = [c["max_prob_dev"] for c in out.values() if "max_prob_dev" in c]
    dice = [c["dice"] for c in out.values() if c.get("dice") is not None]
    tolerances = golden_doc.get("tolerances", {})
    return {
        "n_cases": len(out),
        "all_ok": all(c["ok"] for c in out.values()),
        "max_prob_dev": max(dev) if dev else None,
        "min_dice": min(dice) if dice else None,
        "tolerances": {"prob_atol": tolerances.get("prob_atol"), "min_dice": tolerances.get("min_dice")},
        "cases": out,
    }


def measure_latency(run: CliRunner, case: Case, workdir: Path, runs: int) -> dict:
    """First call, then ``runs`` more calls of the same command on one image; median and 95th percentile of both clocks.

    The first call is reported on its own because it pays for cold file caches; it is not part of the median.
    """
    path = workdir / f"latency_{case.name}.png"
    path.write_bytes(case.file_bytes())
    _, first_record, first_wall = run(path)
    walls, pipes = [], []
    for _ in range(runs):
        status, record, wall = run(path)
        if status != 0 or "error" in record:
            raise RuntimeError(f"latency run failed: {record.get('error')}")
        walls.append(wall)
        pipes.append(pipeline_ms(record) or 0.0)
    return {
        "case": case.name,
        "runs": runs,
        "first_call_wall_ms": round(first_wall, 1),
        "first_call_pipeline_ms": pipeline_ms(first_record),
        "wall_ms": {"median": round(statistics.median(walls), 1), "p95": round(percentile(walls, 95), 1)},
        "pipeline_ms": {"median": round(statistics.median(pipes), 1), "p95": round(percentile(pipes, 95), 1)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m btmri.contract.check", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--golden", type=Path, default=golden.GOLDEN_PATH, help="the golden file (default: tests/golden)"
    )
    parser.add_argument("--cli", default="btmri", help="command that starts the CLI (default: btmri on PATH)")
    parser.add_argument("--latency-runs", type=int, default=0, help="N timed calls after one first call (0 = skip)")
    parser.add_argument("--latency-case", default="head_blob", help="synthetic case used for the latency runs")
    args = parser.parse_args(argv)
    try:
        golden_doc = golden.load_golden(args.golden)
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": f"golden file unusable: {exc}"}))
        return 2
    run = subprocess_cli(args.cli.split())
    with tempfile.TemporaryDirectory(prefix="btmri-check-") as tmp:
        report = check_cases(golden_doc, run, Path(tmp))
        if args.latency_runs:
            case = next(c for c in CASES if c.name == args.latency_case)
            report["latency"] = measure_latency(run, case, Path(tmp), args.latency_runs)
    print(json.dumps(report, indent=2))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
