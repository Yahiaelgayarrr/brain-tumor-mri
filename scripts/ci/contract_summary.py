"""Markdown table of the model-contract run for the CI job summary (Brief C5).

Why: the reviewer should see the largest probability deviation, the smallest Dice, how many cases ran and whether the
weights matched their sha256, without opening the log. Everything is read from the two files the run wrote (JUnit XML
and ``reports/ci/contract_report.json``); a missing file is an error, so a run without a report cannot look clean.

Run: ``python scripts/ci/contract_summary.py reports/ci/junit-contract.xml reports/ci/contract_report.json >>
"$GITHUB_STEP_SUMMARY"``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_summary import junit_counts  # noqa: E402


def table(junit: Path, report: Path) -> str:
    counts = junit_counts(junit)
    data = json.loads(report.read_text())
    tol = data["tolerances"]
    dice = "n/a" if data["min_dice"] is None else f"{data['min_dice']:.4f}"
    ok = {True: "yes", False: "NO", None: "not checked"}[data["weights_sha256_ok"]]
    return (
        "### Model contract (CPU, fp32, synthetic inputs)\n\n"
        "| passed | failed | skipped | cases | max probability deviation | min Dice | weights sha256 OK "
        "| duration (s) |\n"
        "|---|---|---|---|---|---|---|---|\n"
        f"| {counts['passed']} | {counts['failed']} | {counts['skipped']} | {data['n_cases']} "
        f"| {data['max_prob_dev']:.2e} (atol {tol['prob_atol']}) | {dice} (>= {tol['min_dice']}) | {ok} "
        f"| {counts['duration_s']:.1f} |\n"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("junit", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    print(table(args.junit, args.report), end="")


if __name__ == "__main__":
    main()
