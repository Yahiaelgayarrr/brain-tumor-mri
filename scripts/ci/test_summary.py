"""Markdown table of one pytest run for the job summary of CI (Brief C3): counts, coverage and duration.

Why: a reviewer should see what ran without opening the log. Everything is read from the two files pytest wrote; a file
that is not there is an error, so a run that produced no report cannot look like a clean one.

Run: ``python scripts/ci/test_summary.py reports/ci/junit-unit.xml reports/ci/coverage.xml >> "$GITHUB_STEP_SUMMARY"``
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def junit_counts(path: Path) -> dict:
    """Totals over every ``testsuite`` element of a JUnit file."""
    suites = list(ET.parse(path).getroot().iter("testsuite"))
    total = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    failed = total["failures"] + total["errors"]
    return {
        "passed": total["tests"] - failed - total["skipped"],
        "failed": failed,
        "skipped": total["skipped"],
        "duration_s": sum(float(s.get("time", 0)) for s in suites),
    }


def line_coverage(path: Path) -> float:
    """Line coverage in percent from a Cobertura XML file."""
    return 100.0 * float(ET.parse(path).getroot().attrib["line-rate"])


def table(junit: Path, coverage: Path) -> str:
    counts = junit_counts(junit)
    return (
        "### Unit tests\n\n"
        "| passed | failed | skipped | line coverage of btmri | duration (s) |\n"
        "|---|---|---|---|---|\n"
        f"| {counts['passed']} | {counts['failed']} | {counts['skipped']} | {line_coverage(coverage):.1f}% "
        f"| {counts['duration_s']:.1f} |\n"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("junit", type=Path)
    parser.add_argument("coverage", type=Path)
    args = parser.parse_args(argv)
    print(table(args.junit, args.coverage), end="")


if __name__ == "__main__":
    main()
