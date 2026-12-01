"""Write the P8a.1 test-tier numbers into ``reports/metrics/p8a_engineering.json`` (D-017: no hand-typed numbers).

Why a merge: every P8a task adds its own keys to this one file. A task replaces only its keys, and each key carries the run,
time and code state that produced it, because the file-level fields describe the last writer only.

Counts come from a real pytest collection; run results are read from the JUnit XML files of the runs themselves::

    python scripts/ci/collect_test_tiers.py --before <full.xml> --after <full.xml> --cleanroom <unit.xml> \
        --cleanroom-note "how the clean room was isolated" --cleanroom-package <path of btmri there>
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import METRICS, REPO_ROOT

OUT = METRICS / "p8a_engineering.json"
RUN_ID = "P8a-ENV-001"
TIERS = ("unit", "models", "data", "gpu")


class _Tiers:
    """pytest plugin: the tier markers of every collected item, after tests/conftest.py added ``unit``."""

    def __init__(self) -> None:
        self.per_item: list[tuple[str, ...]] = []

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, items: list) -> None:
        self.per_item = [tuple(t for t in TIERS if item.get_closest_marker(t)) for item in items]


def summarize_tiers(per_item: list[tuple[str, ...]]) -> dict:
    """``per_tier`` counts a test once in each of its tiers; ``by_combination`` counts it exactly once."""
    combos = collections.Counter("+".join(t) for t in per_item)
    return {
        "total": len(per_item),
        "per_tier": {t: sum(t in item for item in per_item) for t in TIERS},
        "by_combination": dict(sorted(combos.items())),
    }


def collect_tiers() -> dict:
    plugin = _Tiers()
    with contextlib.redirect_stdout(io.StringIO()) as output:
        code = pytest.main(
            ["--collect-only", "-q", "-p", "no:cacheprovider", str(REPO_ROOT / "tests")], plugins=[plugin]
        )
    if code != 0:
        raise RuntimeError(f"pytest collection failed (exit {code}):\n{output.getvalue()[-2000:]}")
    return summarize_tiers(plugin.per_item)


def junit_summary(path: Path) -> dict:
    """Totals of one pytest run from its ``--junitxml`` file."""
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    counts = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    reasons = collections.Counter(node.get("message", "") for node in suite.iter("skipped"))
    return {
        **counts,
        "passed": counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"],
        "wall_s": float(suite.get("time", 0)),
        "timestamp": suite.get("timestamp"),
        "skip_reasons": dict(reasons),
    }


def merge(path: Path, updates: dict, provenance: dict) -> dict:
    """The ``metrics`` block of ``path`` with ``updates`` put in and the other keys left exactly as they were."""
    old = json.loads(path.read_text(encoding="utf-8"))["metrics"] if path.is_file() else {}
    return {**old, **{key: {**value, "provenance": provenance} for key, value in updates.items()}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", type=Path, required=True, help="JUnit XML of the full suite before the change")
    parser.add_argument("--after", type=Path, required=True, help="JUnit XML of the full suite after the change")
    parser.add_argument("--cleanroom", type=Path, required=True, help="JUnit XML of the unit tier in the clean room")
    parser.add_argument("--cleanroom-note", required=True)
    parser.add_argument("--cleanroom-package", required=True, help="btmri.__file__ as printed inside the clean room")
    args = parser.parse_args(argv)

    updates = {
        "test_tiers": collect_tiers(),
        "full_suite": {"before": junit_summary(args.before), "after": junit_summary(args.after)},
        "clean_room_unit": {
            **junit_summary(args.cleanroom),
            "isolation": args.cleanroom_note,
            "btmri_file": args.cleanroom_package,
            "device": "cpu (CUDA hidden)",
        },
    }
    cfg = load_config(repo_path("configs/audit.yaml"))
    from btmri.utils.code_hash import compute_code_hash
    from btmri.utils.run_meta import git_state

    git_hash, dirty = git_state()
    provenance = {"run_id": RUN_ID, "git_hash": git_hash, "git_dirty": dirty, "code_hash": compute_code_hash()}
    write_metrics_json(
        OUT,
        run_id=RUN_ID,
        phase="8a",
        task="ENV",
        cfg=cfg,
        metrics=merge(OUT, updates, provenance),
        artifacts=[str(OUT.relative_to(REPO_ROOT))],
    )
    print(json.dumps(updates["test_tiers"], indent=2))
    for name, run in (
        ("before", updates["full_suite"]["before"]),
        ("after", updates["full_suite"]["after"]),
        ("clean room unit", updates["clean_room_unit"]),
    ):
        print(
            f"{name}: {run['passed']}/{run['tests']} passed, {run['failures']} failed, {run['errors']} errors, "
            f"{run['skipped']} skipped, {run['wall_s']:.1f} s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
