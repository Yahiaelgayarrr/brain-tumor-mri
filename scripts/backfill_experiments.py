"""P7.6-fix1: add the missing rows to ``docs/03_EXPERIMENTS.md``.  ``python scripts/backfill_experiments.py``

Why: some audit and report runs wrote a metrics JSON but never got a registry row. Each row is built from the record itself
(run_id, timestamp, phase, task, file path, git_hash), so no metric value is typed or copied. Idempotent: only run IDs that
``check_docs`` still reports as missing are added.
"""

from __future__ import annotations

import json
import sys

from btmri.report.check_docs import missing_run_ids
from btmri.utils.paths import DOCS, METRICS, REPO_ROOT

NOTE = "backfilled in P7.6 — record existed, row was missing"


def records(run_id: str) -> list[tuple[str, dict]]:
    """(file name, record) for every metrics file whose own (top-level) run_id is ``run_id``."""
    found = [(p.name, json.loads(p.read_text())) for p in sorted(METRICS.glob("*.json"))]
    return [(name, rec) for name, rec in found if rec.get("run_id") == run_id]


def row(run_id: str, found: list[tuple[str, dict]]) -> str:
    first = found[0][1]
    paths = ", ".join(f"`reports/metrics/{name}`" for name, _ in found)
    config = f"phase {first['phase']}, task {first['task']}, git {first['git_hash']}, recorded {first['timestamp']}"
    return f"| {run_id} | {first['timestamp'][:10]} | — | {config} | — | — | — | {paths} | {NOTE} |"


def insert(text: str, phase: int, rows: list[str]) -> str:
    """Append ``rows`` after the last table line of the ``## P<phase>`` section."""
    lines = text.split("\n")
    start = next(i for i, ln in enumerate(lines) if ln.startswith(f"## P{phase} "))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    last = max(i for i in range(start, end) if lines[i].startswith("|"))
    return "\n".join(lines[: last + 1] + rows + lines[last + 1 :])


def main() -> int:
    path = DOCS / "03_EXPERIMENTS.md"
    ids = [item.split()[0] for item in missing_run_ids(REPO_ROOT)[0]]
    by_phase: dict[int, list[str]] = {}
    for run_id in ids:
        found = records(run_id)
        if not found:
            print(f"ERROR: no metrics file has run_id {run_id}", file=sys.stderr)
            return 1
        by_phase.setdefault(int(run_id[1]), []).append(row(run_id, found))
    text = path.read_text(encoding="utf-8")
    for phase, rows in by_phase.items():
        text = insert(text, phase, rows)
    path.write_text(text, encoding="utf-8")
    print(f"added {len(ids)} rows to {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
