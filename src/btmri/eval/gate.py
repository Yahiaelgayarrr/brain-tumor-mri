"""The test-set gate (CLAUDE.md L5): a test set is scored only under ``--final``, once per (model run, split), and always logged.

The log row is **claimed before any test row is read** and filled in afterwards. So a crash half-way still leaves a visible
"INCOMPLETE/ABORTED" row, and that row blocks a silent second attempt (re-running needs the Director).
The log is the table under "## Test-set evaluation log" in docs/03_EXPERIMENTS.md; column 2 is the evaluated run, column 4 starts
with the split name.
"""

from __future__ import annotations

import fcntl
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, Sequence
from zoneinfo import ZoneInfo

HEADING = "## Test-set evaluation log"
TEST_SPLITS = ("internal_test", "official", "clean_t1", "clean_t2")
SPLITS = ("val", *TEST_SPLITS)
SPLIT_LABELS = {
    "internal_test": "internal_test (headline, D-018)",
    "official": "official — paper-comparable, leakage-affected: 56.6% near-duplicates",
    "clean_t1": "clean_t1 (sensitivity analysis)",
    "clean_t2": "clean_t2 (sensitivity analysis)",
}


class GateError(RuntimeError):
    """The request would break a leakage rule."""


def check_request(split: str, final: bool) -> None:
    """Static rules, applied before anything is opened."""
    if split not in SPLITS:
        raise GateError(f"unknown split {split!r}; allowed: {SPLITS}")
    if split != "val" and not final:
        raise GateError(f"split {split!r} is a test set: it needs --final (CLAUDE.md L5)")
    if split == "val" and final:
        raise GateError("--final is for test sets only; validation needs no gate and gets no row in the test-set log")


@contextmanager
def _locked_lines(log_path: Path) -> Iterator[list[str]]:
    """Read-modify-write of the log under an exclusive lock; the (mutated) list is written back."""
    if not log_path.is_file():
        raise GateError(f"test-set log not found: {log_path}")
    with log_path.open("r+", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        lines = fh.read().split("\n")
        before = list(lines)
        yield lines
        if lines != before:
            fh.seek(0)
            fh.write("\n".join(lines))
            fh.truncate()


def _section(lines: list[str]) -> tuple[int, int]:
    """[start, end) of the log section; refuse if it is missing (then nothing could be verified)."""
    start = next((i for i, ln in enumerate(lines) if ln.startswith(HEADING)), None)
    if start is None:
        raise GateError(f"heading {HEADING!r} not found in the test-set log file")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return start, end


def _pairs(lines: list[str]) -> list[tuple[str, str]]:
    start, end = _section(lines)
    out = []
    for ln in lines[start:end]:
        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) >= 4 and cells[3]:
                out.append((cells[1], cells[3].split()[0].replace("-", "_")))
    return out


def logged_pairs(log_path: Path) -> list[tuple[str, str]]:
    """(run, split) of every row in the log (the header rows are harmless extra entries)."""
    return _pairs(Path(log_path).read_text(encoding="utf-8").split("\n"))


def now() -> str:
    return datetime.now(ZoneInfo("Africa/Cairo")).strftime("%Y-%m-%d %H:%M")


def make_row(*cells: str) -> str:
    """One 7-column table row."""
    assert len(cells) == 7, "the test-set log has 7 columns"
    return "| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in cells) + " |"


def claim(log_path: Path, run_id: str, split: str, outputs: Sequence[Path] = ()) -> str:
    """Refuse if already evaluated, else append the provisional row and return it (the ticket for :func:`replace_row`)."""
    with _locked_lines(Path(log_path)) as lines:
        if (run_id, split) in _pairs(lines):
            raise GateError(
                f"{run_id} was already evaluated on {split} (see the test-set log); a re-run needs approval (L5)"
            )
        existing = [str(p) for p in outputs if Path(p).exists()]
        if existing:
            raise GateError(
                f"test outputs already exist for {run_id} on {split}: {existing}; refusing to overwrite (L5)"
            )
        ticket = make_row(
            now(),
            run_id,
            "—",
            SPLIT_LABELS[split],
            "INCOMPLETE: --final started; test rows may have been read; a re-run needs approval",
            "—",
            "—",
        )
        start, end = _section(lines)
        last = max(i for i in range(start, end) if lines[i].startswith("|"))
        lines.insert(last + 1, ticket)
    return ticket


def replace_row(log_path: Path, ticket: str, row: str) -> None:
    """Swap the provisional row for the final (or ABORTED) one: still exactly one row per (run, split)."""
    with _locked_lines(Path(log_path)) as lines:
        lines[lines.index(ticket)] = row
