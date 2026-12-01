"""Auto-incremented run IDs ``P<phase>-<CLS|PLN|BAS|SEG>-NNN`` (CLAUDE.md §7).

An ID is "used" if it appears in a model folder, a report file name or docs/03_EXPERIMENTS.md (models/ is git-ignored and may be
cleaned, the registry stays). The model folder is created with ``exist_ok=False``, which reserves the ID.
"""

from __future__ import annotations

import re
from pathlib import Path

RUN_KINDS = ("CLS", "PLN", "BAS", "SEG")


def used_numbers(
    kind: str, models_dir: Path, report_dirs: list[Path], experiments_md: Path, phase: int = 3
) -> set[int]:
    """Every NNN already taken for this kind."""
    pat = re.compile(rf"P{phase}-{kind}-(\d{{3}})")
    names = [p.name for d in [models_dir, *report_dirs] if d.exists() for p in d.iterdir()]
    if experiments_md.exists():
        names.append(experiments_md.read_text())
    return {int(m) for text in names for m in pat.findall(text)}


def phase_of(run_id: str, default: int) -> int:
    """Phase number written in a run ID (``P7-CLS-001`` -> 7): a re-run in a later phase must not be recorded as the old one."""
    m = re.match(r"P(\d)-", run_id)
    return int(m.group(1)) if m else default


def claim_repro_id(run_id: str, kind: str, models_dir: Path) -> str:
    """A fixed P7 ID for the from-scratch retraining. Only P7 IDs are accepted, so a released run folder cannot be written."""
    if not re.fullmatch(rf"P7-{kind}-\d{{3}}", run_id):
        raise ValueError(f"a fixed run id must be P7-{kind}-NNN, got {run_id!r}")
    (models_dir / run_id).mkdir(parents=True, exist_ok=True)
    return run_id


def reserve_run_id(kind: str, models_dir: Path, report_dirs: list[Path], experiments_md: Path, phase: int = 3) -> str:
    """Next free ID, with its model folder created."""
    if kind not in RUN_KINDS:
        raise ValueError(f"run kind must be one of {RUN_KINDS}")
    n = max(used_numbers(kind, models_dir, report_dirs, experiments_md, phase), default=0) + 1
    run_id = f"P{phase}-{kind}-{n:03d}"
    (models_dir / run_id).mkdir(parents=True, exist_ok=False)
    return run_id
