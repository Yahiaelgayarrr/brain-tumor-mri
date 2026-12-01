"""Run records: the JSON structure every reported number must come from (CLAUDE.md §7)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import torch

from btmri.utils.paths import REPO_ROOT

REQUIRED_FIELDS = (
    "run_id",
    "phase",
    "task",
    "timestamp",
    "git_hash",
    "git_dirty",
    "config",
    "seed",
    "data_manifest_hash",
    "split",
    "metrics",
    "artifacts",
    "env",
)


CODE_PATHS = ("src", "configs", "tests", "Makefile", "pyproject.toml", "requirements.txt", "requirements-torch.txt")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_state() -> tuple[str | None, bool]:
    """Return (short commit hash or None, dirty flag). Why: ties a number to the exact code.

    ``dirty`` looks only at the code the numbers come from (the ``code_hash`` domain: src/, configs/, tests/, Makefile, pyproject and
    requirements files). Regenerated outputs (reports/, docs/) are not code: otherwise every step of a rebuild chain would see the
    outputs of the steps before it and the flag would be true for all but the first one (P2.7).
    """
    h = _git("rev-parse", "--short", "HEAD")
    status = _git("status", "--porcelain", "--", *CODE_PATHS)
    return h, bool(status)


def env_info() -> dict[str, Any]:
    """Python / torch / CUDA / GPU versions."""
    cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
    }


def build_run_record(
    run_id: str,
    phase: int | str,
    task: str,
    config: dict,
    seed: int,
    metrics: dict,
    artifacts: list[str] | dict,
    split: str | None = None,
) -> dict:
    """Build the record required by CLAUDE.md §7.

    ``data_manifest_hash`` is None until the dataset manifest exists (P1).
    """
    h, dirty = git_state()
    return {
        "run_id": run_id,
        "phase": phase,
        "task": task,
        "timestamp": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(timespec="seconds"),
        "git_hash": h,
        "git_dirty": dirty,
        "config": config,
        "seed": seed,
        "data_manifest_hash": None,
        "split": split,
        "metrics": metrics,
        "artifacts": artifacts,
        "env": env_info(),
    }


def save_run_record(record: dict, path: str | Path) -> Path:
    """Write the record as indented JSON (overwrites only its own output)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str, ensure_ascii=False) + "\n")
    return path
