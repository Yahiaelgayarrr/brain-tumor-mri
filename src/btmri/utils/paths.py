"""Repo-root-relative paths (no hard-coded absolute paths, CLAUDE.md §4)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_ENV = "BTMRI_ROOT"


def find_repo_root() -> Path:
    """``$BTMRI_ROOT`` if set, else the checkout this file sits in (``src/btmri/utils/paths.py``, three levels up).

    Why the override exists: the container installs ``btmri`` as a normal (non-editable) package into a virtual
    environment, so this file lives in ``site-packages`` and three levels up is no longer the folder that holds
    ``configs/`` and ``reports/``. The image sets ``BTMRI_ROOT=/app``. Unset, the result is exactly what it was before
    (every checkout and ``.venv`` run).
    """
    override = os.environ.get(ROOT_ENV, "").strip()
    return Path(override).resolve() if override else Path(__file__).resolve().parents[3]


REPO_ROOT: Path = find_repo_root()

CONFIGS = REPO_ROOT / "configs"
DATA = REPO_ROOT / "data"
DATA_RAW = DATA / "raw"
DATA_PROCESSED = DATA / "processed"
SRC = REPO_ROOT / "src" / "btmri"
NOTEBOOKS = REPO_ROOT / "notebooks"
MODELS = REPO_ROOT / "models"
REPORTS = REPO_ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS = REPORTS / "metrics"
ENV_REPORTS = REPORTS / "env"
APP = REPO_ROOT / "app"
TESTS = REPO_ROOT / "tests"
LOGS = REPO_ROOT / "logs"
DOCS = REPO_ROOT / "docs"
PHASE_DOCS = DOCS / "phases"
