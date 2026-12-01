"""Repo-root-relative paths (no hard-coded absolute paths, CLAUDE.md §4)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[3]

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
