"""Fixtures of the policy tests (D-022 item 3): made-up git repositories and a way to run a check as CI runs it.

Why: a check that cannot fail proves nothing, so every policy gets a small repository that it must reject. Nothing here
comes from the real dataset.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from btmri.utils.paths import REPO_ROOT

POLICY_DIR = REPO_ROOT / "scripts" / "ci" / "policy"
sys.path.insert(0, str(POLICY_DIR))

#: the developer's own git settings (signing, hooks, templates) must not reach the made-up repositories
GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "policy-test",
    "GIT_AUTHOR_EMAIL": "policy-test@example.invalid",
    "GIT_COMMITTER_NAME": "policy-test",
    "GIT_COMMITTER_EMAIL": "policy-test@example.invalid",
}


class TmpRepo:
    """A throw-away repository: write files, commit them, delete them again."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True)
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(self.root), *args], check=True, capture_output=True, text=True, env=os.environ | GIT_ENV
        )
        return done.stdout.strip()

    def write(self, name: str, content: str | bytes) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)

    def commit(self, message: str = "change") -> str:
        self.git("add", "-A", "-f")
        self.git("commit", "-q", "--allow-empty", "-m", message)
        return self.git("rev-parse", "--short", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> TmpRepo:
    return TmpRepo(tmp_path / "repo")


@pytest.fixture
def run_policy():
    """``(exit status, output)`` of one check run as a command; the output is printed, so ``pytest -rP`` shows it."""

    def run(script: str, *args: str, env: dict | None = None) -> tuple[int, str]:
        command = [sys.executable, str(POLICY_DIR / script), *args]
        done = subprocess.run(command, capture_output=True, text=True, env=env)
        output = done.stdout + done.stderr
        print(output)
        return done.returncode, output

    return run
