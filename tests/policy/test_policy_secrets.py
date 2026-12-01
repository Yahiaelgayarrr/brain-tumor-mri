"""Policy (c), secret scan: a credential anywhere in the history fails, and a scan that cannot run never passes.

These tests need Docker (the pinned gitleaks image; the first run pulls it). Without Docker they FAIL: a secret check
that silently does not run is worse than none.
"""

from __future__ import annotations

import os
import random
import shutil
import string
import subprocess

import pytest

SCRIPT = "policy_secrets.py"


def require_docker() -> None:
    try:
        subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.fail(f"Docker is required for the secret-scan test (policy c) and is not available: {exc}")


def fake_token() -> str:
    """Shaped like a GitHub personal access token, assembled at run time so that no source file contains one."""
    rng = random.Random(20261201)
    return "ghp" + "_" + "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(36))


def test_passes_on_a_repository_without_secrets(repo, run_policy):
    require_docker()
    repo.write("app.py", "x = 1\n")
    repo.commit()
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 0 and "1 commits scanned" in output and "0 finding(s)" in output


def test_fails_on_a_credential_that_was_later_deleted(repo, run_policy):
    require_docker()
    token = fake_token()
    repo.write("settings.py", f'GITHUB_TOKEN = "{token}"\n')
    added = repo.commit("add a credential")
    repo.git("rm", "-q", "settings.py")
    repo.commit("delete it again")
    code, output = run_policy(SCRIPT, "--root", str(repo.root))
    assert code == 1 and f"commit {added[:7]}: settings.py:1: rule github-pat (redacted)" in output
    assert token not in output and token[4:] not in output, "the finding must not print the secret"


def test_cannot_run_without_docker(repo, run_policy, tmp_path):
    repo.write("app.py", "x = 1\n")
    repo.commit()
    only_git = tmp_path / "bin"
    only_git.mkdir()
    (only_git / "git").symlink_to(shutil.which("git"))
    code, output = run_policy(SCRIPT, "--root", str(repo.root), env=os.environ | {"PATH": str(only_git)})
    assert code == 2 and "Docker is not installed" in output and "PASS" not in output


def test_cannot_run_on_a_shallow_clone(repo, run_policy, tmp_path):
    repo.write("a.txt", "1\n")
    repo.commit()
    repo.write("a.txt", "2\n")
    repo.commit()
    shallow = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth", "1", repo.root.as_uri(), str(shallow)], check=True)
    code, output = run_policy(SCRIPT, "--root", str(shallow))
    assert code == 2 and "shallow clone" in output
