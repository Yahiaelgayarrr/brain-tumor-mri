"""Policy (c): secret scan of the full git history with gitleaks (D-022 item 3c; Brief gate V1a).

Why: a token committed once stays in the history even after the file is deleted. gitleaks runs from its official image,
pinned by digest, so no binary is installed on the host and a moved tag cannot change what runs (D-022: CI is attack
surface). The container gets no network, a read-only copy of the repository and no capabilities.

Findings are always redacted and only rule, file, line and commit are printed. A scan that did not read any commit, or
that logged an error, is "cannot run", never a pass.

Run: ``python scripts/ci/policy/policy_secrets.py`` (``make secrets-scan``). Needs Docker.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import policy_common as common

NAME = "policy-secrets"
VERSION = "v8.30.1"
#: multi-platform index digest of ghcr.io/gitleaks/gitleaks:v8.30.1 (release of 2026-03-21)
IMAGE = "ghcr.io/gitleaks/gitleaks@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f"
LEAKS_EXIT = 3  # asked of gitleaks, so that "found a leak" differs from "gitleaks itself failed"
SCANNED = re.compile(r"\b(\d+) commits scanned")


def docker_command(root: Path) -> list[str]:
    return [
        "docker", "run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
        "--env", "HOME=/tmp",
        "--env", "GIT_CONFIG_COUNT=1", "--env", "GIT_CONFIG_KEY_0=safe.directory", "--env", "GIT_CONFIG_VALUE_0=/repo",
        "--volume", f"{root.resolve()}:/repo:ro",
        IMAGE,
        "git", "/repo", "--redact", "--no-banner", "--no-color", "--exit-code", str(LEAKS_EXIT),
        "--report-format", "json", "--report-path", "-",
    ]  # fmt: skip


def scan(root: Path) -> tuple[list[str], dict]:
    """``(one line per finding, summary)``; raises ``CheckError`` if the scan did not really happen."""
    if common.git_bytes(root, "rev-parse", "--is-shallow-repository").strip() != b"false":
        raise common.CheckError("shallow clone: the full history is needed (CI: checkout with fetch-depth: 0)")
    try:
        done = subprocess.run(docker_command(root), capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise common.CheckError("Docker is not installed; the secret scan needs it") from exc
    log = done.stderr
    scanned = SCANNED.search(log)
    if done.returncode not in (0, LEAKS_EXIT) or scanned is None or int(scanned[1]) == 0 or " ERR " in log:
        tail = "\n".join(log.strip().splitlines()[-5:])
        raise common.CheckError(f"the scan did not run (Docker exit {done.returncode}; is Docker running?):\n{tail}")
    try:
        findings = json.loads(done.stdout or "[]")
    except json.JSONDecodeError as exc:
        raise common.CheckError("gitleaks did not return a JSON report") from exc
    if bool(findings) != (done.returncode == LEAKS_EXIT):
        raise common.CheckError("gitleaks exit status and report disagree")
    problems = [
        f"commit {f.get('Commit', '')[:7]}: {f.get('File')}:{f.get('StartLine')}: rule {f.get('RuleID')} (redacted)"
        for f in findings
    ]
    summary = {
        "gitleaks_version": VERSION,
        "image": IMAGE,
        "commits_scanned": int(scanned[1]),
        "commits_reachable": int(common.git_bytes(root, "rev-list", "--all", "--count").strip()),
        "findings": len(findings),
        "findings_by_rule": {
            r: sum(f.get("RuleID") == r for f in findings) for r in {f.get("RuleID") for f in findings}
        },
        "custom_config": (root / ".gitleaks.toml").is_file(),
        "ignore_file": (root / ".gitleaksignore").is_file(),
    }
    return problems, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=common.REPO_ROOT)
    parser.add_argument("--json", type=Path, help="write a summary here")
    args = parser.parse_args(argv)
    try:
        violations, summary = scan(args.root)
    except (common.CheckError, OSError) as exc:
        return common.cannot_run(NAME, exc)
    print(
        f"{NAME}: gitleaks {VERSION}, {summary['commits_scanned']} commits scanned "
        f"({summary['commits_reachable']} reachable), {summary['findings']} finding(s)"
    )
    return common.finish(NAME, violations, summary, args.json)


if __name__ == "__main__":
    sys.exit(main())
