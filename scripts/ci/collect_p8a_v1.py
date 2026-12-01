"""Write the V1 pre-publication gate (A27) into ``reports/metrics/p8a_engineering.json`` (D-017: no hand-typed numbers).

Why it runs the scans itself: the gate must describe the commit that would be published, so the full-history secret and
hygiene scans are run here on a clean tree. Items (c) to (f) are judgements recorded in the phase log; their status is
passed on the command line and the verdict follows from all six. No e-mail address is written: the record is public.

    python scripts/ci/collect_p8a_v1.py --c NEEDS-YAHIA --d PASS --e PASS --f PASS

Like the other P8a collectors it replaces only its own key.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from collect_p8a_policy import run_checks
from collect_test_tiers import OUT, merge

from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import REPO_ROOT
from btmri.utils.run_meta import git_state

RUN_ID = "P8a-REP-001"
STATUSES = ("PASS", "FAIL", "NEEDS-YAHIA")
NOREPLY = ("@users.noreply.github.com", "noreply@github.com", "noreply@anthropic.com")


def git(*args: str, data: str | None = None) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, input=data, capture_output=True, text=True, check=True).stdout


def largest_blobs(n: int = 10) -> list[dict]:
    """The n largest blobs reachable from any ref, with the oldest commit that touches each."""
    paths = dict(
        line.partition(" ")[::2] for line in git("rev-list", "--objects", "--all").splitlines() if line.strip()
    )
    info = git("cat-file", "--batch-check", data="\n".join(paths) + "\n").splitlines()
    blobs = sorted(((int(s), h) for h, t, s in (ln.split() for ln in info) if t == "blob"), reverse=True)[:n]
    rows = []
    for size, sha in blobs:
        first = git("log", "--all", "--reverse", "--format=%h", f"--find-object={sha}").splitlines()[0]
        rows.append({"bytes": size, "path": paths[sha], "first_commit": first})
    return rows


def identity_summary() -> dict:
    """Author and committer entries over all refs, counted by e-mail kind only."""
    emails = git("log", "--all", "--format=%ae%n%ce").split()
    kinds = Counter("noreply" if e.endswith(NOREPLY) else "personal" for e in emails)
    return {
        "commits": len(emails) // 2,
        "distinct_addresses": len(set(emails)),
        "entries_noreply": kinds["noreply"],
        "entries_personal": kinds["personal"],
    }


def verdict(items: dict[str, str]) -> str:
    """PASS only when all six items pass; otherwise the open items are named."""
    open_items = [k for k, v in items.items() if v != "PASS"]
    return "PASS" if not open_items else f"BLOCKED: {', '.join(open_items)}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for item in "cdef":
        parser.add_argument(f"--{item}", choices=STATUSES, required=True)
    args = parser.parse_args(argv)

    git_hash, dirty = git_state()  # before anything is written
    if dirty:
        raise RuntimeError("the gate is measured on a clean tree only")
    with tempfile.TemporaryDirectory(prefix="btmri-v1-") as tmp:
        checks = run_checks(Path(tmp))
    items = {
        "a": "PASS" if checks["secrets"]["pass"] else "FAIL",
        "b": "PASS" if checks["hygiene_history"]["pass"] else "FAIL",
        **{k: getattr(args, k) for k in "cdef"},
    }
    gate = {
        "head": git_hash,
        "items": items,
        "verdict": verdict(items),
        "secrets_scan": checks["secrets"],
        "history_scan": checks["hygiene_history"],
        "largest_blobs": largest_blobs(),
        "commit_identities": identity_summary(),
    }
    provenance = {"run_id": RUN_ID, "git_hash": git_hash, "git_dirty": dirty, "code_hash": compute_code_hash()}
    cfg = load_config(repo_path("configs/audit.yaml"))
    write_metrics_json(OUT, run_id=RUN_ID, phase="8a", task="REP", cfg=cfg,
                       metrics=merge(OUT, {"v1_gate": gate}, provenance),
                       artifacts=[str(OUT.relative_to(REPO_ROOT))])  # fmt: skip
    print(f"V1: {gate['verdict']} | items {items} | head {git_hash}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
