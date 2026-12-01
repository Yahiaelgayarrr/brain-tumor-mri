"""Write the P8a.2 numbers into ``reports/metrics/p8a_engineering.json`` (D-017: no hand-typed numbers).

Why it runs the checks itself: a copied result can be stale. Every policy check, the drift check (without network) and
the claims check in a data-free clone are run here, on the committed tree, and their own summaries are stored. Only
the two test runs are read from files: the JUnit XML of the full suite and what ``make ci`` left in ``reports/ci/``::

    python -m pytest -q --junitxml=logs/p8a2_junit_full.xml && make ci
    python scripts/ci/collect_p8a_policy.py --full logs/p8a2_junit_full.xml --baseline-rev <commit before the task>

Like the P8a.1 collector it replaces only its own keys.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path

from collect_test_tiers import OUT, collect_tiers, junit_summary, merge

from btmri.report.check_docs import bad_statuses, check
from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import REPO_ROOT
from btmri.utils.run_meta import git_state

RUN_ID = "P8a-ENV-002"
CHECKS = {
    "l1_isolation": ["policy_l1.py"],
    "hygiene_head": ["policy_hygiene.py", "--head"],
    "claims": ["policy_claims.py"],
    "decision_refs": ["policy_decisions.py"],
    "hygiene_history": ["policy_hygiene.py", "--history"],
    "secrets": ["policy_secrets.py"],
}
NOQA = re.compile(r"#\s*noqa:\s*([A-Z]+\d+)")


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, **kwargs)


def at_revision(rev: str, path: str) -> str:
    done = run(["git", "show", f"{rev}:{path}"], cwd=REPO_ROOT, check=True)
    return done.stdout


def run_checks(folder: Path) -> dict:
    """Each policy check as ``make`` runs it, with its JSON summary."""
    results = {}
    for name, (script, *args) in CHECKS.items():
        out = folder / f"{name}.json"
        done = run([sys.executable, str(REPO_ROOT / "scripts/ci/policy" / script), *args, "--json", str(out)])
        if not out.is_file():
            raise RuntimeError(f"{name} did not run:\n{done.stdout}{done.stderr}")
        record = json.loads(out.read_text(encoding="utf-8"))
        record.pop("patterns", None)  # the definitions live in the script
        results[name] = {**record, "exit": done.returncode}
    return results


def claims_without_data(folder: Path) -> dict:
    """The claims check in a new clone with no data/, which is what a CI runner sees."""
    clone = folder / "clone"
    run(["git", "clone", "-q", str(REPO_ROOT), str(clone)], check=True)
    out = folder / "claims_clone.json"
    script = clone / "scripts/ci/policy/policy_claims.py"
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(clone / "src"), "HOME": str(folder), "LANG": "C.UTF-8"}
    done = run([sys.executable, str(script), "--root", str(clone), "--json", str(out)], env=env)
    if not out.is_file():
        raise RuntimeError(f"claims check did not run in the clone:\n{done.stdout}{done.stderr}")
    return {
        **json.loads(out.read_text(encoding="utf-8")),
        "exit": done.returncode,
        "data_dir": (clone / "data").exists(),
    }


def line_lengths(rev: str) -> dict:
    """Distribution of line length in the Python files of the commit before ruff, behind the choice of 120."""
    names = run(["git", "ls-tree", "-r", "--name-only", rev], cwd=REPO_ROOT, check=True).stdout.splitlines()
    lengths = sorted(len(ln) for n in names if n.endswith(".py") for ln in at_revision(rev, n).splitlines())
    n = len(lengths)
    return {
        "revision": rev,
        "lines": n,
        "p50": lengths[(n - 1) // 2],
        "p95": lengths[int(0.95 * (n - 1))],
        "over_100": sum(v > 100 for v in lengths),
        "over_120": sum(v > 120 for v in lengths),
    }


def ruff_facts(rev: str) -> dict:
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["ruff"]
    ruff = [sys.executable, "-m", "ruff"]
    long_lines = run([*ruff, "check", "--isolated", "--no-cache", "--select", "E501", "--line-length", "120",
                      "--output-format", "json", "src", "app", "scripts", "tests"], cwd=REPO_ROOT)  # fmt: skip
    found = json.loads(long_lines.stdout)
    files = run(["git", "ls-files", "-z", "*.py"], cwd=REPO_ROOT, check=True).stdout.split("\0")
    noqa: dict[str, int] = {}
    for name in filter(None, files):
        for code in NOQA.findall((REPO_ROOT / name).read_text(encoding="utf-8")):
            noqa[code] = noqa.get(code, 0) + 1
    return {
        "line_length": config["line-length"],
        "select": config["lint"]["select"],
        "check_exit": run([*ruff, "check", "--no-cache", "."], cwd=REPO_ROOT).returncode,
        "format_check_exit": run([*ruff, "format", "--no-cache", "--check", "."], cwd=REPO_ROOT).returncode,
        "per_file_ignore_entries": len(config["lint"]["per-file-ignores"]),
        "e501_findings_covered": len(found),
        "e501_files": len({f["filename"] for f in found}),
        "noqa_by_code": dict(sorted(noqa.items())),
        "line_lengths_before": line_lengths(rev),
    }


def tool_facts(rev: str) -> dict:
    def pins(text: str) -> dict[str, str]:
        return dict(ln.split("==") for ln in text.splitlines() if "==" in ln and not ln.startswith("#"))

    before = pins(at_revision(rev, "requirements/venv-freeze.txt"))
    now = pins((REPO_ROOT / "requirements/venv-freeze.txt").read_text(encoding="utf-8"))
    drift = run(["unshare", "-n", "--map-current-user", sys.executable, "scripts/ci/check_ci_requirements.py"],
                cwd=REPO_ROOT)  # fmt: skip
    return {
        "ruff": version("ruff"),
        "pytest_cov": version("pytest-cov"),
        "coverage": version("coverage"),
        "snapshot_added": sorted(f"{k}=={now[k]}" for k in now.keys() - before.keys()),
        "snapshot_removed_or_changed": sorted(k for k in before if now.get(k) != before[k]),
        "torch_pins": {k: now[k] for k in ("torch", "torchvision")},
        "drift_check_without_network": {"exit": drift.returncode, "output": drift.stdout.strip().splitlines()},
    }


def coverage_facts(path: Path) -> dict:
    root = ET.parse(path).getroot()
    return {
        "scope": "btmri, unit tier",
        "lines_covered": int(root.get("lines-covered")),
        "lines_valid": int(root.get("lines-valid")),
        "line_percent": round(100 * float(root.get("line-rate")), 2),
    }


def check_docs_facts(rev: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="btmri-rubric-") as tmp:
        (Path(tmp) / "docs").mkdir()
        (Path(tmp) / "docs/06_RUBRIC_MAP.md").write_text(at_revision(rev, "docs/06_RUBRIC_MAP.md"), encoding="utf-8")
        before = bad_statuses(Path(tmp))[0]
    now = check(REPO_ROOT, strict=True)
    return {
        "before": {"revision": rev, "rubric_statuses_failing": len(before)},
        "after": {"n_missing": now["n_missing"], "by_check": now["n_missing_by_check"], "pass": now["pass"]},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", type=Path, required=True, help="JUnit XML of the full suite")
    parser.add_argument("--unit", type=Path, default=REPO_ROOT / "reports/ci/junit-unit.xml")
    parser.add_argument("--coverage", type=Path, default=REPO_ROOT / "reports/ci/coverage.xml")
    parser.add_argument("--baseline-rev", required=True, help="the commit before this task")
    args = parser.parse_args(argv)

    git_hash, dirty = git_state()  # before anything is written
    with tempfile.TemporaryDirectory(prefix="btmri-p8a2-") as tmp:
        checks = run_checks(Path(tmp))
        clone = claims_without_data(Path(tmp))
    updates = {
        "p8a2_test_tiers": collect_tiers(),
        "p8a2_runs": {"full_suite": junit_summary(args.full), "unit_tier_make_ci": junit_summary(args.unit)},
        "p8a2_coverage": coverage_facts(args.coverage),
        "p8a2_policy": checks,
        "p8a2_claims_clean_clone": clone,
        "p8a2_check_docs": check_docs_facts(args.baseline_rev),
        "p8a2_ruff": ruff_facts(args.baseline_rev),
        "p8a2_tools": tool_facts(args.baseline_rev),
    }
    provenance = {"run_id": RUN_ID, "git_hash": git_hash, "git_dirty": dirty, "code_hash": compute_code_hash()}
    cfg = load_config(repo_path("configs/audit.yaml"))
    write_metrics_json(OUT, run_id=RUN_ID, phase="8a", task="ENV", cfg=cfg, metrics=merge(OUT, updates, provenance),
                       artifacts=[str(OUT.relative_to(REPO_ROOT))])  # fmt: skip
    print(json.dumps(updates["p8a2_test_tiers"]))
    for name, record in checks.items():
        print(f"{name}: {'PASS' if record['pass'] else 'FAIL'}")
    print(f"coverage {updates['p8a2_coverage']['line_percent']}% | git {git_hash}{' DIRTY' if dirty else ' clean'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
