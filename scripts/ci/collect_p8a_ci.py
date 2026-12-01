"""Write the CI evidence of P8a.3 into ``reports/metrics/p8a_engineering.json`` (D-017: no hand-typed numbers).

Why: job times, test counts, the failed runs and the repository settings live on GitHub, where logs expire. This copies
them into the record with the run URLs. Only read calls are made (``gh run view``, ``gh run list``, ``gh api`` GET); no
setting is changed and no token is read or printed. Downloaded CI reports are untrusted data: they go into a new
temporary folder and are only parsed.

    python scripts/ci/collect_p8a_ci.py --first-green ID --code-green ID --junit-full logs/p8a3_junit_full.xml

Like the other P8a collectors it replaces only its own key.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import test_summary
from collect_test_tiers import OUT, merge

from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import REPO_ROOT
from btmri.utils.run_meta import git_state

RUN_ID = "P8a-ENV-003"
REPO = "Yahiaelgayarrr/brain-tumor-mri"
CPU_LINE = re.compile(r"torch \S+\+cpu \(cuda \w+\), torchvision \S+, \d+ pins")
LOG_LINES = {
    "cpu_env": CPU_LINE,
    "cpu_env_check": re.compile(r"CPU environment check: \w+"),
    "torchvision_smoke": re.compile(r"torchvision nms OK: .*"),
    "zizmor": re.compile(r"No findings to report.*?!|\d+ findings.*"),
    "actionlint": re.compile(r"actionlint: \d+ errors"),
    "pytest": re.compile(r"\d+ passed, \d+ deselected(?:, \d+ \w+)* in [\d.]+s"),
    "secrets_scan": re.compile(r"\d+ commits scanned \(\d+ reachable\), \d+ finding\(s\)"),
}


def gh(*args: str) -> str:
    done = subprocess.run(["gh", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    return done.stdout


def api(path: str):
    return json.loads(gh("api", f"repos/{REPO}{path}"))


def seconds(start: str, end: str) -> float:
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def run_record(run_id: str) -> dict:
    """Wall time of every job and of the run, the run URL and the lines that show what was checked."""
    run = json.loads(gh("run", "view", run_id, "--json", "jobs,url,headSha,conclusion,event,createdAt,updatedAt"))
    if run["conclusion"] != "success":
        raise RuntimeError(f"run {run_id} is not green: {run['conclusion']}")
    jobs = {j["name"]: seconds(j["startedAt"], j["completedAt"]) for j in run["jobs"]}
    log = re.sub(r"\x1b\[[0-9;]*m", "", gh("run", "view", run_id, "--log"))
    lines = {}
    for key, pattern in LOG_LINES.items():
        found = sorted({m.group(0) for m in pattern.finditer(log)})
        if not found:
            raise RuntimeError(f"run {run_id}: no line for {key} in the log")
        lines[key] = found
    return {
        "url": run["url"],
        "head": run["headSha"][:7],
        "event": run["event"],
        "conclusion": run["conclusion"],
        "job_wall_s": jobs,
        "total_wall_s": seconds(min(j["startedAt"] for j in run["jobs"]), max(j["completedAt"] for j in run["jobs"])),
        "sum_job_s": sum(jobs.values()),
        "minutes_per_run": sum(math.ceil(s / 60) for s in jobs.values()),
        "log_lines": lines,
    }


def ci_reports(run_id: str) -> dict:
    """Counts and coverage from the uploaded JUnit and coverage files of one run."""
    with tempfile.TemporaryDirectory(prefix="btmri-ci-artifact-") as tmp:
        gh("run", "download", run_id, "--name", "unit-test-reports", "--dir", tmp)
        counts = test_summary.junit_counts(Path(tmp) / "junit-unit.xml")
        coverage = test_summary.line_coverage(Path(tmp) / "coverage.xml")
    return {**counts, "line_coverage_percent": round(coverage, 1)}


def failed_runs() -> list[dict]:
    """Every completed run of any workflow that did not succeed, oldest first."""
    fields = "databaseId,workflowName,displayTitle,conclusion,event,headBranch,url,createdAt"
    runs = json.loads(gh("run", "list", "--limit", "200", "--json", fields))
    bad = [r for r in runs if r["conclusion"] not in ("success", "", "skipped")]
    return sorted(bad, key=lambda r: r["createdAt"])


def settings() -> dict:
    """The V2 items as the API reports them."""
    repo = api("")
    alerts = subprocess.run(["gh", "api", f"repos/{REPO}/vulnerability-alerts"], capture_output=True).returncode == 0
    return {
        "visibility": repo["visibility"],
        "security_and_analysis": repo["security_and_analysis"],
        "private_vulnerability_reporting": api("/private-vulnerability-reporting"),
        "actions_workflow_permissions": api("/actions/permissions/workflow"),
        "dependabot_alerts_enabled": alerts,
        "rulesets": [r["name"] for r in api("/rulesets")],
        "main_protected": api("/branches/main")["protected"],
        "security_md_tracked": (REPO_ROOT / "SECURITY.md").is_file(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-green", required=True, help="run id of the first green CI run")
    parser.add_argument("--code-green", required=True, help="run id of the green CI run of the final code")
    parser.add_argument("--junit-full", type=Path, required=True, help="JUnit file of the local full suite")
    args = parser.parse_args(argv)

    git_hash, dirty = git_state()  # before anything is written
    if dirty:
        raise RuntimeError("measured on a clean tree only")
    full = test_summary.junit_counts(args.junit_full)
    record = {
        "head": git_hash,
        "first_green_run": run_record(args.first_green),
        "code_green_run": run_record(args.code_green),
        "code_green_unit_reports": ci_reports(args.code_green),
        "local_full_suite": full,
        "failed_runs": failed_runs(),
        "pull_requests": json.loads(gh("pr", "list", "--state", "all", "--json", "number,title,state,url")),
        "v2_settings": settings(),
        "settings_read_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    provenance = {"run_id": RUN_ID, "git_hash": git_hash, "git_dirty": dirty, "code_hash": compute_code_hash()}
    cfg = load_config(repo_path("configs/audit.yaml"))
    write_metrics_json(OUT, run_id=RUN_ID, phase="8a", task="ENV", cfg=cfg,
                       metrics=merge(OUT, {"p8a3_ci": record}, provenance),
                       artifacts=[str(OUT.relative_to(REPO_ROOT))])  # fmt: skip
    for name in ("first_green_run", "code_green_run"):
        print(name, record[name]["url"], record[name]["job_wall_s"], "minutes", record[name]["minutes_per_run"])
    print("unit reports", record["code_green_unit_reports"], "| local full", full)
    print("failed runs", [(r["databaseId"], r["workflowName"]) for r in record["failed_runs"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
