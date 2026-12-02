"""Write the P8a.6 numbers into ``reports/metrics/p8a_engineering.json`` under ``p8a6_*`` keys (no hand-typed numbers).

Why: the container CI numbers exist as run output (the artifacts of the pull-request run, the job list of the run, the
``make docker-ci`` files in ``reports/ci/``). This copies them, with the facts that live in committed files (action
pins, the Grype lock, the ignore file, the budget), into the one metrics file the documents cite. Like the other P8a
collectors it replaces only its own keys and measures on a clean tree only.

Values that exist only after the merge (the digest of a pushed image, the attestation, the release dry run, the first
Scorecard run) are **not** collected here; they are collected in the follow-up. Nothing is invented for them.

    python scripts/ci/collect_p8a6.py --junit-full logs/p8a6_junit_full.xml --ci-artifacts reports/ci/ci_run \
        --run docker=<id> --run public=<id> --run ci=<id> --pr <number>
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

import test_summary
import yaml
from collect_p8a5 import check_image_commit
from collect_test_tiers import OUT, collect_tiers, merge

from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import REPO_ROOT
from btmri.utils.run_meta import git_state

RUN_ID = "P8a-ENV-006"
REPO = "Yahiaelgayarrr/brain-tumor-mri"
CI_DIR = REPO_ROOT / "reports" / "ci"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
USES = re.compile(r"^\s*-?\s*uses:\s*(?P<action>[^@\s]+)@(?P<sha>[0-9a-f]{40})\s*#\s*(?P<version>v[\w.]+)", re.M)


def gh(*args: str) -> str:
    """Output of one read-only ``gh api`` / ``gh run`` call."""
    return subprocess.run(["gh", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout


def action_pins() -> list[dict]:
    """Every ``uses:`` of the four workflows: action, commit, version comment, release date, and where it is used."""
    found: dict[tuple, dict] = {}
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for m in USES.finditer(path.read_text(encoding="utf-8")):
            key = (m["action"], m["sha"], m["version"])
            found.setdefault(key, {"action": m["action"], "sha": m["sha"], "version": m["version"], "used_in": []})
            if path.name not in found[key]["used_in"]:
                found[key]["used_in"].append(path.name)
    pins = []
    for (action, sha, version), row in sorted(found.items()):
        repo = "/".join(action.split("/")[:2])
        release = json.loads(gh("api", f"repos/{repo}/releases/tags/{version}"))
        commit = json.loads(gh("api", f"repos/{repo}/commits/{sha}"))
        pins.append(
            {
                **row,
                "repo": repo,
                "release_published": release["published_at"],
                "release_age_days_when_pinned": None,  # filled below from the commit date of this branch
                "commit_exists": commit["sha"] == sha,
            }
        )
    first = run("git", "log", "-1", "--format=%cI", "--", ".github/workflows/docker.yml")
    for pin in pins:
        published = datetime.fromisoformat(pin["release_published"].replace("Z", "+00:00"))
        pin["release_age_days_when_pinned"] = (datetime.fromisoformat(first) - published).days
    return pins


def run(*command: str) -> str:
    return subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def grype_pin() -> dict:
    lock = dict(
        line.split("=", 1)
        for line in (REPO_ROOT / "scripts/docker/grype.lock").read_text().splitlines()
        if "=" in line and not line.startswith("#")
    )
    return {
        "version": lock["GRYPE_VERSION"],
        "released": lock["GRYPE_RELEASED"],
        "archive_sha256": lock["GRYPE_LINUX_AMD64_SHA256"],
        "checksums_file_sha256": lock["GRYPE_CHECKSUMS_FILE_SHA256"],
        "url": lock["GRYPE_URL"],
        "signature": "checksums file verified once at lock time with sigstore-python 4.6.0 (identity: anchore/grype "
        "release.yaml@refs/heads/main); grype.sh checks the archive sha256 on every run",
    }


def scan_numbers(summary: dict) -> dict:
    """The severity table of one scan, copied from ``grype_summary.json``."""
    return {
        "image": summary["image"],
        "image_id": summary.get("image_id"),
        "grype_version": summary["grype_version"],
        "db_built": summary["db_built"],
        "distro": summary["distro"],
        "n_findings": summary["n_findings"],
        "n_unique_ids": summary["n_unique_ids"],
        "counts": summary["counts"],
        "gate_passed": summary["gate"]["passed"],
        "gate_failing": summary["gate"]["failing"],
        "high_with_fix_not_ignored": summary["high_with_fix_not_ignored"],
        "ignored_matched": {e["id"]: len(e["matched"]) for e in summary["ignored"]},
    }


def ignore_entries() -> dict:
    doc = yaml.safe_load((REPO_ROOT / "configs/docker/grype-ignore.yaml").read_text())
    entries = doc["ignore"] or []
    return {
        "count": len(entries),
        "entries": [
            {
                k: (str(e[k]) if k == "expires" else " ".join(str(e[k]).split()))
                for k in ("id", "package", "version", "location", "expires", "reason")
            }
            for e in entries
        ],
    }


def image_numbers(smoke: dict) -> dict:
    budget = yaml.safe_load((REPO_ROOT / "configs" / "docker_budget.yaml").read_text())
    size = smoke["size"]
    return {
        "layer_sum_bytes": size["layer_sum_bytes"],
        "inspect_size_bytes": size["inspect_size_bytes"],
        "difference_bytes": size["inspect_size_bytes"] - size["layer_sum_bytes"],
        "budget_bytes": budget["budget_bytes"],
        "within_budget": size["layer_sum_bytes"] <= budget["budget_bytes"],
    }


def smoke_numbers(smoke: dict) -> dict:
    c = smoke["contract"]
    return {
        "git_sha": smoke["git_sha"],
        "cold_start": smoke["cold_start"],
        "latency_cpu": c["latency"],
        "golden": {k: c[k] for k in ("n_cases", "all_ok", "max_prob_dev", "min_dice", "tolerances")},
        "hardening": smoke["hardening"],
        "contents": smoke["contents"],
        "n_labels": len(smoke["labels"]),
    }


def job_table(run_id: str) -> dict:
    """Jobs of one workflow run: name, conclusion, start, end, seconds (all copied from the API; nothing estimated)."""
    data = json.loads(gh("api", f"repos/{REPO}/actions/runs/{run_id}/jobs?per_page=100"))
    run_info = json.loads(gh("api", f"repos/{REPO}/actions/runs/{run_id}"))
    jobs = []
    for job in data["jobs"]:
        started, ended = job.get("started_at"), job.get("completed_at")
        seconds = None
        if started and ended and job["conclusion"] != "skipped":
            seconds = (
                datetime.fromisoformat(ended.replace("Z", "+00:00"))
                - datetime.fromisoformat(started.replace("Z", "+00:00"))
            ).total_seconds()
        jobs.append(
            {
                "name": job["name"],
                "conclusion": job["conclusion"],
                "seconds": seconds,
                "steps": [
                    {"name": s["name"], "conclusion": s["conclusion"]}
                    for s in job.get("steps", [])
                    if s["conclusion"] not in ("success", "skipped")
                ],
            }
        )
    return {
        "run_id": int(run_id),
        "workflow": run_info["name"],
        "event": run_info["event"],
        "head_sha": run_info["head_sha"],
        "conclusion": run_info["conclusion"],
        "jobs": jobs,
        "runner_minutes_total": round(sum(j["seconds"] or 0 for j in jobs) / 60, 1),
    }


def code_scanning(pr: str) -> dict:
    """Alerts that code scanning holds for the pull request (read-only API), grouped by tool."""
    alerts = json.loads(
        gh("api", f"repos/{REPO}/code-scanning/alerts?ref=refs/pull/{pr}/merge&per_page=100&state=open")
    )
    rows = [
        {
            "tool": a["tool"]["name"],
            "rule": a["rule"]["id"],
            "severity": a["rule"].get("security_severity_level") or a["rule"].get("severity"),
            "path": a["most_recent_instance"]["location"].get("path"),
            "line": a["most_recent_instance"]["location"].get("start_line"),
            "state": a["state"],
        }
        for a in alerts
    ]
    return {"pr": int(pr), "open_alerts": len(rows), "alerts": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--junit-full", type=Path, required=True, help="JUnit file of the local full suite")
    parser.add_argument("--ci-artifacts", type=Path, required=True, help="the downloaded container-reports artifact")
    parser.add_argument(
        "--run", action="append", default=[], metavar="NAME=ID", help="docker=, public=, ci= workflow run ids"
    )
    parser.add_argument("--pr", required=True, help="pull request number (code-scanning alerts)")
    args = parser.parse_args(argv)

    git_hash, dirty = git_state()  # before anything is written
    if dirty:
        raise RuntimeError("measured on a clean tree only")
    runs = dict(item.split("=", 1) for item in args.run)
    ci_smoke = json.loads((args.ci_artifacts / "docker_smoke.json").read_text())
    ci_scan = json.loads((args.ci_artifacts / "grype_summary.json").read_text())
    local_smoke = json.loads((CI_DIR / "docker_smoke.json").read_text())
    check_image_commit(local_smoke["git_sha"])  # the local numbers describe the image that HEAD would build
    local_scan = json.loads((CI_DIR / "grype_summary.json").read_text())
    record = {
        "p8a6_actions": {"pins": action_pins()},
        "p8a6_grype": grype_pin(),
        "p8a6_ignore_file": ignore_entries(),
        "p8a6_scan_ci": scan_numbers(ci_scan),
        "p8a6_scan_local": scan_numbers(local_scan),
        "p8a6_image_ci": image_numbers(ci_smoke),
        "p8a6_image_local": image_numbers(local_smoke),
        "p8a6_smoke_ci": smoke_numbers(ci_smoke),
        "p8a6_smoke_local": smoke_numbers(local_smoke),
        "p8a6_runs": {name: job_table(rid) for name, rid in sorted(runs.items())},
        "p8a6_code_scanning": code_scanning(args.pr),
        "p8a6_not_collected_before_merge": {
            "items": [
                "digest and tags of the pushed image",
                "attestation (gh attestation verify)",
                "release.yml dry run",
                "first OpenSSF Scorecard run (not run on pull requests)",
            ]
        },
        "p8a6_test_tiers": collect_tiers(),
        "p8a6_local_full_suite": test_summary.junit_counts(args.junit_full),
        "p8a6_measured": {"at": datetime.now().astimezone().isoformat(timespec="seconds")},
    }
    provenance = {"run_id": RUN_ID, "git_hash": git_hash, "git_dirty": dirty, "code_hash": compute_code_hash()}
    cfg = load_config(repo_path("configs/audit.yaml"))
    write_metrics_json(
        OUT,
        run_id=RUN_ID,
        phase="8a",
        task="ENV",
        cfg=cfg,
        metrics=merge(OUT, record, provenance),
        artifacts=[str(OUT.relative_to(REPO_ROOT))],
    )
    for key in ("p8a6_image_ci", "p8a6_image_local"):
        print(key, record[key])
    print("scan ci", record["p8a6_scan_ci"]["counts"])
    print("scan local", record["p8a6_scan_local"]["counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
