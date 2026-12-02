"""P8a.7: one ``p8a7_summary`` block in ``p8a_engineering.json`` that the engineering documents are rendered from.

Why: the phase's numbers are spread over six tasks and several runs. This puts the current ones in one place, each
either measured now (test collection, JUnit and coverage files) or copied from a report or a key that something else
wrote (named in ``sources``). Earlier keys are left untouched. Run after ``make ci``, the K12 comparison and the full
local suite; the local container figures are those of the last ``make docker-ci`` run::

    python scripts/ci/collect_p8a7_summary.py --junit-full logs/p8a/p8a7_junit_full.xml
"""

from __future__ import annotations

import argparse
import json
import tomllib
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import test_summary
import yaml
from collect_p8a6 import smoke_numbers
from collect_test_tiers import OUT, collect_tiers, merge

from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import METRICS, REPO_ROOT
from btmri.utils.run_meta import git_state

RUN_ID = "P8a-REP-005"
CI_DIR = REPO_ROOT / "reports" / "ci"
SEVERITIES = ("Critical", "High", "Medium", "Low", "Negligible", "Unknown")


def coverage(path: Path) -> dict:
    root = ET.parse(path).getroot()
    return {
        "scope": "btmri, unit tier (local, this task)",
        "lines_covered": int(root.attrib["lines-covered"]),
        "lines_valid": int(root.attrib["lines-valid"]),
        "line_percent": round(test_summary.line_coverage(path), 1),
    }


def scan_short(summary: dict) -> dict:
    counts = summary["counts"]
    total = {k: sum(counts[s][k] for s in SEVERITIES) for k in ("found", "fix_available", "ignored")}
    gate = summary["gate"]["passed"] if "gate" in summary else summary["gate_passed"]
    return {
        "db_built": summary["db_built"],
        "gate_passed": gate,
        **{f"n_{k}": v for k, v in total.items()},
        "critical_found": counts["Critical"]["found"],
        "critical_ignored": counts["Critical"]["ignored"],
        "high_found": counts["High"]["found"],
        "high_with_fix": counts["High"]["fix_available"],
    }


def container(smoke: dict) -> dict:
    """Size, start time, latency and golden agreement of one smoke run (``smoke_numbers`` shape)."""
    return {
        "layer_sum_bytes": smoke["layer_sum_bytes"],
        "layer_sum_gb": round(smoke["layer_sum_bytes"] / 1e9, 2),
        "git_sha": smoke["git_sha"],
        "first_health_answer_s": smoke["cold_start"]["first_health_answer_s"],
        "docker_healthy_s": smoke["cold_start"]["docker_healthy_s"],
        "latency_wall_median_ms": smoke["latency_cpu"]["wall_ms"]["median"],
        "latency_wall_p95_ms": smoke["latency_cpu"]["wall_ms"]["p95"],
        "latency_pipeline_median_ms": smoke["latency_cpu"]["pipeline_ms"]["median"],
        "latency_runs": smoke["latency_cpu"]["runs"],
        "golden_n_cases": smoke["golden"]["n_cases"],
        "golden_all_ok": smoke["golden"]["all_ok"],
        "golden_max_prob_dev": smoke["golden"]["max_prob_dev"],
        "golden_min_dice": smoke["golden"]["min_dice"],
    }


def job_seconds(runs: dict) -> dict:
    return {
        name: {job["name"]: job["seconds"] for job in table["jobs"] if job["seconds"] is not None}
        for name, table in runs.items()
        if isinstance(table, dict) and "jobs" in table
    }


def minutes(runs: dict) -> dict:
    per = {n: t["runner_minutes_total"] for n, t in runs.items() if isinstance(t, dict) and "jobs" in t}
    return {**per, "total": round(sum(per.values()), 1)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--junit-full", type=Path, required=True, help="JUnit file of the local full suite")
    args = parser.parse_args(argv)
    git_hash, dirty = git_state()  # recorded as it is: the documents rendered from this block may still be uncommitted
    metrics = json.loads(OUT.read_text())["metrics"]
    smoke = json.loads((CI_DIR / "docker_smoke.json").read_text())
    local = {**smoke_numbers(smoke), "layer_sum_bytes": smoke["size"]["layer_sum_bytes"]}
    budget = yaml.safe_load((REPO_ROOT / "configs" / "docker_budget.yaml").read_text())["budget_bytes"]
    ci_main = metrics["p8a7_main_image"]
    contract = json.loads((CI_DIR / "contract_report.json").read_text())
    k11 = json.loads((METRICS / "p8a_k11_parity.json").read_text())["metrics"]
    k12 = json.loads((METRICS / "p8a_k12_container_cpu.json").read_text())["metrics"]
    stats = k12["container_vs_gpu_reference"]
    version = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["version"]
    summary = {
        "version": version,
        "test_tiers": collect_tiers(),
        "full_suite_local": test_summary.junit_counts(args.junit_full),
        "coverage": coverage(CI_DIR / "coverage.xml"),
        "ci_job_seconds_main": job_seconds(metrics["p8a7_main_runs"]),
        "runner_minutes_pull_request": minutes(metrics["p8a6_runs"]),
        "runner_minutes_main": minutes(metrics["p8a7_main_runs"]),
        "image_budget_bytes": budget,
        "image_budget_gb": round(budget / 1e9, 2),
        "container_local": container(local),
        "container_ci_main": container(ci_main),
        "contract_local": {k: contract[k] for k in ("n_cases", "max_prob_dev", "min_dice")},
        "contract_ci_pull_request": {
            k: metrics["p8a4_contract_ci"]["report"][k] for k in ("n_cases", "max_prob_dev", "min_dice")
        },
        "scan_local": scan_short(json.loads((CI_DIR / "grype_summary.json").read_text())),
        "scan_ci_main": scan_short(ci_main["scan"]),
        "k11": {k: k11[k] for k in ("n_comparisons", "n_exact", "n_differences", "max_abs_diff", "pass")},
        "k12": {
            "n": stats["n"],
            "n_decision_agree": stats["n_decision_agree"],
            "n_decision_differ": stats["n"] - stats["n_decision_agree"],
            "n_argmax_agree": stats["n_argmax_agree"],
            "n_tumor_vs_no_tumor_flips": stats["n_tumor_vs_no_tumor_flips"],
            "max_abs_dp": stats["max_abs_dp"],
            "documented_n_decision_agree": k12["documented_p6_cpu_fp32"]["n_decision_agree"],
            "difference_in_max_abs_dp": k12["difference_in_max_abs_dp"],
            "counts_match_documented": k12["counts_match_documented"],
        },
        "sources": {
            "ci_job_seconds_main, runner_minutes_main": "p8a7_main_runs",
            "runner_minutes_pull_request": "p8a6_runs",
            "container_ci_main, scan_ci_main": "p8a7_main_image",
            "contract_ci_pull_request": "p8a4_contract_ci",
            "image_budget_bytes": "configs/docker_budget.yaml",
            "k11": "reports/metrics/p8a_k11_parity.json",
            "k12": "reports/metrics/p8a_k12_container_cpu.json",
            "contract_local, coverage": "reports/ci/ of this task (make ci)",
            "container_local, scan_local": "reports/ci/ as left by the P8a.6 docker run of btmri:local "
            "(container_local.git_sha); NOT rebuilt or re-measured on the laptop in P8a.7",
        },
        "measured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    provenance = {"run_id": RUN_ID, "git_hash": git_hash, "git_dirty": dirty, "code_hash": compute_code_hash()}
    write_metrics_json(
        OUT,
        run_id=RUN_ID,
        phase="8a",
        task="REP",
        cfg=load_config(repo_path("configs/audit.yaml")),
        metrics=merge(OUT, {"p8a7_summary": summary}, provenance),
        artifacts=[str(OUT.relative_to(REPO_ROOT))],
    )
    print(json.dumps({k: summary[k] for k in ("test_tiers", "full_suite_local", "coverage")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
