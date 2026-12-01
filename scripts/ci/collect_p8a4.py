"""Write the P8a.4 numbers into ``reports/metrics/p8a_engineering.json`` under ``p8a4_*`` keys (D-017: no hand-typed
numbers).

Why: the model-contract numbers (cases, largest probability deviation, smallest Dice, job time) exist in the local
report (git-ignored) and in the CI artifact (expires). This copies both, with the run URL, next to the golden file's
own facts and the tier counts. Only read calls are made (``gh run view``, ``gh run download``); the downloaded files
are untrusted data: they go into a new temporary folder and are only parsed.

    python scripts/ci/collect_p8a4.py --ci-run ID --junit-full logs/p8a4_junit_full.xml

Like the other P8a collectors it replaces only its own keys, and it measures on a clean tree only.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path

import test_summary
from collect_p8a_ci import gh, seconds
from collect_test_tiers import OUT, collect_tiers, merge

from btmri.contract.golden import load_golden
from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import REPO_ROOT
from btmri.utils.run_meta import git_state

RUN_ID = "P8a-ENV-004"
REPO = "Yahiaelgayarrr/brain-tumor-mri"
RULESET_ID = 28506312
LOCAL_REPORT = REPO_ROOT / "reports" / "ci" / "contract_report.json"


def golden_facts() -> dict:
    """What the golden file records: generator version, torch of its generation, and per case the decision and the
    margins."""
    golden = load_golden()
    cases = {}
    for case in golden["cases"]:
        expected = case["expected"]
        if "error" in expected:
            cases[case["name"]] = {"error": expected["error"]["code"]}
            continue
        cases[case["name"]] = {
            "decision": expected["decision"]["label"],
            "p_tumor": expected["decision"]["p_tumor"],
            "margins": case["margins"],
            "mask_area_px": expected["segmentation"]["area_px"],
        }
    return {
        "generator_version": golden["generator_version"],
        "generated_with": golden["generated_with"],
        "min_margin": golden["min_margin"],
        "tolerances": golden["tolerances"],
        "cases": cases,
    }


def case_table() -> str:
    """Markdown table of the golden cases (decision, P(tumor), the four margins, type gap, mask), read from the file."""
    head = "| case | decision | P(tumor) | decision margin | rotation margin | uncertainty margin | rotation dP margin"
    rows = [head + " | type gap | mask (px) |", "|---|---|---|---|---|---|---|---|---|"]
    for case in load_golden()["cases"]:
        expected, m = case["expected"], case["margins"]
        if "error" in expected:
            rows.append(f"| {case['name']} | error `{expected['error']['code']}` | - | - | - | - | - | - | - |")
            continue
        rows.append(
            f"| {case['name']} | {expected['decision']['label']} | {expected['decision']['p_tumor']:.3f} "
            f"| {m['decision']:.3f} | {m['rotation_decisions']:.3f} | {m['uncertainty']:.3f} "
            f"| {m['rotation_delta_p']:.3f} | {m['type_gap']:.3f} | {expected['segmentation']['area_px']} |"
        )
    return "\n".join(rows)


def ruleset() -> dict:
    """The V2 ruleset as the API reports it (read-only GET)."""
    data = json.loads(gh("api", f"repos/{REPO}/rulesets/{RULESET_ID}"))
    return {
        "id": data["id"],
        "name": data["name"],
        "enforcement": data["enforcement"],
        "target_refs": data["conditions"]["ref_name"]["include"],
        "bypass_actors": data["bypass_actors"],
        "created_at": data["created_at"],
        "rules": {r["type"]: r.get("parameters") for r in data["rules"]},
    }


def ci_contract(run_id: str) -> dict:
    """The contract report of the CI run (artifact ``contract-report``) and the wall time of its ``model-contract``
    job."""
    run = json.loads(gh("run", "view", run_id, "--json", "jobs,url,headSha,conclusion,event"))
    if run["conclusion"] != "success":
        raise RuntimeError(f"run {run_id} is not green: {run['conclusion']}")
    job = next(j for j in run["jobs"] if j["name"] == "model-contract")
    with tempfile.TemporaryDirectory(prefix="btmri-contract-artifact-") as tmp:
        gh("run", "download", run_id, "--name", "contract-report", "--dir", tmp)
        report = json.loads((Path(tmp) / "contract_report.json").read_text())
        counts = test_summary.junit_counts(Path(tmp) / "junit-contract.xml")
    return {
        "url": run["url"],
        "head": run["headSha"][:7],
        "event": run["event"],
        "model_contract_job_s": seconds(job["startedAt"], job["completedAt"]),
        "report": report,
        "tests": counts,
        "job_wall_s": {
            j["name"]: seconds(j["startedAt"], j["completedAt"])
            for j in run["jobs"]
            if j["completedAt"] > j["startedAt"]
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", action="store_true", help="print the case table of the golden file and stop")
    parser.add_argument("--ci-run", help="run id of the green CI run of the final code")
    parser.add_argument("--junit-full", type=Path, help="JUnit file of the local full suite")
    args = parser.parse_args(argv)
    if args.table:
        print(case_table())
        return 0
    if not (args.ci_run and args.junit_full):
        parser.error("--ci-run and --junit-full are required (unless --table)")

    git_hash, dirty = git_state()  # before anything is written
    if dirty:
        raise RuntimeError("measured on a clean tree only")
    local = json.loads(LOCAL_REPORT.read_text())
    record = {
        "p8a4_contract_golden": golden_facts(),
        "p8a4_contract_local": local,
        "p8a4_contract_ci": ci_contract(args.ci_run),
        "p8a4_v2_ruleset": ruleset(),
        "p8a4_test_tiers": collect_tiers(),
        "p8a4_local_full_suite": test_summary.junit_counts(args.junit_full),
        "p8a4_measured": {"at": datetime.now().astimezone().isoformat(timespec="seconds")},
    }
    provenance = {"run_id": RUN_ID, "git_hash": git_hash, "git_dirty": dirty, "code_hash": compute_code_hash()}
    cfg = load_config(repo_path("configs/audit.yaml"))
    write_metrics_json(OUT, run_id=RUN_ID, phase="8a", task="ENV", cfg=cfg,
                       metrics=merge(OUT, record, provenance),
                       artifacts=[str(OUT.relative_to(REPO_ROOT))])  # fmt: skip
    ci = record["p8a4_contract_ci"]
    print("contract cases", local["n_cases"], "local max dev", local["max_prob_dev"], "min dice", local["min_dice"])
    print("CI", ci["url"], "max dev", ci["report"]["max_prob_dev"], "min dice", ci["report"]["min_dice"],
          "job s", ci["model_contract_job_s"])  # fmt: skip
    print("tiers", record["p8a4_test_tiers"]["per_tier"], "| local full", record["p8a4_local_full_suite"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
