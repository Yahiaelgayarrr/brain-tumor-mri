"""P8a.7: the evidence that only exists after the merge, written to ``p8a_engineering.json`` under ``p8a7_*``.

Why: the pushed image, its attestation, the first main-branch runs and the code-scanning alerts live on GitHub and
in the registry. This reads them (read-only calls only: no login, no push, nothing dismissed, no setting touched)
so that no
digest, count or score in the documents is typed by hand. The SBOM and the provenance take minutes to download, so they
are passed in as files::

    docker buildx imagetools inspect IMAGE@DIGEST --format '{{ json .SBOM }}'       > logs/p8a/evidence/sbom.json
    docker buildx imagetools inspect IMAGE@DIGEST --format '{{ json .Provenance }}' > logs/p8a/evidence/prov.json
    gh run download <docker run> -n container-reports -D logs/p8a/evidence/mainrun
    python scripts/ci/collect_p8a7_evidence.py --digest sha256:... --evidence logs/p8a/evidence \
        --run docker=<id> --run public=<id> --run ci=<id>

The provenance of a public image holds the GitHub event payload, addresses included: only named fields are copied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

import yaml
from collect_p8a6 import REPO, gh, job_table, scan_numbers, smoke_numbers
from collect_test_tiers import OUT, merge

from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import REPO_ROOT
from btmri.utils.run_meta import git_state

RUN_ID = "P8a-REP-003"
IMAGE = "ghcr.io/yahiaelgayarrr/brain-tumor-mri"
RUN_URL = f"https://github.com/{REPO}/actions/runs/"
SCORE = re.compile(r"score is (-?\d+)")

# One proposal per alert rule. Proposals only: nothing is dismissed or changed by this task.
TRIAGE = {
    "py/clear-text-storage-sensitive-data": (
        "accept (false positive)",
        "The 'private data' source is the variable `cvv` in src/btmri/audit/probes_p2_docs.py "
        "(cross-validation values), which the name heuristic reads as a card security code. The sink writes "
        "balanced-accuracy numbers to a Markdown audit document. Option: rename the variable in a later task, or "
        "dismiss as false positive.",
    ),
    "BranchProtectionID": (
        "accept with reason",
        "One-person project: nobody else can approve, so required approvals, code-owner review and last-push approval "
        "would block every merge. The ruleset already requires a pull request and the `all-green` check.",
    ),
    "SecurityPolicyID": (
        "fix now (small)",
        "SECURITY.md exists but Scorecard finds no linked content. Add the link to GitHub private vulnerability "
        "reporting to SECURITY.md.",
    ),
    "SASTID": (
        "accept, resolves with time",
        "CodeQL started with P8a.6; older commits among the last 30 were never analysed.",
    ),
    "FuzzingID": ("accept with reason", "Research demo with a narrow image input; fuzzing is out of scope for P8a."),
    "MaintainedID": ("accept, resolves with time", "The repository is younger than 90 days."),
    "CodeReviewID": ("accept with reason", "One-person project: there is no second reviewer to approve a change."),
    "CIIBestPracticesID": ("later", "The OpenSSF Best Practices badge needs a manual questionnaire."),
}


def run(*command: str) -> str:
    return subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout


def inspect_raw(reference: str) -> tuple[dict, str]:
    """The raw manifest of ``reference`` and the sha256 digest of those bytes."""
    raw = subprocess.run(
        ["docker", "buildx", "imagetools", "inspect", reference, "--raw"], capture_output=True, check=True
    ).stdout
    return json.loads(raw), "sha256:" + hashlib.sha256(raw).hexdigest()


def index_facts(index: dict) -> dict:
    """Platform manifests and attestation manifests of an OCI image index."""
    platforms, attestations = [], []
    for m in index["manifests"]:
        notes = m.get("annotations", {})
        if notes.get("vnd.docker.reference.type") == "attestation-manifest":
            attestations.append({"digest": m["digest"], "describes": notes["vnd.docker.reference.digest"]})
        else:
            platforms.append(
                {"platform": f"{m['platform']['os']}/{m['platform']['architecture']}", "digest": m["digest"]}
            )
    return {"platforms": platforms, "attestation_manifests": attestations}


def published_image(digest: str) -> dict:
    tags = {}
    for tag in ("edge", "sha-9af7212"):
        _, tags[tag] = inspect_raw(f"{IMAGE}:{tag}")
    index, index_digest = inspect_raw(f"{IMAGE}@{digest}")
    if index_digest != digest or set(tags.values()) != {digest}:
        raise RuntimeError(f"the tags {tags} do not all point at {digest}")
    facts = index_facts(index)
    manifest, _ = inspect_raw(f"{IMAGE}@{facts['platforms'][0]['digest']}")
    return {
        "image": IMAGE,
        "index_digest": digest,
        "tags": sorted(tags),
        **facts,
        "compressed_layer_bytes": sum(layer["size"] for layer in manifest["layers"]),
        "n_layers": len(manifest["layers"]),
    }


def attestation(digest: str) -> dict:
    """``gh attestation verify`` of the pushed digest (a non-zero exit raises); signer facts copied from its JSON."""
    out = run("gh", "attestation", "verify", f"oci://{IMAGE}@{digest}", "-R", REPO, "--format", "json")
    found = json.loads(out)
    rows = []
    for item in found:
        result = item["verificationResult"]
        cert = result["signature"]["certificate"]
        subject = result["statement"]["subject"][0]["digest"]["sha256"]
        if "sha256:" + subject != digest:
            raise RuntimeError("the attestation describes another digest")
        rows.append(
            {
                "predicate_type": result["statement"]["predicateType"],
                "signer": cert["subjectAlternativeName"],
                "issuer": cert["issuer"],
                "source_ref": cert["sourceRepositoryRef"],
                "source_commit": cert["sourceRepositoryDigest"],
                "runner": cert["runnerEnvironment"],
                "run": cert["runInvocationURI"],
                "log_time": result["verifiedTimestamps"][0]["timestamp"],
            }
        )
    return {
        "verified": True,
        "n_attestations": len(rows),
        "attestations": rows,
        "gh_version": run("gh", "--version").split()[2],
        "command": f"gh attestation verify oci://{IMAGE}@<digest> -R {REPO}",
    }


def sbom_and_provenance(sbom_file: Path, provenance_file: Path) -> dict:
    sbom = json.loads(sbom_file.read_text())["SPDX"]
    slsa = json.loads(provenance_file.read_text())["SLSA"]
    definition = slsa["buildDefinition"]
    args = definition["externalParameters"]["request"]["args"]
    internal = definition["internalParameters"]
    return {
        "sbom_format": sbom["spdxVersion"],
        "sbom_n_packages": len(sbom["packages"]),
        "sbom_tools": [c for c in sbom["creationInfo"]["creators"] if c.startswith("Tool:")],
        "provenance_build_type": definition["buildType"],
        "provenance_mode_max": "llbDefinition" in internal.get("buildConfig", {}),
        "build_args": {k.removeprefix("build-arg:"): v for k, v in args.items() if k.startswith("build-arg:")},
        "version_label": args.get("label:org.opencontainers.image.version"),
        "builder": slsa["runDetails"]["builder"]["id"],
        "holds_github_event_payload": "github_event_payload" in internal,
    }


def alerts() -> dict:
    """Every open or closed alert of code scanning on the default branch, with the score Scorecard wrote."""
    found = json.loads(gh("api", f"repos/{REPO}/code-scanning/alerts?per_page=100"))
    rows = []
    for a in sorted(found, key=lambda x: x["number"]):
        rule = a["rule"]["id"]
        message = a["most_recent_instance"]["message"]["text"]
        score = SCORE.search(message) if a["tool"]["name"] == "Scorecard" else None
        proposal, reason = TRIAGE.get(rule, ("NOT TRIAGED", ""))
        location = a["most_recent_instance"]["location"]
        rows.append(
            {
                "number": a["number"],
                "tool": a["tool"]["name"],
                "check": a["rule"].get("name") or rule,
                "rule": rule,
                "score": int(score[1]) if score else None,
                "severity": a["rule"].get("security_severity_level") or a["rule"].get("severity"),
                "state": a["state"],
                "path": location.get("path") if a["tool"]["name"] == "CodeQL" else None,
                "line": location.get("start_line") if a["tool"]["name"] == "CodeQL" else None,
                "proposal": proposal,
                "reason": reason,
            }
        )
    analyses = json.loads(gh("api", f"repos/{REPO}/code-scanning/analyses?ref=refs/heads/main&per_page=30"))
    latest: dict[str, dict] = {}
    for item in analyses:  # newest first
        latest.setdefault(
            item["category"],
            {k: item[k] for k in ("results_count", "rules_count", "commit_sha", "created_at")}
            | {"tool": item["tool"]["name"], "tool_version": item["tool"]["version"]},
        )
    return {
        "alerts": rows,
        "n_open": sum(r["state"] == "open" for r in rows),
        "n_open_by_tool": {
            tool: sum(r["state"] == "open" and r["tool"] == tool for r in rows) for tool in ("CodeQL", "Scorecard")
        },
        "n_dismissed": sum(r["state"] == "dismissed" for r in rows),
        "latest_analyses": latest,
        "dependabot_open_alerts": len(json.loads(gh("api", f"repos/{REPO}/dependabot/alerts?state=open&per_page=100"))),
    }


def main_runs(runs: dict[str, str]) -> dict:
    out = {}
    for name, run_id in sorted(runs.items()):
        table = job_table(run_id)
        for job in table["jobs"]:
            job.pop("steps")
        out[name] = {**table, "url": RUN_URL + run_id}
    first = json.loads(
        gh(
            "run",
            "list",
            "--workflow",
            "public-only.yml",
            "--branch",
            "main",
            "--limit",
            "100",
            "--json",
            "databaseId,createdAt,event",
        )
    )
    oldest = min(first, key=lambda r: r["createdAt"])
    out["first_scorecard_run"] = {
        "run_id": oldest["databaseId"],
        "created_at": oldest["createdAt"],
        "event": oldest["event"],
        "url": RUN_URL + str(oldest["databaseId"]),
    }
    release = json.loads(gh("run", "list", "--workflow", "release.yml", "--limit", "20", "--json", "databaseId"))
    out["release_workflow_runs"] = len(release)
    return out


def main_image(reports: Path) -> dict:
    smoke = json.loads((reports / "docker_smoke.json").read_text())
    scan = json.loads((reports / "grype_summary.json").read_text())
    budget = yaml.safe_load((REPO_ROOT / "configs" / "docker_budget.yaml").read_text())["budget_bytes"]
    size = smoke["size"]
    return {
        **smoke_numbers(smoke),
        "layer_sum_bytes": size["layer_sum_bytes"],
        "inspect_size_bytes": size["inspect_size_bytes"],
        "budget_bytes": budget,
        "within_budget": size["layer_sum_bytes"] <= budget,
        "scan": {k: v for k, v in scan_numbers(scan).items() if k not in ("image", "image_id")},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--digest", required=True, help="index digest of the pushed image")
    parser.add_argument("--evidence", type=Path, required=True, help="folder with sbom.json, prov.json and mainrun/")
    parser.add_argument("--run", action="append", default=[], metavar="NAME=ID", help="docker=, public=, ci=")
    args = parser.parse_args(argv)

    git_hash, dirty = git_state()  # before anything is written
    if dirty:
        raise RuntimeError("collected on a clean tree only")
    runs = dict(item.split("=", 1) for item in args.run)
    record = {
        "p8a7_published_image": published_image(args.digest),
        "p8a7_attestation": attestation(args.digest),
        "p8a7_sbom_provenance": sbom_and_provenance(args.evidence / "sbom.json", args.evidence / "prov.json"),
        "p8a7_main_runs": main_runs(runs),
        "p8a7_main_image": main_image(args.evidence / "mainrun"),
        "p8a7_code_scanning": alerts(),
        "p8a7_collected": {"at": datetime.now().astimezone().isoformat(timespec="seconds")},
    }
    provenance = {"run_id": RUN_ID, "git_hash": git_hash, "git_dirty": dirty, "code_hash": compute_code_hash()}
    write_metrics_json(
        OUT,
        run_id=RUN_ID,
        phase="8a",
        task="REP",
        cfg=load_config(repo_path("configs/audit.yaml")),
        metrics=merge(OUT, record, provenance),
        artifacts=[str(OUT.relative_to(REPO_ROOT))],
    )
    for row in record["p8a7_code_scanning"]["alerts"]:
        print(row["number"], row["tool"], row["check"], row["score"], row["state"], row["proposal"])
    print("attestation verified:", record["p8a7_attestation"]["attestations"][0]["signer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
