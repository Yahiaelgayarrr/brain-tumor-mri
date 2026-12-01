"""Write the P8a.5 numbers into ``reports/metrics/p8a_engineering.json`` under ``p8a5_*`` keys (no hand-typed numbers).

Why: the container numbers (image size, cold start, latency, golden agreement, hardening facts, build times) exist as
the output files of the local runs (``reports/ci/``, git-ignored). This copies them, with the facts that live in
committed files (base image digests, requirement counts, the budget), into the one metrics file the documents cite.

    python scripts/ci/collect_p8a5.py --junit-full logs/p8a5_junit_full.xml

Inputs written by the make targets: ``reports/ci/docker_smoke.json`` (docker-smoke), ``docker_build_times.jsonl``
(scripts/docker/build.sh with BUILD_LABEL), ``docker_negative_weights.txt`` (docker-negative), ``docker_compose.json``
(docker-compose-check), ``docker_check.txt`` (docker-check). Like the other P8a collectors it replaces only its own
keys and measures on a clean tree only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

import gen_ci_requirements as gen
import test_summary
import yaml
from collect_test_tiers import OUT, collect_tiers, merge

from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import REPO_ROOT
from btmri.utils.run_meta import git_state

RUN_ID = "P8a-ENV-005"
REPO = "Yahiaelgayarrr/brain-tumor-mri"
CI_DIR = REPO_ROOT / "reports" / "ci"
BASELINE_COMMIT = "eeeddd5"  # main after P8a.4 (PR #2): the requirements before the setuptools change
FROM_LINE = re.compile(r"^FROM\s+(\S+?)(?::(\S+?))?@(sha256:[0-9a-f]{64})\s+AS\s+(\S+)", re.M)


def run(*command: str) -> str:
    return subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def base_images() -> dict:
    """The ``FROM`` lines of the Dockerfile that name an external image: stage, image, tag and digest."""
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    rows = [
        {"stage": m[4], "image": m[1], "tag": m[2], "digest": m[3]} for m in FROM_LINE.finditer(text)
    ]  # the 'FROM base AS builder' lines carry no digest and are not images
    uv = next(r for r in rows if r["image"].endswith("astral-sh/uv"))
    return {"images": rows, "uv_version": uv["tag"]}


def apt_packages() -> dict:
    """Every ``apt-get install`` / ``apt install`` in the Dockerfile (expected: none)."""
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines() if re.search(r"\bapt(-get)?\s+install\b", ln)]
    return {"install_lines": lines, "count": len(lines)}


def setuptools_change() -> dict:
    """Version before (the baseline commit) and after, and the open Dependabot alerts (read-only GET)."""
    before_text = run("git", "show", f"{BASELINE_COMMIT}:requirements/ci-cpu.txt")
    before = gen.parse_blocks(before_text)["setuptools"].version
    after = gen.parse_blocks((REPO_ROOT / "requirements" / "ci-cpu.txt").read_text())["setuptools"].version
    alerts = json.loads(run("gh", "api", f"repos/{REPO}/dependabot/alerts?state=open&per_page=100"))
    advisories = sorted(
        {
            (
                a["security_advisory"]["ghsa_id"],
                a["security_advisory"]["cve_id"],
                a["security_vulnerability"]["vulnerable_version_range"],
                a["security_vulnerability"]["first_patched_version"]["identifier"],
                a["security_advisory"]["severity"],
            )
            for a in alerts
            if a["dependency"]["package"]["name"] == "setuptools"
        },
        key=lambda t: t[0],
    )
    return {
        "before": before,
        "after": after,
        "alert_numbers_open_when_measured": sorted(a["number"] for a in alerts),
        "advisories": [
            {
                "ghsa": g,
                "cve": c,
                "vulnerable": v,
                "first_patched": f,
                "severity": s,
                "fixed_by_after": tuple(map(int, after.split("."))) >= tuple(map(int, f.split("."))),
            }
            for g, c, v, f, s in advisories
        ],
    }


def requirement_counts() -> dict:
    ci = gen.parse_blocks((gen.OUTPUT).read_text())
    runtime = gen.parse_blocks(gen.RUNTIME_OUTPUT.read_text())
    spec = yaml.safe_load(gen.RUNTIME_SPEC.read_text())
    return {
        "ci_cpu_packages": len(ci),
        "runtime_packages": len(runtime),
        "roots": [r["name"] for r in spec["roots"]],
        "overrides": [o["name"] for o in spec["overrides"]],
        "not_shipped": sorted(ci.keys() - runtime.keys()),
        "identical_pins_and_hashes": all(runtime[n] == ci[n] for n in runtime),
    }


#: Files a build reads (the Dockerfile COPY lines); a change to one of them after the image commit means another image.
IMAGE_INPUTS = re.compile(
    r"^(Dockerfile|\.dockerignore|pyproject\.toml|LICENSE|NOTICE|src/|app/"
    r"|requirements/(ci-cpu|runtime-cpu|runtime-overrides)\.txt"
    r"|scripts/download_models\.py|scripts/docker/slice_requirements\.py|scripts/ci/gen_ci_requirements\.py"
    r"|configs/[^/]+\.yaml|reports/metrics/(?!p8a_engineering\.json))"
)


def check_image_commit(image_sha: str) -> None:
    """The image was built and smoke-tested from ``image_sha``.

    Later commits may change documents, tests and host-only scripts; a change to anything the build reads means the
    numbers describe another image.
    """
    changed = run("git", "diff", "--name-only", image_sha, "HEAD").splitlines()
    inputs = [f for f in changed if IMAGE_INPUTS.match(f)]
    if inputs:
        raise RuntimeError(f"files the image is built from changed since the image commit {image_sha[:7]}: {inputs}")


def read_json(name: str) -> dict:
    path = CI_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run the make target that writes it first")
    return json.loads(path.read_text())


def build_times() -> list[dict]:
    path = CI_DIR / "docker_build_times.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def negative_check() -> dict:
    text = (CI_DIR / "docker_negative_weights.txt").read_text()
    line = next((ln for ln in text.splitlines() if "does not match its sha256" in ln), None)
    return {
        "error_line": line,
        "result_line": text.strip().splitlines()[-1],
        "passed": "negative weights check: OK" in text,
    }


def docker_versions() -> dict:
    return {
        "docker": run("docker", "version", "--format", "{{.Server.Version}}"),
        "buildx": run("docker", "buildx", "version").split()[1],
        "compose": run("docker", "compose", "version", "--short"),
    }


def container_numbers(smoke: dict) -> dict:
    """The smoke test's own JSON, reduced to what the documents quote (values are copied, not computed)."""
    contract = smoke["contract"]
    return {
        "image": smoke["image"],
        "git_sha": smoke["git_sha"],
        "flags": smoke["flags"],
        "cold_start": smoke["cold_start"],
        "hardening": smoke["hardening"],
        "apptest": smoke["apptest"],
        "contents": smoke["contents"],
        "golden": {
            "n_cases": contract["n_cases"],
            "all_ok": contract["all_ok"],
            "max_prob_dev": contract["max_prob_dev"],
            "min_dice": contract["min_dice"],
            "tolerances": contract["tolerances"],
            "cases": {
                n: {k: c.get(k) for k in ("ok", "max_prob_dev", "dice", "wall_ms", "pipeline_ms")}
                for n, c in contract["cases"].items()
            },
        },
        "latency_cpu": contract["latency"],
        "labels": smoke["labels"],
        "about_build": {
            k: smoke["about"][k]
            for k in ("package_version", "git_sha", "release_tag", "hf_repo", "hf_revision", "torch")
        },
    }


def image_numbers(smoke: dict) -> dict:
    budget = yaml.safe_load((REPO_ROOT / "configs" / "docker_budget.yaml").read_text())
    size = smoke["size"]
    return {
        "layer_sum_bytes": size["layer_sum_bytes"],
        "inspect_size_bytes": size["inspect_size_bytes"],
        "n_layers_with_content": size["n_layers_with_content"],
        "biggest_layers": size["biggest_layers"],
        "budget": budget,
        "within_budget": size["layer_sum_bytes"] <= budget["budget_bytes"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--junit-full", type=Path, required=True, help="JUnit file of the local full suite")
    args = parser.parse_args(argv)

    git_hash, dirty = git_state()  # before anything is written
    if dirty:
        raise RuntimeError("measured on a clean tree only")
    smoke = read_json("docker_smoke.json")
    check_image_commit(smoke["git_sha"])
    record = {
        "p8a5_base_images": base_images(),
        "p8a5_apt": apt_packages(),
        "p8a5_setuptools": setuptools_change(),
        "p8a5_requirements": requirement_counts(),
        "p8a5_image": image_numbers(smoke),
        "p8a5_container": container_numbers(smoke),
        "p8a5_build_times": {"runs": build_times()},
        "p8a5_negative_weights_check": negative_check(),
        "p8a5_compose": read_json("docker_compose.json"),
        "p8a5_docker": docker_versions(),
        "p8a5_buildkit_check": {"result": (CI_DIR / "docker_check.txt").read_text().strip().splitlines()[-1]},
        "p8a5_test_tiers": collect_tiers(),
        "p8a5_local_full_suite": test_summary.junit_counts(args.junit_full),
        "p8a5_measured": {"at": datetime.now().astimezone().isoformat(timespec="seconds")},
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
    image, cont = record["p8a5_image"], record["p8a5_container"]
    print(
        "image",
        image["layer_sum_bytes"],
        "bytes, budget",
        image["budget"]["budget_bytes"],
        "within",
        image["within_budget"],
    )
    print("cold start", cont["cold_start"], "| latency", cont["latency_cpu"])
    print(
        "golden",
        cont["golden"]["n_cases"],
        "cases, max dev",
        cont["golden"]["max_prob_dev"],
        "min dice",
        cont["golden"]["min_dice"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
