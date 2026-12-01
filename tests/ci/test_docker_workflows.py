"""P8a.6 (Brief K7, K8, K10, C3): the container workflows keep their security properties.

zizmor and actionlint check the general rules in CI; these tests pin the properties specific to this repository,
so a later edit cannot undo them without a red test: every action by full commit SHA, no secrets, write
permissions only where they belong, the push and attest steps guarded, the path filter equal to what the
Dockerfile reads. Docker-free, network-free.
"""

from __future__ import annotations

import fnmatch
import re

import pytest
import yaml

from btmri.utils.paths import REPO_ROOT

WORKFLOWS = REPO_ROOT / ".github" / "workflows"
NAMES = ("ci.yml", "docker.yml", "release.yml", "public-only.yml")
SHA_USE = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")


def load(name: str) -> dict:
    doc = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    doc["on"] = doc.pop(True, doc.get("on"))  # PyYAML reads the key `on` as the boolean True
    return doc


def text(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


def steps(doc: dict):
    for job_id, job in doc["jobs"].items():
        for step in job.get("steps", []):
            yield job_id, step


@pytest.mark.parametrize("name", NAMES)
def test_every_action_is_pinned_to_a_full_commit_sha_with_a_version_comment(name):
    for line in text(name).splitlines():
        match = re.match(r"^\s*-?\s*uses:\s*(\S+)(.*)$", line)
        if not match or match[1].startswith("./"):
            continue
        assert SHA_USE.match(match[1]), f"{name}: {match[1]} is not pinned to a 40-hex commit"
        assert re.search(r"#\s*v\d+\.\d+(\.\d+)?", match[2]), f"{name}: {match[1]} has no version comment"


@pytest.mark.parametrize("name", NAMES)
def test_no_dangerous_trigger_no_secrets_default_token_read_only(name):
    doc, raw = load(name), text(name)
    assert not {"pull_request_target", "workflow_run"} & set(doc["on"]), name
    assert not re.search(r"\$\{\{\s*secrets\.", raw), f"{name} references a secret"
    assert "secrets: inherit" not in raw
    assert doc["permissions"] == {"contents": "read"}, name


@pytest.mark.parametrize("name", NAMES)
def test_every_job_has_a_timeout_and_every_checkout_drops_the_credentials(name):
    doc = load(name)
    for job_id, job in doc["jobs"].items():
        assert "uses" in job or "timeout-minutes" in job, f"{name}:{job_id} has no timeout"
    for job_id, step in steps(doc):
        if str(step.get("uses", "")).startswith("actions/checkout@"):
            assert step["with"]["persist-credentials"] is False, f"{name}:{job_id}"


def test_only_the_push_job_can_write_packages_and_attestations():
    for name in NAMES:
        for job_id, job in load(name)["jobs"].items():
            perms = job.get("permissions") or {}
            dangerous = {k for k in ("packages", "attestations", "id-token") if perms.get(k) == "write"}
            if (name, job_id) == ("docker.yml", "push"):
                assert dangerous == {"packages", "attestations", "id-token"}
            elif (name, job_id) == ("public-only.yml", "scorecard"):
                assert dangerous == {"id-token"}
            else:
                assert not dangerous, f"{name}:{job_id} has {dangerous}"


def test_contents_write_exists_only_in_the_release_jobs():
    holders = {
        (n, j)
        for n in NAMES
        for j, job in load(n)["jobs"].items()
        if (job.get("permissions") or {}).get("contents") == "write"
    }
    assert holders == {("docker.yml", "release"), ("release.yml", "publish")}


def test_no_artifact_metadata_permission_and_no_storage_record():
    for name in NAMES:
        for job_id, job in load(name)["jobs"].items():
            assert "artifact-metadata" not in (job.get("permissions") or {}), f"{name}:{job_id}"
    attest = next(s for _, s in steps(load("docker.yml")) if str(s.get("uses", "")).startswith("actions/attest@"))
    assert attest["with"]["create-storage-record"] is False and attest["with"]["push-to-registry"] is True


def test_the_push_job_runs_only_for_main_and_version_tags_after_the_build_job():
    push = load("docker.yml")["jobs"]["push"]
    assert push["needs"] == ["build-smoke"]
    condition = push["if"]
    assert "github.event_name == 'push'" in condition and "refs/heads/main" in condition and "refs/tags/v" in condition
    build = load("docker.yml")["jobs"]["build-smoke"]
    for _, step in steps({"jobs": {"build-smoke": build}}):
        assert "push: true" not in str(step.get("with", {})), "the pull-request build must never push"
        assert not str(step.get("uses", "")).startswith("docker/login-action@")


def test_the_push_step_builds_the_sbom_and_max_provenance_and_the_attestation_is_guarded():
    docs = load("docker.yml")
    push_steps = [s for s in docs["jobs"]["push"]["steps"]]
    build = next(s for s in push_steps if s.get("id") == "build")
    assert build["with"]["push"] is True and build["with"]["sbom"] is True and build["with"]["provenance"] == "mode=max"
    attest = next(s for s in push_steps if str(s.get("uses", "")).startswith("actions/attest@"))
    assert attest["if"] == "${{ !github.event.repository.private }}"
    assert attest["with"]["subject-digest"] == "${{ steps.build.outputs.digest }}"


def test_the_pull_request_build_loads_the_image_and_runs_the_unchanged_smoke_and_scan_scripts():
    build = load("docker.yml")["jobs"]["build-smoke"]
    commands = " ".join(str(s.get("run", "")) for s in build["steps"])
    assert 'scripts/docker/smoke.sh "$LOCAL_IMAGE"' in commands and 'scripts/docker/grype.sh "$LOCAL_IMAGE"' in commands
    with_ = next(s for s in build["steps"] if s.get("id") == "build")["with"]
    assert with_["load"] is True and with_["push"] is False


def test_the_tag_guard_runs_before_the_build_and_before_the_push():
    docs = load("docker.yml")
    for job in ("build-smoke", "push"):
        names = [s.get("name", "") for s in docs["jobs"][job]["steps"]]
        guard = next(i for i, n in enumerate(names) if n.startswith("Tag guard"))
        build = next(
            i
            for i, s in enumerate(docs["jobs"][job]["steps"])
            if str(s.get("uses", "")).startswith("docker/build-push-action@")
        )
        assert guard < build


def test_the_concurrency_cancels_only_pull_requests():
    assert load("docker.yml")["concurrency"]["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"


def test_the_path_filter_covers_the_ten_shipped_metrics_files_and_the_dockerfile_inputs():
    """The folder is listed as a whole: the per-file names would be new test-split references for the L1 policy."""
    doc = load("docker.yml")
    dockerignore = (REPO_ROOT / ".dockerignore").read_text().splitlines()
    shipped = {line[1:] for line in dockerignore if line.startswith("!reports/metrics/")}
    assert len(shipped) == 10
    for event in ("pull_request", "push"):
        paths = set(doc["on"][event]["paths"])
        for name in shipped:
            assert any(
                fnmatch.fnmatchcase(name, p[len("reports/metrics/") :])
                for p in paths
                if p.startswith("reports/metrics/")
            ), (event, name)
        for needed in (
            "Dockerfile",
            ".dockerignore",
            "requirements/**",
            "src/**",
            "app/**",
            "configs/**",
            "scripts/docker/**",
            "tests/golden/**",
        ):
            assert needed in paths, (event, needed)
        assert not any(p.startswith("docs/") for p in paths), "a docs-only change must not build"
    assert doc["on"]["push"]["tags"] == ["v*"]


def test_the_release_is_a_reusable_workflow_with_a_default_true_dry_run_and_a_write_only_publish_job():
    doc = load("release.yml")
    assert set(doc["on"]) == {"workflow_call", "workflow_dispatch"}
    assert doc["on"]["workflow_dispatch"]["inputs"]["dry_run"]["default"] is True
    assert doc["jobs"]["assemble"]["permissions"] == {"contents": "read", "packages": "read"}
    publish = doc["jobs"]["publish"]
    assert publish["permissions"] == {"contents": "write"} and publish["if"] == "${{ !inputs.dry_run }}"
    assert not any(str(s.get("uses", "")).startswith("actions/checkout@") for s in publish["steps"])
    guard = publish["steps"][0]["run"]
    assert 'REF_TYPE" = tag' in guard and '"$REF_NAME" = "$TAG"' in guard
    caller = load("docker.yml")["jobs"]["release"]
    assert caller["needs"] == ["push"] and caller["with"]["dry_run"] is False and "refs/tags/v" in caller["if"]


def test_every_public_only_job_is_guarded():
    for job_id, job in load("public-only.yml")["jobs"].items():
        assert "!github.event.repository.private" in job["if"], job_id
    doc = load("public-only.yml")
    assert doc["jobs"]["codeql"]["strategy"]["matrix"]["language"] == ["python", "actions"]
    assert doc["jobs"]["codeql"]["permissions"]["security-events"] == "write"


def test_scorecard_job_follows_the_publishing_rules():
    """No run steps, only the approved actions, no env at workflow or job level (else Scorecard rejects the results)."""
    doc = load("public-only.yml")
    job = doc["jobs"]["scorecard"]
    assert "env" not in doc and "env" not in job and "defaults" not in doc and "container" not in job
    allowed = (
        "actions/checkout@",
        "actions/upload-artifact@",
        "github/codeql-action/upload-sarif@",
        "ossf/scorecard-action@",
    )
    for step in job["steps"]:
        assert "run" not in step and str(step["uses"]).startswith(allowed), step
    scorecard = next(s for s in job["steps"] if s["uses"].startswith("ossf/scorecard-action@"))
    assert scorecard["with"]["publish_results"] is True
