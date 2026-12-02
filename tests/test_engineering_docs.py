"""P8a.7 claims check: the numbers of the engineering pages come from the metrics files, read back independently."""

from __future__ import annotations

import json

import pytest
import yaml

from btmri.utils.paths import METRICS, REPO_ROOT

ENGINEERING = (REPO_ROOT / "docs" / "ENGINEERING.md").read_text(encoding="utf-8")
README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
NOTES = (REPO_ROOT / "docs" / "release" / "RELEASE_NOTES_v1.1.0.md").read_text(encoding="utf-8")


def load(name: str) -> dict:
    return json.loads((METRICS / name).read_text(encoding="utf-8"))["metrics"]


ENG = load("p8a_engineering.json")
SUMMARY = ENG["p8a7_summary"]
K11 = load("p8a_k11_parity.json")
K12 = load("p8a_k12_container_cpu.json")


def test_the_summary_block_equals_its_sources():
    stats = K12["container_vs_gpu_reference"]
    assert SUMMARY["k11"] == {k: K11[k] for k in SUMMARY["k11"]}
    assert SUMMARY["k12"]["n"] == stats["n"] and SUMMARY["k12"]["n_decision_agree"] == stats["n_decision_agree"]
    assert SUMMARY["k12"]["n_decision_differ"] == len(K12["differing_decisions"])
    assert SUMMARY["container_ci_main"]["layer_sum_bytes"] == ENG["p8a7_main_image"]["layer_sum_bytes"]
    budget = yaml.safe_load((REPO_ROOT / "configs" / "docker_budget.yaml").read_text())["budget_bytes"]
    assert SUMMARY["image_budget_bytes"] == budget
    pull_request = [ENG["p8a6_runs"][n]["runner_minutes_total"] for n in ("ci", "docker", "public")]
    assert SUMMARY["runner_minutes_pull_request"]["total"] == round(sum(pull_request), 1)


@pytest.mark.parametrize("tier", ["unit", "models", "data", "gpu"])
def test_engineering_tier_counts(tier):
    assert f"| {tier} | {SUMMARY['test_tiers']['per_tier'][tier]} |" in ENGINEERING


def test_engineering_headline_numbers():
    for value in (
        f"{SUMMARY['image_budget_bytes']:,}",
        f"{SUMMARY['container_local']['layer_sum_bytes']:,}",
        f"{SUMMARY['container_ci_main']['layer_sum_bytes']:,}",
        f"**{SUMMARY['runner_minutes_pull_request']['total']}**",
        ENG["p8a7_published_image"]["index_digest"],
        f"{K11['n_exact']} of {K11['n_comparisons']}\ncomparisons exact, {K11['n_differences']} differences",
    ):
        assert value in ENGINEERING, value


def test_readme_container_section():
    stats = K12["container_vs_gpu_reference"]
    assert "## Run with Docker" in README
    assert f"{stats['n']} validation images" in README
    assert f"for {stats['n_decision_agree']}\n(`reports/metrics/p8a_k12_container_cpu.json`)" in README
    assert f"{ENG['p8a7_published_image']['compressed_layer_bytes']:,} bytes" in README
    for flag in ("--read-only", "--tmpfs /tmp", "--cap-drop ALL", "--security-opt no-new-privileges"):
        assert flag in README
    assert "make archive REF=v1.0.1" in README and "invite" not in README.lower()


def test_release_notes_state_the_unchanged_science_and_every_ignored_finding():
    assert f"{K11['n_differences']} differences" in NOTES and "p8a_k11_parity.json" in NOTES
    ignored = yaml.safe_load((REPO_ROOT / "configs" / "docker" / "grype-ignore.yaml").read_text())["ignore"]
    assert len(ignored) == 2
    for entry in ignored:
        row = next(line for line in NOTES.splitlines() if line.startswith(f"| {entry['id']} "))
        assert str(entry["expires"]) in row and entry["version"] in row
    assert "amd64" in NOTES and "CPU-only" in NOTES and "bf16" in NOTES
