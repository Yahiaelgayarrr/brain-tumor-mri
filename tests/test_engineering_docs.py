"""P8a.7 claims check: the numbers of the engineering pages come from the metrics files, read back independently."""

from __future__ import annotations

import json

import pytest
import yaml

from btmri.utils.paths import METRICS, REPO_ROOT


def page(relative: str) -> str:
    """Read inside the test, not at import: a missing page then fails its test instead of breaking the collection."""
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def load(name: str) -> dict:
    return json.loads((METRICS / name).read_text(encoding="utf-8"))["metrics"]


def engineering_metrics() -> tuple[dict, dict]:
    eng = load("p8a_engineering.json")
    return eng, eng["p8a7_summary"]


def test_the_summary_block_equals_its_sources():
    eng, summary = engineering_metrics()
    k11, k12 = load("p8a_k11_parity.json"), load("p8a_k12_container_cpu.json")
    stats = k12["container_vs_gpu_reference"]
    assert summary["k11"] == {k: k11[k] for k in summary["k11"]}
    assert summary["k12"]["n"] == stats["n"] and summary["k12"]["n_decision_agree"] == stats["n_decision_agree"]
    assert summary["k12"]["n_decision_differ"] == len(k12["differing_decisions"])
    assert summary["container_ci_main"]["layer_sum_bytes"] == eng["p8a7_main_image"]["layer_sum_bytes"]
    budget = yaml.safe_load((REPO_ROOT / "configs" / "docker_budget.yaml").read_text())["budget_bytes"]
    assert summary["image_budget_bytes"] == budget
    pull_request = [eng["p8a6_runs"][n]["runner_minutes_total"] for n in ("ci", "docker", "public")]
    assert summary["runner_minutes_pull_request"]["total"] == round(sum(pull_request), 1)


@pytest.mark.parametrize("tier", ["unit", "models", "data", "gpu"])
def test_engineering_tier_counts(tier):
    _, summary = engineering_metrics()
    assert f"| {tier} | {summary['test_tiers']['per_tier'][tier]} |" in page("docs/ENGINEERING.md")


def test_engineering_headline_numbers():
    eng, summary = engineering_metrics()
    k11, text = load("p8a_k11_parity.json"), page("docs/ENGINEERING.md")
    for value in (
        f"{summary['image_budget_bytes']:,}",
        f"{summary['container_local']['layer_sum_bytes']:,}",
        f"{summary['container_ci_main']['layer_sum_bytes']:,}",
        f"**{summary['runner_minutes_pull_request']['total']}**",
        eng["p8a7_published_image"]["index_digest"],
        f"{k11['n_exact']} of {k11['n_comparisons']}\ncomparisons exact, {k11['n_differences']} differences",
    ):
        assert value in text, value


def test_readme_container_section():
    eng, _ = engineering_metrics()
    stats, readme = load("p8a_k12_container_cpu.json")["container_vs_gpu_reference"], page("README.md")
    assert "## Run with Docker" in readme
    assert f"{stats['n']} validation images" in readme
    assert f"for {stats['n_decision_agree']}\n(`reports/metrics/p8a_k12_container_cpu.json`)" in readme
    assert f"{eng['p8a7_published_image']['compressed_layer_bytes']:,} bytes" in readme
    for flag in ("--read-only", "--tmpfs /tmp", "--cap-drop ALL", "--security-opt no-new-privileges"):
        assert flag in readme
    assert "make archive REF=v1.0.1" in readme and "invite" not in readme.lower()


def test_release_notes_state_the_unchanged_science_and_every_ignored_finding():
    k11, notes = load("p8a_k11_parity.json"), page("docs/release/RELEASE_NOTES_v1.1.0.md")
    assert f"{k11['n_differences']} differences" in notes and "p8a_k11_parity.json" in notes
    ignored = yaml.safe_load((REPO_ROOT / "configs" / "docker" / "grype-ignore.yaml").read_text())["ignore"]
    assert len(ignored) == 2
    for entry in ignored:
        row = next(line for line in notes.splitlines() if line.startswith(f"| {entry['id']} "))
        assert str(entry["expires"]) in row and entry["version"] in row
    assert "amd64" in notes and "CPU-only" in notes and "bf16" in notes
