"""P8a.6 (Brief K7, K8): tag guard, tag computation, release assets and the job summary. Docker-free, network-free."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from btmri import about
from btmri.utils.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "docker"))
import check_release_tag as guard  # noqa: E402
import ci_summary  # noqa: E402
import docker_tags  # noqa: E402
import labels  # noqa: E402
import release_assets  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"
DIGEST = "sha256:" + "ab" * 32
REPO = "Yahiaelgayarrr/brain-tumor-mri"
IMAGE = "ghcr.io/yahiaelgayarrr/brain-tumor-mri"


# ------------------------------------------------------------------ tag guard
def make_root(tmp_path: Path, version: str = "1.1.0", notes: tuple[str, ...] = ("v1.1.0",)) -> Path:
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "x"\nversion = "{version}"\n')
    (tmp_path / "docs" / "release").mkdir(parents=True)
    for tag in notes:
        (tmp_path / "docs" / "release" / f"RELEASE_NOTES_{tag}.md").write_text("notes\n")
    return tmp_path


def test_a_branch_run_has_nothing_to_check():
    assert guard.problems("branch", "main", "0.1.0", notes_exist=False) == []


def test_a_matching_tag_with_notes_passes():
    assert guard.problems("tag", "v1.1.0", "1.1.0", notes_exist=True) == []


def test_a_tag_that_differs_from_the_package_version_fails_with_a_clear_message():
    got = guard.problems("tag", "v1.1.0", "1.0.0", notes_exist=True)
    assert len(got) == 1 and "'v1.1.0' does not equal" in got[0] and "'v1.0.0'" in got[0]


@pytest.mark.parametrize("name", ["1.1.0", "v1.1", "v1.1.0-rc1", "V1.1.0", "v1.1.0.1"])
def test_a_tag_that_is_not_v_plus_the_version_fails(name):
    assert guard.problems("tag", name, "1.1.0", notes_exist=True)


def test_a_prerelease_version_is_never_released():
    got = guard.problems("tag", "v1.1.0rc1", "1.1.0rc1", notes_exist=True)
    assert any("not a plain X.Y.Z" in line for line in got)


def test_missing_release_notes_fail():
    got = guard.problems("tag", "v1.1.0", "1.1.0", notes_exist=False)
    assert got == ["docs/release/RELEASE_NOTES_v1.1.0.md does not exist; the release needs its notes"]


def test_guard_command(tmp_path: Path, capsys):
    root = make_root(tmp_path)
    assert guard.main(["--ref-type", "tag", "--ref-name", "v1.1.0", "--root", str(root)]) == 0
    assert guard.main(["--ref-type", "tag", "--ref-name", "v1.2.0", "--root", str(root)]) == 1
    assert guard.main(["--ref-type", "branch", "--ref-name", "main", "--root", str(root)]) == 0
    assert guard.main(["--ref-type", "tag", "--ref-name", "v1.1.0", "--root", str(tmp_path / "none")]) == 2
    capsys.readouterr()


def test_the_real_repository_is_not_released_by_accident():
    """pyproject is at its current version; a tag for another one must fail (P8a.7 bumps it first)."""
    version = guard.package_version(REPO_ROOT)
    assert guard.problems("tag", "v999.0.0", version, notes_exist=True)


# ------------------------------------------------------------------ tags
def test_main_pushes_edge_and_the_short_sha():
    assert docker_tags.tag_names("branch", "main", SHA) == ["edge", "sha-0123456"]


def test_a_version_tag_pushes_three_tags():
    assert docker_tags.tag_names("tag", "v1.12.3", SHA) == ["1.12.3", "1.12", "latest"]


@pytest.mark.parametrize(
    ("ref_type", "ref_name"),
    [
        ("branch", "feature"),
        ("branch", "p8a/6-docker-ci"),
        ("tag", "v1.1"),
        ("tag", "v1.1.0-rc1"),
        ("tag", "release-1"),
        ("tag", "main"),
    ],
)
def test_nothing_else_pushes_an_image(ref_type, ref_name):
    with pytest.raises(ValueError):
        docker_tags.tag_names(ref_type, ref_name, SHA)


def test_a_short_sha_is_refused():
    with pytest.raises(ValueError, match="full commit sha"):
        docker_tags.tag_names("branch", "main", "abc123")


def test_the_image_name_is_lower_case_and_built_from_the_repository():
    assert docker_tags.image_name(REPO) == IMAGE
    assert docker_tags.full_tags(REPO, "branch", "main", SHA) == [f"{IMAGE}:edge", f"{IMAGE}:sha-0123456"]
    with pytest.raises(ValueError):
        docker_tags.image_name("no-slash")


def test_tags_command_writes_the_step_output(tmp_path: Path, capsys):
    out = tmp_path / "output"
    argv = [
        "--repository",
        REPO,
        "--ref-type",
        "tag",
        "--ref-name",
        "v1.1.0",
        "--sha",
        SHA,
        "--github-output",
        str(out),
    ]
    assert docker_tags.main(argv) == 0
    text = out.read_text()
    assert (
        text.startswith(f"image={IMAGE}\ntags<<EOF_TAGS\n") and f"{IMAGE}:1.1\n" in text and text.endswith("EOF_TAGS\n")
    )
    assert docker_tags.main(["--repository", REPO, "--ref-type", "branch", "--ref-name", "x", "--sha", SHA]) == 1
    capsys.readouterr()


# ------------------------------------------------------------------ release assets
def spdx() -> dict:
    return {"spdxVersion": "SPDX-2.3", "SPDXID": "SPDXRef-DOCUMENT", "packages": [{"name": "ffmpeg"}]}


def test_the_sbom_is_taken_from_the_amd64_platform():
    text = json.dumps({"linux/amd64": {"SPDX": spdx()}, "linux/arm64": {"SPDX": {"spdxVersion": "x", "packages": []}}})
    assert release_assets.extract_spdx(text)["packages"] == [{"name": "ffmpeg"}]


def test_a_single_platform_shape_is_accepted():
    assert release_assets.extract_spdx(json.dumps({"SPDX": spdx()}))["spdxVersion"] == "SPDX-2.3"


@pytest.mark.parametrize(
    "text", ["null", "{}", "not json", '{"linux/amd64": {}}', '{"linux/arm64": {"SPDX": {}}}', '{"SPDX": {"x": 1}}']
)
def test_an_image_without_an_sbom_fails(text):
    with pytest.raises(ValueError):
        release_assets.extract_spdx(text)


def test_the_pull_and_run_lines_use_the_digest_and_the_hardening_flags():
    text = release_assets.pull_run_lines(IMAGE, DIGEST, ["1.1.0", "latest"], REPO)
    assert f"docker pull {IMAGE}@{DIGEST}" in text
    assert "--read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges" in text
    assert "--network none" in text
    assert f"gh attestation verify oci://{IMAGE}@{DIGEST} -R {REPO}" in text
    assert f"`{IMAGE}:1.1.0`" in text and "Not a medical device" in text


def test_a_bad_digest_is_refused():
    with pytest.raises(ValueError, match="not an image digest"):
        release_assets.pull_run_lines(IMAGE, "sha256:abc", [], REPO)


def test_the_release_body_is_the_notes_plus_the_image_section(tmp_path: Path):
    root = make_root(tmp_path)
    body = release_assets.release_body(root, "v1.1.0", IMAGE, DIGEST, ["1.1.0"], REPO)
    assert body.startswith("notes\n\n## Container image") and DIGEST in body


def test_missing_release_notes_fail_clearly(tmp_path: Path):
    root = make_root(tmp_path, notes=())
    with pytest.raises(FileNotFoundError, match="RELEASE_NOTES_v1.1.0.md"):
        release_assets.release_body(root, "v1.1.0", IMAGE, DIGEST, [], REPO)


def test_the_assets_commands(tmp_path: Path, capsys, monkeypatch):
    root = make_root(tmp_path)
    base = ["--image", IMAGE, "--digest", DIGEST, "--repository", REPO]
    assert release_assets.main(["body", *base, "--tag", "v1.1.0", "--root", str(root), "--tags", "1.1.0"]) == 0
    assert "## Container image" in capsys.readouterr().out
    assert release_assets.main(["body", *base, "--tag", "v9.9.9", "--root", str(root)]) == 1
    assert release_assets.main(["lines", *base]) == 0
    capsys.readouterr()
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"linux/amd64": {"SPDX": spdx()}})))
    assert release_assets.main(["sbom"]) == 0
    assert json.loads(capsys.readouterr().out)["spdxVersion"] == "SPDX-2.3"
    monkeypatch.setattr(sys, "stdin", io.StringIO("null"))
    assert release_assets.main(["sbom"]) == 1
    capsys.readouterr()


# ------------------------------------------------------------------ job summary
SMOKE = {
    "image": "btmri:ci",
    "git_sha": SHA,
    "flags": "--network none",
    "cold_start": {"first_health_answer_s": 1.6, "docker_healthy_s": 6.0},
    "hardening": {"uid": 1000, "gid": 1000, "cap_eff": "0" * 16, "no_new_privs": 1, "outbound_blocked": True},
    "labels": {"a": "b", "c": "d"},
    "contents": {"summary": "image contents: 10 paths, clean"},
    "size": {"layer_sum_bytes": 2_000_000_000, "inspect_size_bytes": 2_100_000_000},
    "contract": {
        "n_cases": 9,
        "all_ok": True,
        "max_prob_dev": 0.0,
        "min_dice": 1.0,
        "tolerances": {"prob_atol": 0.001, "min_dice": 0.99},
        "latency": {
            "first_call_wall_ms": 7137.84,
            "first_call_pipeline_ms": 1759.3347,
            "wall_ms": {"median": 6448.7, "p95": 7943.0},
            "pipeline_ms": {"median": 2123.9, "p95": 3644.6},
        },
    },
}
BUDGET = {"budget_bytes": 2_650_000_000}


def test_the_summary_shows_every_number_it_is_given():
    text = ci_summary.render(SMOKE, BUDGET)
    for needle in (
        "2,000,000,000 bytes",
        "2,100,000,000 bytes",
        "**within**",
        "2,650,000,000",
        "1.6 s",
        "6.0 s",
        "7137.8 / 6448.7 / 7943.0 ms",
        "1759.3 / 2123.9 / 3644.6 ms",
        "9 cases, all agree: True",
        "min Dice 1.0",
        "uid 1000",
        "outbound connection blocked: True",
    ):
        assert needle in text, needle


def test_a_size_over_the_budget_is_marked():
    over = {**SMOKE, "size": {"layer_sum_bytes": 2_700_000_000, "inspect_size_bytes": 1}}
    assert "**OVER**" in ci_summary.render(over, BUDGET)


def test_missing_values_are_n_a_never_invented():
    text = ci_summary.render({"image": "x", "git_sha": SHA}, BUDGET)
    assert "n/a" in text and "within" not in text.replace("n/a", "")


def test_no_smoke_report_is_said_plainly():
    assert "No smoke report was written" in ci_summary.render(None, BUDGET)


def test_the_budget_file_is_readable():
    assert yaml.safe_load((REPO_ROOT / "configs" / "docker_budget.yaml").read_text())["budget_bytes"] > 0


# ------------------------------------------------------------------ the release version of this repository (P8a.7)
def test_the_package_the_labels_and_about_agree_on_the_release_version():
    """One version everywhere: pyproject.toml -> ``btmri about`` -> the image label; the tag guard accepts only it."""
    version = guard.package_version(REPO_ROOT)
    assert version == "1.1.0"
    assert about.package_version() == version
    assert labels.build_labels(REPO_ROOT, SHA, 0)["org.opencontainers.image.version"] == version


def test_the_tag_guard_accepts_v1_1_0_and_rejects_v1_0_1_for_this_repository():
    version = guard.package_version(REPO_ROOT)
    assert guard.problems("tag", "v1.1.0", version, notes_exist=True) == []
    assert guard.problems("tag", "v1.0.1", version, notes_exist=True)


def test_the_real_release_notes_exist_and_the_guard_command_accepts_only_v1_1_0(capsys):
    """``docker.yml`` runs this command on a tag; ``release.yml`` reads the same notes file."""
    assert guard.main(["--ref-type", "tag", "--ref-name", "v1.1.0", "--root", str(REPO_ROOT)]) == 0
    assert guard.main(["--ref-type", "tag", "--ref-name", "v1.0.1", "--root", str(REPO_ROOT)]) == 1
    assert "does not equal" in capsys.readouterr().out
