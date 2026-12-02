"""P8a.5 (Brief K4, K6, K1): label generator, label/about comparison, size budget, image-contents rules, smoke report.

All on small made-up inputs or on the committed configuration files; no Docker, no network.
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

from btmri.utils.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts" / "docker"))
import check_image_contents as contents  # noqa: E402
import check_labels  # noqa: E402
import labels as gen  # noqa: E402
import negative_weights_check as negative  # noqa: E402
import size_budget  # noqa: E402
import smoke_report  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"
EPOCH = 1_796_000_000
MODELS = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
HF = yaml.safe_load((REPO_ROOT / "configs" / "models_hf.yaml").read_text())


def expected() -> dict[str, str]:
    return gen.build_labels(REPO_ROOT, SHA, EPOCH)


def about_for(labels: dict[str, str], verified: bool = True) -> dict:
    """A ``btmri about --json`` document shaped like the real one, filled from the labels."""
    models = []
    for model in MODELS["models"]:
        role = model["role"]
        files = [{"name": f["name"], "sha256": f["sha256"], "verified": verified} for f in model["files"]]
        files[0]["sha256"] = labels[f"io.btmri.model.{role}.sha256"]
        models.append({"run_id": model["run_id"], "role": role, "files": files})
    return {
        "package_version": labels["org.opencontainers.image.version"],
        "git_sha": labels["org.opencontainers.image.revision"],
        "release_tag": labels["io.btmri.release"],
        "hf_repo": labels["io.btmri.hf.repo"],
        "hf_revision": labels["io.btmri.hf.revision"],
        "models": models,
        "weights_verified": verified,
    }


# ------------------------------------------------------------------ labels
def test_labels_are_read_from_the_configuration_files():
    labels = expected()
    assert labels["org.opencontainers.image.revision"] == SHA
    assert labels["org.opencontainers.image.licenses"] == "MIT AND CC-BY-4.0"
    assert labels["org.opencontainers.image.created"] == "2026-11-30T00:53:20Z"
    assert labels["org.opencontainers.image.source"] == f"https://github.com/{MODELS['repo']}"
    assert labels["io.btmri.hf.revision"] == HF["hf_revision"] and labels["io.btmri.release"] == MODELS["tag"]
    for model in MODELS["models"]:
        best = next(f for f in model["files"] if f["name"] == "best.pt")
        assert labels[f"io.btmri.model.{model['role']}.run_id"] == model["run_id"]
        assert labels[f"io.btmri.model.{model['role']}.sha256"] == best["sha256"]
    assert len(labels["io.btmri.golden.sha256"]) == 64


def test_version_can_be_overridden_for_a_release_tag():
    assert gen.build_labels(REPO_ROOT, SHA, EPOCH, "1.1.0")["org.opencontainers.image.version"] == "1.1.0"


def test_render_forms_and_quoting():
    labels = {"a.b": "x y", "c": "it's"}
    assert gen.render(labels, "lines") == "a.b=x y\nc=it's"
    assert json.loads(gen.render(labels, "json")) == labels
    assert gen.render(labels, "args") == "--label 'a.b=x y' --label 'c=it'\"'\"'s'"


def test_main_refuses_a_short_commit_sha(capsys):
    assert gen.main(["--git-sha", "abc123", "--epoch", "1"]) == 2


# ------------------------------------------------------------------ check_labels
def inspect_doc(labels: dict[str, str]) -> list:
    return [{"Config": {"Labels": labels}}]


def test_matching_image_labels_and_about_pass():
    exp = expected()
    assert check_labels.compare_labels(check_labels.image_labels(inspect_doc(exp)), exp) == []
    assert check_labels.compare_about(about_for(exp), exp) == []


def test_foreign_labels_are_ignored():
    exp = expected()
    assert check_labels.compare_labels({**exp, "maintainer": "someone"}, exp) == []


def test_a_wrong_missing_or_extra_label_fails():
    exp = expected()
    wrong = {**exp, "io.btmri.hf.revision": "0" * 40}
    assert any("io.btmri.hf.revision: image has" in p for p in check_labels.compare_labels(wrong, exp))
    missing = {k: v for k, v in exp.items() if k != "org.opencontainers.image.licenses"}
    assert check_labels.compare_labels(missing, exp) == [
        "label org.opencontainers.image.licenses: missing from the image"
    ]
    extra = {**exp, "io.btmri.model.classifier.note": "hand typed"}
    assert any("not produced by labels.py" in p for p in check_labels.compare_labels(extra, exp))


def test_about_that_disagrees_with_the_labels_fails():
    exp = expected()
    bad = about_for(exp)
    bad["git_sha"] = "f" * 40
    bad["models"][0]["run_id"] = "P0-XXX-000"
    bad["models"][1]["files"][0]["sha256"] = "0" * 64
    problems = check_labels.compare_about(bad, exp)
    assert any("git_sha" in p for p in problems) and any("run_id" in p for p in problems)
    assert any("sha256" in p for p in problems)


def test_about_with_unverified_weights_or_a_missing_model_fails():
    exp = expected()
    assert any("not verified" in p for p in check_labels.compare_about(about_for(exp, verified=False), exp))
    short = about_for(exp)
    short["models"] = short["models"][:2]
    assert any("does not list the role" in p for p in check_labels.compare_about(short, exp))


def test_main_with_saved_documents(tmp_path, capsys):
    exp = expected()
    (tmp_path / "inspect.json").write_text(json.dumps(inspect_doc(exp)))
    (tmp_path / "about.json").write_text(json.dumps(about_for(exp)))
    args = ["--inspect", str(tmp_path / "inspect.json"), "--about", str(tmp_path / "about.json")]
    args += ["--git-sha", SHA, "--epoch", str(EPOCH)]
    assert check_labels.main(args) == 0
    (tmp_path / "inspect.json").write_text(json.dumps(inspect_doc({**exp, "io.btmri.release": "models-v9"})))
    assert check_labels.main(args) == 1
    assert "MISMATCH: label io.btmri.release" in capsys.readouterr().out


# ------------------------------------------------------------------ size budget
@pytest.mark.parametrize(
    "measured, budget",
    [
        (2_000_000_000, 2_200_000_000),  # +10 % = 2.2 GB, already a multiple of 50 MB
        (2_390_000_000, 2_650_000_000),  # 2.629 -> 2.65
        (1_000_000, 50_000_000),  # never rounds to zero
        (454_545_454, 500_000_000),  # +10 % = 499,999,999.4 -> 500 MB
        (454_545_455, 550_000_000),  # 500,000,000.5: rounds UP to the next step
    ],
)
def test_budget_is_measured_plus_ten_percent_rounded_up_to_50_mb(measured, budget):
    assert size_budget.budget_bytes(measured) == budget


def test_budget_rejects_a_non_positive_measurement():
    with pytest.raises(ValueError):
        size_budget.budget_bytes(0)


def test_size_check_passes_at_the_limit_and_fails_above_it_with_the_difference():
    assert size_budget.size_problems(100, 100) == []
    assert size_budget.size_problems(101, 100) == ["image is 101 bytes, budget 100 bytes: 1 bytes over"]


def test_layer_sizes_ignore_blank_lines():
    assert size_budget.layer_sizes(["0", "5\n", "", "7"]) == [0, 5, 7]


def test_committed_budget_is_consistent_with_its_own_derivation():
    doc = yaml.safe_load((REPO_ROOT / "configs" / "docker_budget.yaml").read_text())
    assert doc["budget_bytes"] == size_budget.budget_bytes(
        doc["measured_bytes"], doc["margin_percent"], doc["round_up_mb"]
    )
    assert doc["budget_bytes"] % (50 * size_budget.MB) == 0 and doc["budget_bytes"] >= doc["measured_bytes"] * 1.1


def test_committed_budget_is_the_ci_measure_re_baselined_in_p8a7():
    """P8a.7: the enforced figure is the CI one; both source values are copied from the metrics file, not typed."""
    doc = yaml.safe_load((REPO_ROOT / "configs" / "docker_budget.yaml").read_text())
    metrics = json.loads((REPO_ROOT / "reports" / "metrics" / "p8a_engineering.json").read_text())["metrics"]
    assert doc["measured_bytes"] == metrics["p8a6_image_ci"]["layer_sum_bytes"]
    assert doc["measured_local_bytes"] == metrics["p8a6_image_local"]["layer_sum_bytes"]
    assert doc["budget_bytes"] == 2_500_000_000
    assert doc["measured_local_bytes"] <= doc["budget_bytes"]  # the local run is checked against the same budget
    assert "independent" not in doc["metric"]


# ------------------------------------------------------------------ image contents
CLEAN = [
    "app/",
    "app/app/",
    "app/app/streamlit_app.py",
    "app/configs/",
    "app/configs/models.yaml",
    "app/models/",
    "app/models/P3-CLS-006/",
    "app/models/P3-CLS-006/best.pt",
    "app/models/P3-PLN-002/best.pt",
    "app/models/P4-SEG-005/best.pt",
    "app/models/P4-SEG-005/seg_meta.json",
    "app/reports/",
    "app/reports/metrics/",
    "app/reports/metrics/p6_parity.json",
    "app/LICENSE",
    "app/NOTICE",
    "opt/venv/lib/python3.11/site-packages/numpy/data/x.csv",
    "usr/bin/python3",
]


def test_a_clean_listing_passes_whatever_the_tar_prefix():
    assert contents.check_paths(CLEAN) == []
    assert contents.check_paths([f"./{n}" for n in CLEAN]) == []
    assert contents.check_paths([f"/{n}" for n in CLEAN]) == []


@pytest.mark.parametrize(
    "extra, fragment",
    [
        ("app/data/raw/x.jpg", "not part of the allowed /app layout"),
        ("app/data/processed/split_list.csv", "not part of the allowed /app layout"),
        ("tmp/split_list.csv", "forbidden data file (split_list.csv)"),
        ("tmp/volume.nii.gz", "forbidden data file (volume.nii.gz)"),
        ("app/.git/config", "a .git folder"),
        ("app/models/P3-CLS-006/notes.txt", "not part of the allowed /app layout"),
        ("app/reports/metrics/p3.csv", "not one of the 10 metrics files named in .dockerignore"),
        ("app/reports/metrics/p3_eval_dev.json", "not one of the 10 metrics files named in .dockerignore"),
        ("app/configs/table.csv", "forbidden data file (table.csv)"),
        ("root/.kaggle/kaggle.json", "forbidden file name (kaggle.json)"),
        ("tmp/.env", "forbidden file name (.env)"),
        ("usr/local/lib/python3.11/site-packages/pip/__init__.py", "pip, setuptools or wheel"),
        ("usr/local/lib/python3.11/site-packages/setuptools-78.1.0.dist-info/METADATA", "metadata"),
        ("opt/venv/lib/python3.11/site-packages/setuptools/__init__.py", "pip, setuptools or wheel"),
        ("usr/local/lib/python3.11/ensurepip/__init__.py", "ensurepip"),
        ("usr/local/bin/pip3.11", "a pip or wheel command"),
        ("usr/local/bin/uv", "uv"),
        ("usr/bin/git", "git"),
        ("usr/bin/x86_64-linux-gnu-gcc-12", "a compiler"),
        ("usr/bin/make", "a compiler or build tool"),
        ("opt/venv/lib/python3.11/site-packages/pytest/__init__.py", "a test or lint tool"),
    ],
)
def test_each_forbidden_thing_is_found(extra, fragment):
    problems = contents.check_paths([*CLEAN, extra])
    assert any(fragment in p for p in problems), problems


def test_a_data_file_name_inside_a_third_party_package_is_not_a_finding_but_a_credential_name_is():
    package = "opt/venv/lib/python3.11/site-packages/altair/datasets/_metadata/metadata.parquet"
    assert contents.check_paths([*CLEAN, package]) == []
    assert contents.check_paths([*CLEAN, "tmp/metadata.parquet"]) == [
        "/tmp/metadata.parquet: forbidden data file (metadata.parquet)"
    ]
    assert contents.check_paths([*CLEAN, "opt/venv/lib/python3.11/site-packages/x/.env"]) != []


def test_the_number_of_weight_files_is_checked():
    problems = contents.check_paths([n for n in CLEAN if n != "app/models/P3-PLN-002/best.pt"])
    assert problems == ["/app/models holds 2 best.pt files, expected 3"]


def test_main_reads_a_listing_file(tmp_path, capsys):
    path = tmp_path / "files.txt"
    path.write_text("\n".join(CLEAN))
    assert contents.main(["--list", str(path)]) == 0
    path.write_text("\n".join([*CLEAN, "app/data/x"]))
    assert contents.main(["--list", str(path)]) == 1
    assert "FORBIDDEN: /app/data/x" in capsys.readouterr().out


# ------------------------------------------------------------------ negative weights check (the filter, not the build)
def tar_of(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_the_filter_changes_exactly_one_digit_of_the_first_sha256():
    original = (REPO_ROOT / "configs" / "models.yaml").read_text()
    changed = negative.flip_one_digit(original)
    differing = [i for i, (a, b) in enumerate(zip(original, changed)) if a != b]
    assert len(original) == len(changed) and len(differing) == 1
    assert original[differing[0] - 8 : differing[0]] == "sha256: "


def test_the_filter_streams_a_tar_and_leaves_other_files_alone():
    models = (REPO_ROOT / "configs" / "models.yaml").read_text()
    source = io.BytesIO(tar_of({"configs/models.yaml": models, "Dockerfile": "FROM x\n"}))
    sink = io.BytesIO()
    assert negative.filter_archive(source, sink) == 2
    sink.seek(0)
    with tarfile.open(fileobj=sink, mode="r") as archive:
        out = {m.name: archive.extractfile(m).read().decode() for m in archive}
    assert out["Dockerfile"] == "FROM x\n" and out["configs/models.yaml"] != models


def test_the_filter_fails_when_the_record_is_not_in_the_archive():
    with pytest.raises(ValueError, match="not in the archive"):
        negative.filter_archive(io.BytesIO(tar_of({"README.md": "x"})), io.BytesIO())


# ------------------------------------------------------------------ smoke report
def test_smoke_report_parses_key_tab_json_lines():
    text = 'cold_start\t{"docker_healthy_s": 9.0}\nhardening\t{"uid": 1000}\n\n'
    assert smoke_report.parse_records(text) == {"cold_start": {"docker_healthy_s": 9.0}, "hardening": {"uid": 1000}}


def test_smoke_report_accepts_pretty_printed_multi_line_values():
    text = 'about\t{\n  "a": 1,\n  "b": [\n    2\n  ]\n}\nsize\t{"x": 3}\n'
    assert smoke_report.parse_records(text) == {"about": {"a": 1, "b": [2]}, "size": {"x": 3}}


@pytest.mark.parametrize("text", ["no tab here\n", "key\t{not json}\n"])
def test_smoke_report_refuses_a_malformed_line(text):
    with pytest.raises(ValueError):
        smoke_report.parse_records(text)


def test_smoke_report_writes_the_document(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO('size\t{"layer_sum_bytes": 1}\n'))
    out = Path(tmp_path / "smoke.json")
    assert smoke_report.main(["--image", "x:y", "--git-sha", SHA, "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert doc["image"] == "x:y" and doc["size"] == {"layer_sum_bytes": 1} and doc["flags"].startswith("--network none")


# ------------------------------------------------------------------ the list of metrics files shipped in the image
def dockerfile_metrics() -> set[str]:
    """The ``reports/metrics/X.json`` names of the Dockerfile's COPY instruction."""
    import re

    text = (REPO_ROOT / "Dockerfile").read_text()
    return set(re.findall(r"^\s+reports/metrics/([A-Za-z0-9_.-]+\.json)", text, re.M))


def test_dockerfile_and_dockerignore_name_the_same_metrics_files():
    # .dockerignore is ignored for a tar context on stdin (the build.sh route): the Dockerfile must name the files too.
    assert dockerfile_metrics() == contents.shipped_metrics() and len(contents.shipped_metrics()) == 10


def test_every_metrics_file_the_app_and_about_read_is_shipped():
    app = yaml.safe_load((REPO_ROOT / "configs" / "p6_app.yaml").read_text())
    inference = yaml.safe_load((REPO_ROOT / "configs" / "p6_inference.yaml").read_text())
    needed = {Path(v).name for v in app["about_json"].values()}
    needed.add(Path(inference["inference"]["parity_json"]).name)
    needed |= {Path(inference[k]["sha_reference"]).name for k in ("classifier", "plane", "segmenter")}
    assert needed <= dockerfile_metrics(), sorted(needed - dockerfile_metrics())


def test_every_shipped_metrics_file_is_tracked_and_small():
    for name in contents.shipped_metrics():
        path = REPO_ROOT / "reports" / "metrics" / name
        assert path.is_file() and path.stat().st_size < 1_000_000, name
