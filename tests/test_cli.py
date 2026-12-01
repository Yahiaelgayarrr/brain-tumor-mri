"""Command line ``btmri`` and ``build_info()`` without weights (unit tier; P8a.4, D-023)."""

from __future__ import annotations

import io
import json
import subprocess
import tomllib

import numpy as np
import pytest
import yaml
from PIL import Image

from btmri import about, cli
from btmri.contract.schema import validate_record
from btmri.utils.paths import REPO_ROOT


def png_file(tmp_path, name="img.png"):
    path = tmp_path / name
    buffer = io.BytesIO()
    Image.fromarray(np.full((200, 200), 90, np.uint8)).save(buffer, format="PNG")
    path.write_bytes(buffer.getvalue())
    return path


def test_help_says_that_grad_cam_is_not_in_the_cli(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["predict", "--help"])
    assert stop.value.code == 0 and "Grad-CAM is not part of the command line" in capsys.readouterr().out.replace(
        "\n", " "
    )


@pytest.mark.parametrize(
    "argv", [[], ["predict"], ["predict", "x.png", "--plane", "axial"], ["predict", "x.png", "--device", "tpu"]]
)
def test_bad_arguments_are_refused_by_the_parser(argv):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert stop.value.code == 2


def test_missing_file_gives_a_json_error_object_and_status_2(tmp_path, capsys):
    status = cli.main(["predict", str(tmp_path / "nope.png"), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert status == cli.EXIT_INPUT == 2
    assert out["error"]["code"] == "input_error" and out["schema_version"] == 1
    assert validate_record(out) == []
    assert str(tmp_path) not in out["error"]["message"]  # the file name, not the folder


def test_unreadable_image_never_ends_in_a_traceback(tmp_path, capsys):
    path = tmp_path / "broken.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\nnot an image")
    assert cli.main(["predict", str(path), "--json"]) == cli.EXIT_INPUT
    captured = capsys.readouterr()
    assert json.loads(captured.out)["error"]["code"] == "input_error" and "Traceback" not in captured.err
    assert cli.main(["predict", str(path)]) == cli.EXIT_INPUT  # without --json: the message goes to stderr
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.startswith("error (input_error)")


def test_missing_model_files_are_reported_with_the_way_to_get_them(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BTMRI_MODELS_DIR", str(tmp_path / "empty"))
    assert cli.main(["predict", str(png_file(tmp_path)), "--json"]) == cli.EXIT_MODELS
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "models_missing" and "make models MODELS_SOURCE=hf" in error["message"]


def test_unexpected_failure_is_still_a_json_object(monkeypatch, tmp_path, capsys):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "predict_path", boom)
    assert cli.main(["predict", "x.png", "--json"]) == cli.EXIT_FAILURE
    assert json.loads(capsys.readouterr().out)["error"] == {"code": "internal_error", "message": "RuntimeError: boom"}


def test_about_json_is_built_from_the_release_files(tmp_path, capsys):
    assert cli.main(["about", "--json", "--models-dir", str(tmp_path)]) == cli.EXIT_OK
    info = json.loads(capsys.readouterr().out)
    manifest = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
    hf = yaml.safe_load((REPO_ROOT / "configs" / "models_hf.yaml").read_text())
    assert [m["run_id"] for m in info["models"]] == [m["run_id"] for m in manifest["models"]]
    assert (info["hf_repo"], info["hf_revision"]) == (hf["hf_repo"], hf["hf_revision"])
    assert info["weights_verified"] is False  # an empty folder is reported, not hidden
    assert info["device"] == "cpu" and info["precision"] == "fp32"
    assert info["package_version"] == tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["version"]


def test_about_numerics_come_from_the_parity_json(tmp_path):
    info = about.build_info(tmp_path, "cpu", verify=False)
    row = json.loads((REPO_ROOT / info["numerics"]["source"]).read_text())["metrics"]["diagnostics"]["classifier"]
    row = row["cpu_fp32_batch1"]
    assert info["numerics"]["cpu_val_decision_differences"] == row["n"] - row["n_decision_agree"]
    assert info["numerics"]["cpu_val_decisions_compared"] == row["n"]
    assert info["weights_verified"] is None


def test_git_sha_comes_from_the_environment_first(monkeypatch):
    monkeypatch.setenv("BTMRI_GIT_SHA", "a" * 40)
    assert about.git_sha() == "a" * 40


def test_git_sha_is_unknown_without_git(monkeypatch):
    monkeypatch.delenv("BTMRI_GIT_SHA", raising=False)

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    assert about.git_sha() == "unknown"


def test_models_dir_order_is_flag_then_environment_then_config(monkeypatch, tmp_path):
    monkeypatch.delenv("BTMRI_MODELS_DIR", raising=False)
    assert about.resolve_models_dir() == REPO_ROOT / "models"
    monkeypatch.setenv("BTMRI_MODELS_DIR", str(tmp_path / "env"))
    assert about.resolve_models_dir() == tmp_path / "env"
    assert about.resolve_models_dir(tmp_path / "flag") == tmp_path / "flag"
