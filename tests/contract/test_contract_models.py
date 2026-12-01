"""Model contract on synthetic inputs (P8a.4, Brief C5): schema, determinism, golden file, guards, ``about``.

Tier ``models`` and CPU only. The inputs are generated in code (btmri.contract.synthetic); no dataset image is read
(L1).
"""

from __future__ import annotations

import json

import pytest
import yaml
from contract_report_state import REPORT

from btmri import cli
from btmri.about import build_info
from btmri.contract import golden
from btmri.contract.schema import validate_record
from btmri.contract.synthetic import CASES
from btmri.utils.paths import REPO_ROOT

pytestmark = pytest.mark.models
GOLDEN = golden.load_golden()


def strip_timings(record: dict) -> str:
    return json.dumps({k: v for k, v in record.items() if k != "timings_ms"}, sort_keys=True)


def test_every_record_matches_the_schema(observed):
    for name, record in observed.items():
        assert validate_record(record, mask_rle=True) == [], name


def test_two_runs_in_one_process_are_bitwise_identical(observed, models_dir):
    for case in CASES:
        again = golden.run_case(case, models_dir)
        assert strip_timings(again) == strip_timings(observed[case.name]), case.name


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["name"])
def test_matches_the_golden_file(case, observed):
    result = golden.compare_case(case["expected"], observed[case["name"]])
    REPORT["cases"][case["name"]] = {"max_prob_dev": result["max_prob_dev"], "dice": result["dice"]}
    assert result["mismatches"] == []


def test_weights_loaded_are_the_released_files(observed, models_dir):
    info = build_info(models_dir, "cpu", verify=True)
    REPORT["weights_sha256_ok"] = info["weights_verified"]
    assert info["weights_verified"] is True
    record = next(r for r in observed.values() if "error" not in r)
    released = golden.release_files()
    for role, model in record["build"]["models"].items():
        assert model["sha256"] == released[f"{model['run_id']}/best.pt"], role


def test_unreadable_input_gives_an_error_object_and_a_non_zero_exit(models_dir, tmp_path, capsys):
    path = tmp_path / "broken.png"
    path.write_bytes(next(c for c in CASES if c.name == "corrupt").file_bytes())
    status = cli.main(["predict", str(path), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert status == cli.EXIT_INPUT and out["error"]["code"] == "input_error"
    assert validate_record(out) == []


def test_blank_image_is_flagged_and_the_rotation_check_runs(observed):
    blank = observed["blank"]
    assert [w["code"] for w in blank["guards"]["input_checks"]] == ["no_brain_region"]
    rotation = blank["guards"]["rotation_consistency"]
    assert rotation["angles_deg"] == [0, 90, 180, 270] and len(rotation["delta_p"]) == 4
    assert observed["tiny"]["guards"]["input_checks"][0]["code"] == "small_input"


def test_tumor_cases_have_a_mask_and_the_no_tumor_case_has_none(observed):
    assert observed["head_blob"]["segmentation"]["area_px"] > 0, "no case would exercise the mask comparison"
    assert observed["disc_dim"]["decision"]["tumor"] is False
    assert observed["disc_dim"]["segmentation"]["ran"] is False


def test_command_line_prints_the_golden_record(models_dir, tmp_path, capsys):
    pinned = next(c for c in GOLDEN["cases"] if c["name"] == "head_blob")
    path = tmp_path / "head_blob.png"
    path.write_bytes(next(c for c in CASES if c.name == "head_blob").file_bytes())
    assert cli.main(["predict", str(path), "--json", "--mask-rle"]) == cli.EXIT_OK
    printed = json.loads(capsys.readouterr().out)
    assert validate_record(printed, mask_rle=True) == []
    assert golden.compare_case(pinned["expected"], printed)["mismatches"] == []


def test_about_agrees_with_the_release_configuration(models_dir):
    info = build_info(models_dir, "cpu", verify=True)
    manifest = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
    hf = yaml.safe_load((REPO_ROOT / "configs" / "models_hf.yaml").read_text())
    assert [(m["run_id"], m["role"]) for m in info["models"]] == [(m["run_id"], m["role"]) for m in manifest["models"]]
    assert {
        f"{m['run_id']}/{f['name']}": f["sha256"] for m in info["models"] for f in m["files"]
    } == golden.release_files()
    assert (info["hf_repo"], info["hf_revision"]) == (hf["hf_repo"], hf["hf_revision"])
    assert info["release_tag"] == manifest["tag"]
