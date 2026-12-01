"""The golden file and the synthetic generators, checked without weights (unit tier; P8a.4, Brief C5)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from btmri.contract import golden
from btmri.contract.synthetic import CASES, GENERATOR_VERSION, MIN_MARGIN
from btmri.inference import rle
from btmri.utils.paths import REPO_ROOT

GOLDEN = golden.load_golden()


def test_golden_file_header():
    assert GOLDEN["golden_schema"] == golden.GOLDEN_SCHEMA and GOLDEN["cli_schema_version"] == 1
    assert GOLDEN["generator_version"] == GENERATOR_VERSION, "a generator changed: bump the version and regenerate"
    assert GOLDEN["tolerances"] == {"prob_atol": golden.PROB_ATOL, "min_dice": golden.MIN_DICE}
    assert GOLDEN["generated_with"]["device"] == "cpu" and GOLDEN["generated_with"]["precision"] == "fp32"


def test_golden_models_are_the_release():
    assert GOLDEN["models"]["sha256"] == golden.release_files()


def test_generators_still_produce_the_pinned_pixels():
    assert [c["name"] for c in GOLDEN["cases"]] == [c.name for c in CASES]
    for case, pinned in zip(CASES, GOLDEN["cases"]):
        assert case.pixel_sha256() == pinned["pixel_sha256"], case.name


def test_generators_are_deterministic_and_not_images_of_a_dataset():
    for case in CASES:
        assert case.pixel_sha256() == case.pixel_sha256()
        assert case.file_bytes() == case.file_bytes()
    assert not list((REPO_ROOT / "tests" / "golden").glob("*.png")), "the contract needs no stored images"


def test_decisions_are_far_from_every_threshold():
    for case in GOLDEN["cases"]:
        if case["margins"] is None:
            continue
        assert golden.decision_margin(case["margins"]) >= MIN_MARGIN, case["name"]


def test_the_golden_file_has_a_case_with_a_mask_and_one_without():
    areas = [c["expected"]["segmentation"]["area_px"] for c in GOLDEN["cases"] if "segmentation" in c["expected"]]
    assert max(areas) > 0 and min(areas) == 0
    assert any(c["expected"].get("error") for c in GOLDEN["cases"])


def test_a_case_compares_equal_to_itself_and_a_changed_decision_is_found():
    case = next(c for c in GOLDEN["cases"] if c["name"] == "head_blob")
    same = golden.compare_case(case["expected"], json.loads(json.dumps(case["expected"])))
    assert same == {"max_prob_dev": 0.0, "dice": 1.0, "mismatches": []}
    flipped = json.loads(json.dumps(case["expected"]))
    flipped["decision"]["tumor"] = False
    assert golden.compare_case(case["expected"], flipped)["mismatches"]
    drift = json.loads(json.dumps(case["expected"]))
    drift["probabilities"]["me"] += 2 * golden.PROB_ATOL
    assert golden.compare_case(case["expected"], drift)["mismatches"]
    inside = json.loads(json.dumps(case["expected"]))
    inside["probabilities"]["me"] += golden.PROB_ATOL / 2
    assert golden.compare_case(case["expected"], inside)["mismatches"] == []


def test_a_displaced_mask_fails_the_dice_gate():
    case = next(c for c in GOLDEN["cases"] if c["name"] == "head_blob")
    mask = rle.decode(case["expected"]["segmentation"]["mask_rle"])
    moved = json.loads(json.dumps(case["expected"]))
    moved["segmentation"]["mask_rle"] = rle.encode(np.roll(mask, 8, axis=1))
    assert any("Dice" in m for m in golden.compare_case(case["expected"], moved)["mismatches"])


def test_make_golden_refuses_to_overwrite(tmp_path):
    target = tmp_path / "golden.json"
    target.write_text("{}")
    run = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "ci" / "make_golden.py"), "--out", str(target)],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2 and "REFUSED" in run.stderr and target.read_text() == "{}"
    forced_without_reason = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "ci" / "make_golden.py"), "--out", str(target), "--force"],
        capture_output=True,
        text=True,
    )
    assert forced_without_reason.returncode == 2 and target.read_text() == "{}"


@pytest.mark.parametrize(
    "mask",
    [np.zeros((4, 5), bool), np.ones((3, 3), bool), np.eye(4, dtype=bool), np.array([[1, 0, 0], [0, 1, 1]], bool)],
)
def test_rle_round_trip(mask):
    assert (rle.decode(rle.encode(mask)) == mask).all()


def test_rle_by_hand():
    assert rle.encode(np.array([[0, 1, 1], [1, 0, 0]], bool)) == {"shape": [2, 3], "counts": [1, 3, 2]}
    assert rle.encode(np.array([[1, 0]], bool))["counts"] == [0, 1, 1]


def test_dice_follows_d012_for_empty_masks():
    empty, blob = np.zeros((4, 4), bool), np.eye(4, dtype=bool)
    assert rle.dice(empty, empty) == 1.0 and rle.dice(empty, blob) == 0.0 and rle.dice(blob, blob) == 1.0
    assert rle.dice(blob, np.eye(4, dtype=bool)[::-1]) == pytest.approx(0.0)
