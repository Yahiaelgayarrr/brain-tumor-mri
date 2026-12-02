"""P8a.7 (Brief K11): the committed parity record says "unchanged", and the collector can say "changed"."""

from __future__ import annotations

import copy
import json
import sys

import pytest
import yaml

from btmri.utils.paths import METRICS, REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
import collect_p8a7_k11 as k11  # noqa: E402

RECORD = json.loads((METRICS / "p8a_k11_parity.json").read_text(encoding="utf-8"))
BLOCK = RECORD["metrics"]
N_IMAGES = {"classifier": 784, "plane": 783, "segmenter": 784, "gradcam": 784}  # as in P7 R4


def comparisons():
    return [(name, split, c) for name, m in BLOCK["models"].items() for split, c in m["comparisons"].items()]


def test_the_record_has_the_required_fields():
    for key in ("run_id", "timestamp", "git_hash", "git_dirty", "config", "seed", "data_manifest_hash", "env"):
        assert key in RECORD, key
    assert RECORD["git_dirty"] is False and BLOCK["git_dirty"] is False
    assert BLOCK["label"] == "reproduction" and BLOCK["device"] == "cuda" and BLOCK["torch"].startswith("2.15.0+cu132")
    assert BLOCK["test_sets_read"] is False and BLOCK["label_metrics_computed"] is False


def test_zero_differences_in_every_comparison():
    assert BLOCK["pass"] is True
    assert BLOCK["n_differences"] == 0 and BLOCK["max_abs_diff"] == 0.0
    assert BLOCK["n_exact"] == BLOCK["n_comparisons"] == len(comparisons()) == 5
    for name, split, c in comparisons():
        assert (c["verdict"], c["n_differences"], c["max_abs_diff"]) == ("EXACT", 0, 0.0), (name, split)
        assert c["n"] == N_IMAGES[name]


def test_the_weights_are_the_released_ones():
    manifest = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
    released = {
        m["run_id"]: next(f["sha256"] for f in m["files"] if f["name"] == "best.pt") for m in manifest["models"]
    }
    for model in BLOCK["models"].values():
        assert model["weights_sha256"] == released[model["run_id"]]


# ------------------------------------------------------------------ the collector can fail
def fake_source() -> dict:
    table = {
        "n": 4,
        "saved_file": "x.parquet",
        "verdict": "EXACT",
        "max_abs_dp": 0.0,
        "max_abs_dlogit": 0.0,
        "max_abs_diff_other_numeric": 0.0,
        "n_differ_per_column": {"pred_argmax": 0},
        "n_argmax_equal": 4,
    }
    seg = {
        "n": 4,
        "saved_file": "x.parquet",
        "verdict": "EXACT",
        "max_abs_diff_numeric_columns": 0.0,
        "n_differ_other_columns": 0,
        "masks": {"n": 4, "n_identical": 4},
    }
    cam = {
        "n": 4,
        "saved_file": "x.npz",
        "verdict": "EXACT",
        "max_abs_diff": 0.0,
        "max_abs_diff_p_tumor": 0.0,
        "maps": {"a": {"n": 4, "n_identical": 4}},
        "n_differ_stored_labels": {"class_true": 0},
    }
    return {
        "metrics": {
            "test_sets_read": False,
            "label_metrics_computed": False,
            "git_at_start": {"hash": "abc", "dirty": False},
            "amp_dtype": "bfloat16",
            "wall_seconds": 1.0,
            "classifier": {"val": copy.deepcopy(table), "val_a15": copy.deepcopy(table)},
            "plane": {"val": copy.deepcopy(table)},
            "segmenter": {"val": seg},
            "gradcam": {"val": cam},
        }
    }


WEIGHTS = {run_id: "0" * 64 for run_id in k11.RUN_IDS.values()}


def test_an_equal_record_passes():
    got = k11.summarize(fake_source(), WEIGHTS)
    assert got["pass"] and got["n_differences"] == 0


@pytest.mark.parametrize(
    "section, key, value",
    [
        ("classifier", "max_abs_dp", 1e-7),  # inside R4's tolerance, still a difference for K11
        ("plane", "n_differ_per_column", {"pred_argmax": 1}),
        ("segmenter", "masks", {"n": 4, "n_identical": 3}),
        ("gradcam", "max_abs_diff", 1e-9),
    ],
)
def test_any_difference_fails(section, key, value):
    source = fake_source()
    source["metrics"][section]["val"][key] = value
    got = k11.summarize(source, WEIGHTS)
    assert not got["pass"] and got["n_differences"] >= 1


def test_a_missing_comparison_is_refused():
    source = fake_source()
    del source["metrics"]["classifier"]["val_a15"]
    with pytest.raises(ValueError):
        k11.summarize(source, WEIGHTS)
