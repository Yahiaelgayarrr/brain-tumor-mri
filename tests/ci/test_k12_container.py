"""P8a.7 (Brief K12): the container's CPU decisions on validation match the documented CPU counts, and can fail to."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

from btmri.utils.paths import METRICS, REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
import k12_container_cpu as k12  # noqa: E402

RECORD = json.loads((METRICS / "p8a_k12_container_cpu.json").read_text(encoding="utf-8"))
BLOCK = RECORD["metrics"]


def test_the_committed_record_matches_the_documented_cpu_counts():
    documented = json.loads((METRICS / "p6_parity.json").read_text())["metrics"]["diagnostics"]["classifier"]
    stats = BLOCK["container_vs_gpu_reference"]
    for key in k12.DOCUMENTED_KEYS:
        assert stats[key] == documented["cpu_fp32_batch1"][key], key
    assert BLOCK["counts_match_documented"] is True and BLOCK["data"] == "fold-0 validation"
    assert BLOCK["n_images"] == stats["n"] == 784
    assert len(BLOCK["differing_decisions"]) == stats["n"] - stats["n_decision_agree"]
    assert BLOCK["separate_cli_runs"]["n"] == BLOCK["separate_cli_runs"]["n_identical"]
    for flag in ("--network none", "--read-only", "--cap-drop ALL", ":/data:ro"):
        assert flag in BLOCK["docker_run_flags"]


def fake(second_probabilities: list[float]) -> tuple[dict, pd.DataFrame, dict]:
    """Two images; the saved GPU decisions are glioma and no tumor."""
    rows = [[0.9, 0.05, 0.03, 0.02], [0.05, 0.05, 0.05, 0.85]]
    reference = pd.DataFrame(np.array(rows), columns=[f"prob_{c}" for c in k12.CLASSES])
    reference["image_id"], reference["pred_threshold"] = ["a", "b"], ["gl", "no"]
    records = {}
    for name, probs in (("a", rows[0]), ("b", second_probabilities)):
        tumor = 1 - probs[3] >= 0.5
        records[name] = {
            "probabilities": dict(zip(k12.CLASSES, probs)),
            "decision": {"tumor": tumor},
            "type": {"code": k12.CLASSES[int(np.argmax(probs[:3]))]} if tumor else None,
        }
    documented = {
        "n": 2,
        "n_decision_agree": 2,
        "n_tumor_vs_no_tumor_flips": 0,
        "n_argmax_agree": 2,
        "max_abs_dp": 0.0,
        "tolerance": 1e-4,
    }
    return records, reference, documented


def test_equal_answers_match():
    got = k12.compare(*fake([0.05, 0.05, 0.05, 0.85]), threshold=0.5)
    assert got["counts_match_documented"] and got["differing_decisions"] == []


def test_a_flipped_decision_is_listed_and_does_not_match():
    got = k12.compare(*fake([0.6, 0.1, 0.1, 0.2]), threshold=0.5)
    assert not got["counts_match_documented"]
    assert [d["image_id"] for d in got["differing_decisions"]] == ["b"]


def test_a_missing_answer_is_refused():
    records, reference, documented = fake([0.05, 0.05, 0.05, 0.85])
    del records["b"]
    with pytest.raises(ValueError):
        k12.compare(records, reference, documented, threshold=0.5)
