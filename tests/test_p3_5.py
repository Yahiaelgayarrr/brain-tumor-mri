"""P3.5: threshold candidates, cross-fitted temperature, plane breakdowns, CV summary. All on tiny hand-made data."""

import numpy as np
import pandas as pd
import pytest

from btmri.eval import calibration as C
from btmri.eval.ablation_report import effective_downscale
from btmri.eval.comparison_report import drop_keys
from btmri.eval.cv_report import mean_std
from btmri.eval.metrics import classification_panel
from btmri.eval.runner import evaluate_rule, plane_blocks
from btmri.utils.config import load_run_config

ORDER = ["gl", "me", "pi", "no"]


def _probs(rows: list[tuple[float, bool]]) -> np.ndarray:
    """(P(no), spread) -> 4-class row. ``spread``: the tumor mass is split evenly (argmax can then be "no"), else all on gl."""
    out = []
    for p_no, spread in rows:
        mass = 1.0 - p_no
        out.append([mass / 3] * 3 + [p_no] if spread else [mass, 0.0, 0.0, p_no])
    return np.array(out)


# 5 tumor images: P(tumor) 0.9, 0.8, 0.8, 0.6 (spread: argmax says "no"), 0.3
TUMOR = [(0.1, False), (0.2, False), (0.2, False), (0.4, True), (0.7, False)]
LABELS = np.array([0] * 5 + [3] * 3)


def test_threshold_candidates_toy_t_rule_t_keep_and_inclusive_tie():
    probs = _probs(TUMOR + [(0.5, False), (0.8, False), (0.9, False)])  # no-tumor P(tumor) 0.5, 0.2, 0.1
    r = C.threshold_candidates(probs, LABELS, ORDER, target=0.98)
    c = r["candidates"]
    # argmax: images 4 (spread) and 5 are called "no" -> sensitivity 3/5
    assert c["argmax"]["threshold"] is None and c["argmax"]["sensitivity"] == pytest.approx(0.6)
    assert (c["argmax"]["fn"], c["argmax"]["fp"]) == (2, 1)  # the FP: P(gl) = P(no) = 0.5, argmax takes the first class
    # t_rule needs all five tumors -> the lowest tumor score
    assert c["t_rule"]["threshold"] == pytest.approx(0.3) and c["t_rule"]["sensitivity"] == 1.0
    assert (
        c["t_rule"]["specificity"] == pytest.approx(2 / 3) and c["t_rule"]["fp"] == 1
    )  # only P(tumor) = 0.5 is above 0.3
    # t_keep needs 3/5: the two tied images at 0.8 are both counted (>=), so t = 0.8 and not lower
    assert c["t_keep"]["threshold"] == pytest.approx(0.8) and c["t_keep"]["sensitivity"] == pytest.approx(0.6)
    assert (c["t_keep"]["fn"], c["t_keep"]["fp"]) == (2, 0)
    assert c["t_keep"]["ppv"] == 1.0 and c["t_keep"]["npv"] == pytest.approx(3 / 5)
    # t = 0.5: four tumors (scores 0.9, 0.8, 0.8, 0.6) and the no-tumor image exactly at 0.5 (inclusive)
    assert c["t_0.5"]["sensitivity"] == pytest.approx(0.8) and c["t_0.5"]["fp"] == 1
    # specificity at t_rule is below 0.85 -> escalate, for that reason only
    assert (
        r["status"] == C.STATUS_ESCALATE and len(r["status_reasons"]) == 1 and "specificity" in r["status_reasons"][0]
    )
    sweep = {round(s["t"], 6): (s["sensitivity"], s["specificity"]) for s in r["sweep"]}
    assert sweep[0.8] == pytest.approx((0.6, 1.0)) and sweep[0.5] == pytest.approx((0.8, 2 / 3))
    expected = classification_panel(LABELS, probs, np.array([0, 0, 0, 3, 3, 3, 3, 3]), ORDER)
    assert c["t_keep"]["macro_f1"] == pytest.approx(expected["macro_f1"], nan_ok=True)


def test_threshold_status_final_and_sensitivity_escalation():
    probs = _probs(TUMOR + [(0.75, False), (0.8, False), (0.9, False)])  # every no-tumor score below 0.3
    r = C.threshold_candidates(probs, LABELS, ORDER, target=0.98)
    assert r["status"] == C.STATUS_FINAL and r["status_reasons"] == []
    # all tumors on gl -> argmax finds 4/5; a 0.6 target gives lower sensitivity than argmax
    probs = _probs(
        [
            (0.1, False),
            (0.2, False),
            (0.2, False),
            (0.4, False),
            (0.7, False),
            (0.75, False),
            (0.8, False),
            (0.9, False),
        ]
    )
    r = C.threshold_candidates(probs, LABELS, ORDER, target=0.6)
    assert r["candidates"]["argmax"]["sensitivity"] == pytest.approx(0.8)
    assert r["status"] == C.STATUS_ESCALATE and "argmax" in r["status_reasons"][0]


def test_cross_fit_uses_disjoint_groups_and_holds_every_row_out_once():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 2, (200, 4))
    labels = logits.argmax(1)
    noisy = rng.random(200) < 0.2
    labels[noisy] = rng.integers(0, 4, noisy.sum())
    groups = np.array([f"g{i // 3}" for i in range(200)])
    probs, parts = C.cross_fit_temperature(logits, labels, groups, 5)
    assert len(parts) == 5
    held = np.concatenate([p["held_idx"] for p in parts])
    assert sorted(held.tolist()) == list(range(200))
    for p in parts:
        assert not set(groups[p["fit_idx"]]) & set(groups[p["held_idx"]])
        assert not set(p["fit_idx"]) & set(p["held_idx"])
        assert p["temperature"] == pytest.approx(C.fit_temperature(logits[p["fit_idx"]], labels[p["fit_idx"]]))
        np.testing.assert_allclose(probs[p["held_idx"]], C.apply_temperature(logits[p["held_idx"]], p["temperature"]))


def test_plane_panel_on_a_toy_example():
    order = ["ax", "co", "sa"]
    true = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    pred = np.array([0, 0, 1, 1, 1, 2, 2, 0])
    probs = np.eye(3)[pred]
    df = pd.DataFrame(
        {
            "true_idx": true,
            **{f"prob_{c}": probs[:, i] for i, c in enumerate(order)},
            "tumor_class": ["gl", "gl", "me", "me", "pi", "pi", "no", "no"],
            "split_group": [f"g{i}" for i in range(8)],
        }
    )
    res = evaluate_rule(df, pred, order, "split_group", "plane", n_boot=50, seed=1)
    panel = res["overall"]["panel"]
    assert set(res) == {"overall"} and "binary_tumor" not in panel
    assert panel["accuracy"] == pytest.approx(6 / 8)
    assert panel["confusion_matrix"] == [[2, 1, 0], [0, 2, 0], [1, 0, 2]]
    assert panel["per_class"]["ax"] == pytest.approx(
        {
            "precision": 2 / 3,
            "recall": 2 / 3,
            "f1": 2 / 3,
            "support": 3,
            "roc_auc_ovr": panel["per_class"]["ax"]["roc_auc_ovr"],
        }
    )
    assert panel["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0.8) / 3)
    assert {"accuracy", "macro_f1", "precision_co", "recall_co", "f1_co"} <= set(res["overall"]["ci95"])
    blocks = plane_blocks(df, pred, order, "split_group", n_boot=50, seed=1)
    assert {k: v["accuracy"] for k, v in blocks["per_plane"].items()} == pytest.approx(
        {"ax": 2 / 3, "co": 1.0, "sa": 2 / 3}
    )
    assert {k: v["accuracy"] for k, v in blocks["per_tumor_class"].items()} == pytest.approx(
        {"gl": 1.0, "me": 0.5, "pi": 1.0, "no": 0.5}
    )
    assert blocks["per_tumor_class"]["gl"]["ci95"]["lo"] <= 1.0 <= blocks["per_tumor_class"]["gl"]["ci95"]["hi"] + 1e-12


def test_cv_mean_and_sample_std():
    out = mean_std([{"x": 1.0}, {"x": 2.0}, {"x": 4.0}], keys=("x",))["x"]
    assert out["mean"] == pytest.approx(7 / 3) and out["std"] == pytest.approx(np.sqrt(7 / 3)) and out["n"] == 3


@pytest.mark.parametrize(
    "overrides, expected", [([], True), (["aug.downscale=false"], False), (["aug.enabled=false"], False)]
)
def test_effective_downscale_matches_the_built_transform(overrides, expected):
    assert effective_downscale(load_run_config("configs/cls_base.yaml", overrides)) is expected


def test_drop_keys_only_removes_the_named_fields():
    assert drop_keys({"a": 1, "new": 2, "b": [{"new": 3, "c": 4}]}, ("new",)) == {"a": 1, "b": [{"c": 4}]}
