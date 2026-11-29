"""Location agreement (P5.3) on tiny synthetic ground-truth / predicted pairs with hand-derived answers. No dataset file."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btmri.location.agreement import (bbox_iou, block, boundary, compare, compare_all, confusion, gate_open, no_model,
                                      summarize)
from btmri.location.selftest import brain, square
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config(repo_path("configs/location.yaml"))
BASE = square(-50, -30, 4.5)                        # columns 73..82, rows 93..102: image left, peripheral, top


def run(gt, pred, plane="ax", plane_pred=None, **kw):
    return compare(gt, pred, brain(), plane, plane_pred or plane, CFG, **kw)


def item(name, gt, pred, plane="ax", cls="gl", group=None):
    return {"image_id": name, "class_code": cls, "plane_code": plane, "split_group": group or name, "gt": gt, "pred": pred,
            "brain": brain()}


def test_exact_agreement():
    r = run(BASE, BASE)
    assert not r["missed"]
    assert [r[f"agree_{a}"] for a in ("side", "centrality", "vertical", "joint")] == [1, 1, 1, 1]
    assert r["centroid_px"] == 0 and r["bbox_iou"] == 1 and r["area_pct_diff"] == 0 and r["n_components_equal"] == 1
    assert np.isnan(r["agree_horizontal"])


@pytest.mark.parametrize("gt, pred, attribute", [
    (square(-21, -50), square(-5, -50), "side"),            # left -> midline, both peripheral
    (square(0, 35, 4.5), square(0, 41, 4.5), "centrality"),  # both mid-line and posterior, cut at about 38 px
    (square(-60, -21), square(-60, -10), "vertical"),        # anterior -> mid
])
def test_one_disagreement_per_attribute(gt, pred, attribute):
    r = run(gt, pred)
    assert {a: r[f"agree_{a}"] for a in ("side", "centrality", "vertical")} == {
        a: float(a != attribute) for a in ("side", "centrality", "vertical")}
    assert r["agree_joint"] == 0


def test_side_only_axial_and_coronal_horizontal_only_sagittal():
    left, right = square(-50, -30), square(50, -30)
    for plane in ("ax", "co"):
        r = run(left, right, plane)
        assert r["agree_side"] == 0 and np.isnan(r["agree_horizontal"])
    r = run(left, right, "sa")
    assert np.isnan(r["agree_side"]) and r["agree_horizontal"] == 0
    assert r["agree_joint"] == 1                     # horizontal is not part of the joint three


def test_predicted_plane_changes_the_words():
    r = run(BASE, BASE, "ax", "co")                  # "anterior" becomes "superior"
    assert r["plane_wrong"] and r["agree_vertical"] == 0 and r["agree_side"] == 1


def test_centroid_distance_and_bbox_iou_by_hand():
    r = run(BASE, square(-45, -30, 4.5))             # shifted 5 px: overlap 5x10 of two 10x10 boxes
    assert r["centroid_px"] == pytest.approx(5) and r["centroid_pct_width"] == pytest.approx(2.5)
    assert r["bbox_iou"] == pytest.approx(50 / 150)
    assert bbox_iou([0, 0, 9, 9], [20, 20, 29, 29]) == 0
    assert bbox_iou([0, 0, 1, 1], [1, 1, 2, 2]) == pytest.approx(1 / 7)


def test_missed_tumor_is_counted_and_excluded():
    empty = np.zeros_like(BASE)
    d = compare_all([item("a", BASE, BASE), item("b", BASE, empty, cls="me"), item("c", BASE, square(50, -30, 4.5))], CFG)
    b = block(d, n_boot=50)
    assert (b["n_images"], b["n_missed"], b["n_compared"]) == (3, 1, 2)
    assert b["agreement"]["side"]["n"] == 2 and b["agreement"]["side"]["share"]["point"] == 0.5
    assert b["continuous"]["centroid_px"]["n"] == 2
    s = summarize(d, CFG, n_boot=50)
    assert s["missed"]["by_class"] == {"gl": 0, "me": 1, "pi": 0} and s["missed"]["images"] == ["b"]
    assert s["per_class"]["me"]["agreement"]["side"]["n"] == 0


def test_confusion_and_boundary():
    d = compare_all([item("a", square(-21, -50), square(-5, -50)), item("b", square(-60, -50), square(-60, -50))], CFG)
    c = confusion(d, "side")
    assert c["labels"] == ["image_left", "midline"] and c["counts_gt_rows_pred_cols"] == [[1, 1], [0, 0]]
    b = boundary(d, CFG)["side"]                     # |dx| = 0.105 is near 0.10, |dx| = 0.30 is not
    assert (b["n_disagree"], b["n_disagree_near_cut"], b["n_all_near_cut"]) == (1, 1, 1)


def test_pipeline_gate_marks_gated_images_as_missed():
    cls = pd.DataFrame({"image_id": ["a", "b"], "prob_no": [0.2, 0.8], "pred_threshold": ["gl", "no"]})
    d = compare_all([item("a", BASE, BASE), item("b", BASE, BASE)], CFG, gate=gate_open(cls))
    assert d["missed"].tolist() == [False, True] and d["gated_out"].tolist() == [False, True]
    assert np.isnan(d.loc[1, "agree_side"])
    with pytest.raises(RuntimeError):
        gate_open(cls.assign(pred_threshold=["no", "no"]))


def test_no_model_guard():
    from torch import nn
    with no_model(), pytest.raises(AssertionError):
        nn.Linear(1, 1)
    nn.Linear(1, 1)                                  # restored afterwards
