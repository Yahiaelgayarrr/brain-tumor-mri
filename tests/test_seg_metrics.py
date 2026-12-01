"""Segmentation metric definitions (D-012) against hand-computed masks."""

import numpy as np
import pandas as pd
import pytest

from btmri.eval import seg_metrics as sm
from btmri.eval.seg_predict import load_masks, save_masks


def box(y0, y1, x0, x1, size=32) -> np.ndarray:
    m = np.zeros((size, size), bool)
    m[y0:y1, x0:x1] = True
    return m


EMPTY = np.zeros((32, 32), bool)


def test_identical_masks_score_one():
    a = box(2, 10, 2, 10)
    assert sm.dice(a, a) == 1.0 and sm.iou(a, a) == 1.0


def test_disjoint_masks_score_zero():
    a, b = box(0, 4, 0, 4), box(10, 14, 10, 14)
    assert sm.dice(a, b) == 0.0 and sm.iou(a, b) == 0.0


def test_partial_overlap_by_hand():
    # gt   = rows 0-3, cols 0-3 -> 16 px
    # pred = rows 0-3, cols 2-7 -> 4 x 6 = 24 px
    # intersection = rows 0-3, cols 2-3 -> 8 px; union = 16 + 24 - 8 = 32 px
    # Dice = 2*8 / (16 + 24) = 0.4; IoU = 8 / 32 = 0.25
    gt, pred = box(0, 4, 0, 4), box(0, 4, 2, 8)
    assert sm.dice(pred, gt) == pytest.approx(0.4) and sm.iou(pred, gt) == pytest.approx(0.25)
    r = sm.per_image_record(pred, gt, True, brain_area_px=500)
    assert (r["gt_area"], r["pred_area"], r["intersection"], r["union"], r["n_components"]) == (16, 24, 8, 32, 1)


def test_empty_prediction_on_a_tumor_image_is_zero():
    r = sm.per_image_record(EMPTY, box(0, 4, 0, 4), True, brain_area_px=500)
    assert r["dice"] == 0.0 and r["iou"] == 0.0 and not r["is_fp"] and np.isnan(r["false_area_px"])


def _table(records: list[tuple[str, np.ndarray, np.ndarray]], min_area: int = 0) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "class_code": c,
                "plane": "ax",
                "is_tumor": c != "no",
                **sm.per_image_record(p, g, c != "no", 200, min_area),
            }
            for c, p, g in records
        ]
    )


def test_empty_empty_is_left_out_of_tumor_means_and_counted_as_true_negative():
    gt = box(0, 4, 0, 4)
    d = _table([("gl", gt, gt), ("no", EMPTY, EMPTY)])
    assert np.isnan(d.loc[1, "dice"]) and np.isnan(d.loc[1, "iou"])
    a = sm.aggregate(d, [10, 20])
    assert a["tumor"]["overall"]["n"] == 1 and a["tumor"]["overall"]["dice"]["mean"] == 1.0
    h = a["no_tumor"]["overall"]
    assert (h["n"], h["n_fp"], h["n_tn"], h["fp_rate"]) == (1, 0, 1, 0.0)
    assert h["mean_false_area_px_all"] == 0.0 and np.isnan(h["mean_false_area_px_fp_only"])


def test_any_pixel_on_a_no_tumor_image_is_a_false_positive():
    one = box(5, 6, 5, 6)
    d = _table([("no", one, EMPTY), ("no", EMPTY, EMPTY)])
    assert (
        d.loc[0, "is_fp"] and d.loc[0, "false_area_px"] == 1 and d.loc[0, "false_area_pct_brain"] == pytest.approx(0.5)
    )
    h = sm.no_tumor_summary(d)
    assert h["fp_rate"] == 0.5 and h["mean_false_area_px_all"] == 0.5 and h["mean_false_area_px_fp_only"] == 1.0
    assert h["mean_false_area_pct_brain_all"] == pytest.approx(0.25) and h[
        "mean_false_area_pct_brain_fp_only"
    ] == pytest.approx(0.5)


def test_no_tumor_image_with_a_non_empty_ground_truth_is_refused():
    with pytest.raises(ValueError):
        sm.per_image_record(EMPTY, box(0, 2, 0, 2), False, 100)


def test_dice_equals_2iou_over_1_plus_iou_on_random_masks():
    rng = np.random.default_rng(0)
    for p in (0.05, 0.3, 0.7):
        for _ in range(20):
            a, b = rng.random((32, 32)) < p, rng.random((32, 32)) < p
            j = sm.iou(a, b)
            assert sm.dice(a, b) == pytest.approx(2 * j / (1 + j))


def test_min_area_keeps_a_10px_component_at_10_and_removes_it_at_11():
    m = box(3, 5, 3, 8)  # 2 x 5 = 10 px
    for keep_at in (0, 1, 10):
        assert sm.remove_small_components(m, keep_at).sum() == 10
    assert sm.remove_small_components(m, 11).sum() == 0
    both = m | box(20, 28, 20, 28)  # a second, 64 px component survives
    out = sm.remove_small_components(both, 11)
    assert out.sum() == 64 and sm.count_components(out) == 1


def test_diagonal_pixels_are_one_component():
    m = EMPTY.copy()
    m[4, 4] = m[5, 5] = True
    assert sm.count_components(m) == 1
    assert sm.remove_small_components(m, 2).sum() == 2  # one 2 px component, not two 1 px ones


def test_removing_every_component_of_a_tumor_prediction_gives_dice_zero():
    gt, pred = box(0, 6, 0, 6), box(0, 2, 0, 2)
    assert sm.per_image_record(pred, gt, True, 500, min_area=0)["dice"] > 0
    r = sm.per_image_record(pred, gt, True, 500, min_area=5)
    assert r["dice"] == 0.0 and r["pred_area"] == 0 and r["n_components"] == 0


def test_pooled_and_per_image_iou_differ():
    # image 1: gt 4 px, prediction misses it entirely   -> IoU 0,  intersection 0,   union 4
    # image 2: gt 100 px, prediction exact              -> IoU 1,  intersection 100, union 100
    # per image: (0 + 1) / 2 = 0.5; pooled: 100 / 104
    small, big = box(0, 2, 0, 2), box(0, 10, 0, 10)
    d = _table([("gl", EMPTY, small), ("gl", big, big)])
    w = sm.weighted_miou(d, classes=("gl",))
    assert w["per_image_weighted_miou"] == pytest.approx(0.5) and w["pooled_pixel_weighted_miou"] == pytest.approx(
        100 / 104
    )


def test_weighted_miou_two_classes_by_hand():
    # gl (3 images): IoU 1, 1, 0.25 -> per image mean 0.75; intersections 16+16+8 = 40, unions 16+16+32 = 64 -> pooled 0.625
    # me (1 image):  IoU 0          -> 0 in both
    # weighted by counts 3 and 1: per image (3*0.75 + 1*0)/4 = 0.5625; pooled (3*0.625 + 0)/4 = 0.46875
    gt = box(0, 4, 0, 4)
    d = _table(
        [
            ("gl", gt, gt),
            ("gl", gt, gt),
            ("gl", box(0, 4, 2, 8), gt),
            ("me", box(10, 14, 10, 14), gt),
            ("no", EMPTY, EMPTY),
        ]
    )
    w = sm.weighted_miou(d, classes=("gl", "me"))
    assert w["per_image_weighted_miou"] == pytest.approx(0.5625) and w["pooled_pixel_weighted_miou"] == pytest.approx(
        0.46875
    )
    assert w["n_tumor"] == 4 and w["per_class"]["gl"]["n"] == 3
    assert sm.weighted_miou(d)["per_image_weighted_miou"] == pytest.approx(0.5625)  # an absent class (pi) has weight 0


def test_size_tertiles():
    cuts = sm.tertile_cutpoints([10, 20, 30, 40, 50, 60, 70])  # quantiles at 1/3 and 2/3 of 6 steps -> 30, 50
    assert cuts == pytest.approx([30.0, 50.0])
    assert [sm.size_tertile(a, cuts) for a in (30, 31, 50, 51)] == ["small", "medium", "medium", "large"]


def test_masks_roundtrip_bit_packed(tmp_path):
    a, b = box(1, 7, 2, 9), EMPTY.copy()
    path = save_masks(tmp_path / "m.npz", {"x.jpg": a, "y.jpg": b, "cf/x.jpg": b})
    out, cf = load_masks(path), load_masks(path, "cf/")
    assert set(out) == {"x.jpg", "y.jpg"} and np.array_equal(out["x.jpg"], a) and not out["y.jpg"].any()
    assert set(cf) == {"x.jpg"} and not cf["x.jpg"].any()
