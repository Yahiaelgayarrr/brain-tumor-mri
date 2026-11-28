"""P4.3: the min-area rule on synthetic sweeps, the sweep on hand-made masks, the seed-only config check and the summaries."""
import numpy as np
import pytest

from btmri.eval import seg_gap, seg_p43_report, seg_postprocess as pp
from btmri.train import seg_p43


def _sweep(dices, fps=None):
    fps = fps or [0] * len(dices)
    return [{"min_area": a, "mean_dice": d, "n_fp": f} for a, (d, f) in enumerate(zip(dices, fps))]


# ------------------------------------------------------------------ the rule
def test_rule_takes_the_strict_maximum():
    assert pp.choose_min_area(_sweep([0.80, 0.81, 0.85, 0.82, 0.80])) == 2


def test_rule_tie_goes_to_the_larger_area():
    assert pp.choose_min_area(_sweep([0.85, 0.84, 0.85, 0.80])) == 2


def test_rule_equal_to_the_4th_decimal_is_a_tie():
    assert pp.choose_min_area(_sweep([0.85004, 0.84, 0.85001])) == 2          # both round to 0.8500
    assert pp.choose_min_area(_sweep([0.8502, 0.84, 0.8501])) == 0            # differ at the 4th decimal


def test_rule_flat_sweep_gives_the_largest_area():
    assert pp.choose_min_area(_sweep([0.5] * 51)) == 50


def test_rule_rejects_empty_or_nan():
    with pytest.raises(ValueError):
        pp.choose_min_area([])
    with pytest.raises(ValueError):
        pp.choose_min_area(_sweep([0.5, float("nan")]))


def test_monotone_fp_check():
    assert pp.fp_is_non_increasing(_sweep([0.5] * 4, [3, 3, 1, 0]))
    assert not pp.fp_is_non_increasing(_sweep([0.5] * 4, [3, 1, 2, 0]))


# ------------------------------------------------------------------ the sweep on hand-made masks
def test_sweep_on_hand_made_masks():
    def blank():
        return np.zeros((16, 16), bool)

    gt = blank()
    gt[2:6, 2:6] = True                      # 16 px tumor
    pred = gt.copy()
    pred[10, 10:13] = True                   # plus a 3 px speckle
    tiny_gt, tiny_pred = blank(), blank()
    tiny_gt[0, 0:2] = True
    tiny_pred[0, 0:2] = True                 # a perfect 2 px prediction: removed once min_area > 2
    healthy = blank()
    healthy[8, 8:13] = True                  # 5 px false blob on a no-tumor image
    rows = pp.sweep_masks([pred, tiny_pred, healthy], [gt, tiny_gt, blank()], np.array([True, True, False]),
                          np.array([100.0, 100.0, 100.0]), min_areas=(0, 3, 4, 6))
    by = {r["min_area"]: r for r in rows}
    assert by[0]["mean_dice"] == pytest.approx((32 / 35 + 1) / 2)
    assert by[3]["n_tumor_made_empty"] == 1 and by[3]["mean_dice"] == pytest.approx((32 / 35 + 0) / 2)  # keep >= 3: speckle stays
    assert by[4]["mean_dice"] == pytest.approx(0.5)                      # speckle gone: 1.0; emptied tumor image scores 0
    assert [by[a]["n_fp"] for a in (0, 3, 4, 6)] == [1, 1, 1, 0]
    assert by[0]["mean_false_area_px_all"] == 5 and by[6]["mean_false_area_px_all"] == 0
    assert pp.fp_is_non_increasing(rows)


# ------------------------------------------------------------------ seed runs
def test_config_differences_nested_and_missing():
    a = {"seed": 42, "train": {"lr": 1, "bs": 2}, "run_id": "x"}
    b = {"seed": 0, "train": {"lr": 1, "bs": 2}, "run_id": "y"}
    assert seg_p43.config_differences(a, b) == {"seed", "run_id"}
    assert seg_p43.config_differences(a, {**b, "train": {"lr": 3}}) == {"seed", "run_id", "train.lr", "train.bs"}


@pytest.mark.parametrize("run", seg_p43.PLAN)
def test_planned_seed_config_differs_only_in_seed_and_run_id(run):
    original = seg_p43.planned_config(seg_p43.SeedRun(run.original, run.original, 42),
                                      {"loss": {"name": "dice_bce" if run.original.endswith("004") else "bce"},
                                       "train": {"include_empty": run.original.endswith("005")}, "label": "L, same text"})
    planned = seg_p43.planned_config(run, original)
    assert seg_p43.config_differences(planned, original) == {"seed", "run_id"}
    cmd = seg_p43.train_command(run, original)
    assert f"seed={run.seed}" in cmd and "--final" not in cmd


def test_seed_check_blocks_another_change():
    run = seg_p43.PLAN[0]
    with pytest.raises(SystemExit):
        seg_p43.check_only_seed_differs(run, {"seed": 0, "run_id": "b", "lr": 2}, {"seed": 42, "run_id": "a", "lr": 1})


def test_comparisons_apply_the_rules_per_seed():
    dice = {"P4-SEG-003": {42: 0.86, 0: 0.85, 1: 0.84}, "P4-SEG-004": {42: 0.82, 0: 0.845, 1: 0.80},
            "P4-SEG-005": {42: 0.86, 0: 0.83, 1: 0.845}}
    c = seg_p43_report.comparisons(dice)
    loss = c["bce_minus_dice_bce"]
    assert [loss["per_seed"][s]["rule_outcome"] for s in ("42", "0", "1")] == ["bce", "dice_bce", "bce"]
    assert not loss["same_outcome_at_every_seed"] and not c["loss_rule_picks_bce_at_every_seed"]
    ts = c["arm_a_minus_include_empty"]
    assert [ts["per_seed"][s]["rule_outcome"] for s in ("42", "0", "1")] == ["include_empty", "tumor_only", "include_empty"]
    assert ts["sign_changes_across_seeds"]


def test_mean_std_is_the_sample_std():
    assert seg_p43_report.mean_std([1.0, 2.0, 3.0]) == {"mean": 2.0, "std_ddof1": 1.0, "min": 1.0, "max": 3.0, "n": 3}


def test_early_stop_diagnostic_slope():
    h = [{"epoch": e, "val_dice": 0.5 + 0.01 * e, "train_dice": 0.6, "train_loss": 1.0, "lr": 1.0} for e in range(1, 20)]
    d = seg_p43_report.early_stop_diagnostic(h, h, 11, 19)
    assert d["val_dice_slope_per_epoch_best_to_stop"] == pytest.approx(0.01)
    assert list(d["dice_bce_val_dice_by_epoch"]) == [str(e) for e in range(11, 20)]
    assert d["equal_epochs"]["15"]["difference_bce_minus_dice_bce"] == 0


# ------------------------------------------------------------------ train–val gap
def test_gap_score_counts_empty_prediction_as_zero_and_fp():
    gt = np.zeros((2, 4, 4), bool)
    gt[0, :2] = True
    gt[1, :2] = True
    gts = np.concatenate([gt, np.zeros((2, 4, 4), bool)])
    preds = np.zeros((4, 4, 4), bool)
    preds[0, :2] = True                      # perfect; image 1 empty -> 0
    preds[2, 0, 0] = True                    # one false positive of two no-tumor images
    s = seg_gap.score(preds, gts, np.array([True, True, False, False]), np.array(["gl", "me", "no", "no"]))
    assert s["mean_dice"] == 0.5 and s["n_fp"] == 1 and s["fp_rate"] == 0.5
    assert s["mean_dice_per_class"] == {"gl": 1.0, "me": 0.0}
    g = seg_gap.gap(s, {**s, "mean_dice": 0.4, "mean_iou": s["mean_iou"], "fp_rate": 0.0})
    assert g["gap_mean_dice"] == pytest.approx(0.1) and g["gap_fp_rate"] == 0.5
