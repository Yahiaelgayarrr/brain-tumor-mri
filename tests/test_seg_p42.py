"""P4.2: the pre-registered rule functions on synthetic values, the paired difference and the driver's commands."""

import numpy as np
import pandas as pd
import pytest

from btmri.eval import seg_p42_report as rep
from btmri.train import seg_p42
from btmri.utils.config import load_seg_config


# ------------------------------------------------------------------ rules: switch only if the difference is STRICTLY above 0.010
@pytest.mark.parametrize("base", [0.79, 0.80, 0.7, 0.123])
def test_loss_rule_exactly_the_margin_keeps_dice_bce(base):
    assert (
        rep.loss_rule(base + 0.010, base) == "dice_bce"
    )  # includes cases where float subtraction gives 0.010000000000000009


@pytest.mark.parametrize("base", [0.79, 0.80, 0.7, 0.123])
def test_loss_rule_just_above_the_margin_switches_to_bce(base):
    assert rep.loss_rule(base + 0.0101, base) == "bce"


def test_loss_rule_other_direction_never_switches():
    assert rep.loss_rule(0.80, 0.8101) == "dice_bce"  # Dice+BCE better by more than the margin
    assert rep.loss_rule(0.80, 0.95) == "dice_bce"
    assert rep.loss_rule(0.80, 0.80) == "dice_bce"


@pytest.mark.parametrize("base", [0.79, 0.80, 0.7])
def test_trainset_rule_exactly_the_margin_keeps_empty_masks(base):
    assert rep.trainset_rule(base + 0.010, base) == "include_empty"


@pytest.mark.parametrize("base", [0.79, 0.80, 0.7])
def test_trainset_rule_just_above_the_margin_goes_tumor_only(base):
    assert rep.trainset_rule(base + 0.0101, base) == "tumor_only"


def test_trainset_rule_other_direction_keeps_empty_masks():
    assert rep.trainset_rule(0.80, 0.8101) == "include_empty"
    assert rep.trainset_rule(0.80, 0.80) == "include_empty"


def test_rules_refuse_nan():
    with pytest.raises(ValueError):
        rep.loss_rule(float("nan"), 0.8)
    with pytest.raises(ValueError):
        rep.trainset_rule(0.8, float("nan"))


def test_arm_a_is_the_tumor_only_run_with_the_winning_loss():
    assert rep.arm_a_run("bce") == "P4-SEG-003" and rep.arm_a_run("dice_bce") == "P4-SEG-004"


# ------------------------------------------------------------------ differences
def _table(dice):
    return pd.DataFrame(
        {
            "image_id": [f"i{k:02d}" for k in range(len(dice))],
            "split_group": [f"g{k // 2}" for k in range(len(dice))],
            "dice": dice,
        }
    )


def test_paired_difference_of_a_constant_shift_has_no_spread():
    base = np.linspace(0.1, 0.9, 20)
    d = rep.dice_difference(_table(base + 0.05), _table(base), n_boot=200)
    assert d["point"] == pytest.approx(0.05)
    assert d["paired_ci95"]["lo"] == pytest.approx(0.05) and d["paired_ci95"]["hi"] == pytest.approx(0.05)
    u = d["unpaired_ci95_cluster_bootstrap_difference"]
    assert u["hi"] - u["lo"] > 0.05  # independent draws are much wider
    assert d["n_clusters"] == 10


def test_differences_need_the_same_images():
    a, b = _table([0.5, 0.6]), _table([0.5, 0.6])
    b["image_id"] = ["x", "y"]
    with pytest.raises(RuntimeError):
        rep.dice_difference(a, b, n_boot=10)
    with pytest.raises(RuntimeError):
        rep.replicate_stats(a, b)


def test_replicate_stats_by_hand():
    s = rep.replicate_stats(_table([0.2, 0.4, 0.9]), _table([0.3, 0.4, 0.8]))
    assert s["abs_delta_mean_dice"] == pytest.approx(0.0)
    assert s["per_image_mean_abs_diff"] == pytest.approx(0.2 / 3) and s["per_image_max_abs_diff"] == pytest.approx(0.1)
    assert 0.9 < s["per_image_dice_pearson_r"] <= 1.0


def test_history_check_rejects_missing_and_non_finite_values():
    assert rep.history_is_finite([{"a": 1.0, "b": 2}])
    assert not rep.history_is_finite([{"a": None}])
    assert not rep.history_is_finite([{"a": float("inf")}])
    assert not rep.history_is_finite([])


# ------------------------------------------------------------------ driver
def test_driver_commands_change_only_loss_train_set_and_label():
    def cfg_of(loss, empty):
        cmd = seg_p42.train_command("P4-SEG-004", loss, empty, seg_p42.label_for(loss, empty))
        assert "--final" not in cmd and cmd[cmd.index("--fold") + 1] == "0"
        return load_seg_config("configs/seg_base.yaml", cmd[cmd.index("--override") + 1 :])

    base = load_seg_config("configs/seg_base.yaml")
    got = cfg_of("bce", True)
    assert got["loss"]["name"] == "bce" and got["train"]["include_empty"] is True and isinstance(got["label"], str)
    got["loss"]["name"], got["train"]["include_empty"], got["label"] = base["loss"]["name"], False, base["label"]
    assert got == base
    assert cfg_of("dice_bce", False) == cfg_of("dice_bce", False)


def test_experiment_rows_are_inserted_once(tmp_path):
    p = tmp_path / "e.md"
    p.write_text("| ID |\n| P4-SEG-002 | smoke |\n\n## P5\n")
    rows = [f"| {r} | x |" for r in rep.RUNS]
    rep.update_experiments(p, rows)
    first = p.read_text()
    rep.update_experiments(p, rows)
    assert p.read_text() == first and first.split("\n")[2:6] == rows
