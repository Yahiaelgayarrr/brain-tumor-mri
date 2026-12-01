"""Training pieces: schedule, early stopping, grouped subsample, run IDs, config overrides, models, augmentation switches."""

import numpy as np
import pandas as pd
import pytest
import torch

from btmri.models import build_model, count_parameters
from btmri.train.data import subsample_groups, train_transform
from btmri.train.engine import EarlyStopper, lr_factor
from btmri.train.runs import reserve_run_id
from btmri.utils.config import load_run_config, out_of_range


def test_warmup_then_cosine():
    f = [lr_factor(s, warmup_steps=10, total_steps=110) for s in range(110)]
    assert f[0] == pytest.approx(0.1) and f[9] == 1.0 and f[10] == 1.0 and f[60] == pytest.approx(0.5)
    assert all(a >= b for a, b in zip(f[10:], f[11:])) and f[-1] < 0.001


def test_early_stopper_tie_breaks_on_loss_and_patience():
    s = EarlyStopper(patience=2)
    assert s.update(1, 0.5, 1.0)
    assert s.update(2, 0.5, 0.9) and s.best_epoch == 2  # same F1, lower loss
    assert not s.update(3, 0.5, 0.9) and not s.should_stop
    assert not s.update(4, 0.4, 0.1) and s.should_stop and s.best_epoch == 2


def test_subsample_keeps_groups_whole_stratified_nested_and_deterministic():
    rng = np.random.default_rng(0)
    sizes = rng.integers(1, 5, 400)
    cls = rng.choice(["gl", "me", "pi", "no"], 400)
    df = pd.DataFrame(
        {"split_group": np.repeat([f"g{i}" for i in range(400)], sizes), "class_code": np.repeat(cls, sizes)}
    )
    df["basename"] = [f"b{i}" for i in range(len(df))]
    subsets = {f: subsample_groups(df, f, "class_code") for f in (0.1, 0.25, 0.5, 1.0)}
    for f, sub in subsets.items():
        whole = df[df["split_group"].isin(sub["split_group"])]
        assert len(whole) == len(sub)  # no group is cut
        share = sub["class_code"].value_counts() / df["class_code"].value_counts()
        assert (share - f).abs().max() < 0.02
    assert set(subsets[0.1]["basename"]) <= set(subsets[0.25]["basename"]) <= set(subsets[0.5]["basename"])
    assert subsample_groups(df, 0.25, "class_code").equals(subsets[0.25])


def test_run_ids_increment_and_see_the_registry(tmp_path):
    reg = tmp_path / "exp.md"
    reg.write_text("| P3-CLS-004 · eval | x |\n")
    reports = tmp_path / "metrics"
    reports.mkdir()
    (reports / "P3-CLS-002.json").write_text("{}")
    models = tmp_path / "models"
    assert reserve_run_id("CLS", models, [reports], reg) == "P3-CLS-005"
    assert reserve_run_id("CLS", models, [reports], reg) == "P3-CLS-006"
    assert reserve_run_id("PLN", models, [reports], reg) == "P3-PLN-001"


def test_config_overrides_and_ranges():
    cfg = load_run_config("configs/cls_base.yaml")
    assert (
        cfg["data"]["class_order"] == ["gl", "me", "pi", "no"]
        and cfg["standardize"]["zero_background"]["dilation_px"] == 10
    )
    assert out_of_range(cfg) == []
    c = load_run_config("configs/cls_base.yaml", ["train.lr=1e-3", "aug.downscale=false"])
    assert c["train"]["lr"] == 0.001 and c["aug"]["downscale"] is False and out_of_range(c)
    for bad in ("train.lrr=1", "aug.downscale=maybe", "train.imbalance=smote", "model.nope=1"):
        with pytest.raises((KeyError, ValueError)):
            load_run_config("configs/cls_base.yaml", [bad])


def test_augmentation_switches():
    def names(t):
        return [type(o).__name__ for o in t.transforms]

    assert "Downscale" in names(train_transform(load_run_config("configs/cls_base.yaml")))
    off = names(train_transform(load_run_config("configs/cls_base.yaml", ["aug.downscale=false"])))
    assert "Downscale" not in off and "HorizontalFlip" in off
    assert "Downscale" not in names(train_transform(load_run_config("configs/plane.yaml")))
    assert names(train_transform(load_run_config("configs/cls_base.yaml", ["aug.enabled=false"]))) == [
        "Normalize",
        "ToTensorV2",
    ]


@pytest.mark.parametrize("name", ["efficientnet_b0", "resnet50", "resnet18", "small_cnn"])
def test_build_model(name):
    m = build_model(name, 3, pretrained=False, dropout=0.3).eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 64, 64)).shape == (2, 3)
    assert count_parameters(m)["total"] > 100_000
