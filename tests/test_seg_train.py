"""U-Net training pieces: loss, paired augmentation, configs, dev-only loaders, run IDs and the counterfactual image hook."""

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from btmri.data.counterfactual import padded_side, resolution_counterfactual_from_raw
from btmri.data.datasets import fold_split
from btmri.data.transforms import build_transform
from btmri.eval import seg_metrics
from btmri.eval.counterfactual import CounterfactualDataset
from btmri.train.seg_loss import SegLoss
from btmri.train.segment import SegTrainDirs, _claim_run_id, batch_dice, build_seg_data
from btmri.utils.config import load_seg_config, seg_out_of_range
from btmri.utils.metrics_io import load_config, repo_path

built = all(
    repo_path(f"data/processed/{f}").exists()
    for f in ("folds.csv", "metadata.parquet", "internal_test.csv", "exclusions.csv")
)
needs_data = pytest.mark.skipif(not built, reason="processed data not built")


# ------------------------------------------------------------------ loss
def _batch(empty_all: bool):
    torch.manual_seed(0)
    logits = torch.randn(4, 1, 32, 32, requires_grad=True)
    y = torch.zeros(4, 1, 32, 32)
    if not empty_all:
        y[:2, :, 5:15, 5:15] = 1  # two tumor images, two empty-mask images in the same batch
    return logits, y


@pytest.mark.parametrize("empty_all", [False, True])
def test_dice_bce_is_finite_with_empty_targets(empty_all):
    logits, y = _batch(empty_all)
    loss = SegLoss("dice_bce", 0.5)(logits, y)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_dice_bce_formula_by_hand():
    logits, y = _batch(False)
    p = torch.sigmoid(logits)
    dice_term = 1 - 2 * (p * y).sum() / (p + y).sum()  # over the whole batch
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y)
    assert float(SegLoss("dice_bce", 0.3)(logits, y).detach()) == pytest.approx(
        float((0.7 * dice_term + 0.3 * bce).detach()), rel=1e-5
    )


def test_bce_is_selectable_and_unknown_losses_are_refused():
    logits, y = _batch(False)
    assert float(SegLoss("bce")(logits, y)) == pytest.approx(
        float(nn.functional.binary_cross_entropy_with_logits(logits, y))
    )
    assert SegLoss("bce").formula == "BCEWithLogits"
    with pytest.raises(ValueError):
        SegLoss("focal")


def test_batch_dice_matches_the_metric_module_and_skips_empty_targets():
    logits, y = _batch(False)
    got = batch_dice(logits.detach(), y)
    want = [seg_metrics.dice((logits[i, 0] > 0).numpy(), y[i, 0].numpy()) for i in range(2)]
    assert len(got) == 2 and got.tolist() == pytest.approx(want)


# ------------------------------------------------------------------ augmentation
def test_image_and_mask_stay_aligned():
    cfg = load_seg_config("configs/seg_base.yaml")
    tf = build_transform(cfg, train=True)
    tf.set_random_seed(0)
    img = np.zeros((256, 256, 3), np.uint8)
    img[40:120, 150:220] = 180  # off-centre bright block: a flip or rotation must move the mask with it
    mask = (img[:, :, 0] > 0).astype(np.uint8)
    moved = 0
    for _ in range(40):
        out_img, out_mask, _ = tf.augment(img, mask)
        blob = out_img[:, :, 0] > 0
        assert (blob & (out_mask > 0)).sum() / (blob | (out_mask > 0)).sum() > 0.95
        assert set(np.unique(out_mask)) <= {0, 1}
        moved += int(not np.array_equal(out_mask, mask))
    assert moved > 20  # the geometric step really ran


def test_augmentation_list_has_no_vertical_flip():
    cfg = load_seg_config("configs/seg_base.yaml")
    tf = build_transform(cfg, train=True)
    names = [type(t).__name__ for t in tf.transforms]
    assert not set(names) & {"VerticalFlip", "Flip", "RandomRotate90", "Transpose", "D4", "SquareSymmetry"}
    assert "HorizontalFlip" in names and "Downscale" in names
    affine = next(t for t in tf.transforms if isinstance(t, A.Affine))
    assert max(abs(v) for v in affine.rotate) <= 15
    assert cfg["data"]["augment"]["downscale"]["p"] == 0.4
    val = [type(t).__name__ for t in build_transform(cfg, train=False).transforms]
    assert val == ["Normalize", "ToTensorV2"]


# ------------------------------------------------------------------ configs and run IDs
def test_configs():
    base, smoke = load_seg_config("configs/seg_base.yaml"), load_seg_config("configs/seg_smoke.yaml")
    assert seg_out_of_range(base) == [] and base["train"]["max_epochs"] == 60 and base["train"]["batch_size"] == 16
    assert smoke["train"]["max_epochs"] == 1 and "not used for selection" in smoke["label"]
    assert base["data"]["image_variant"] == "zeroed" and base["data"]["variants"]["zeroed"] == "processed_z_path"
    assert (
        base["eval"]["threshold"] == 0.5 and base["eval"]["min_area"] == 0 and base["train"]["include_empty"] is False
    )
    arm_b = load_seg_config("configs/seg_base.yaml", ["train.include_empty=true", "loss.name=bce"])
    assert arm_b["train"]["include_empty"] is True and arm_b["loss"]["name"] == "bce"
    with pytest.raises(ValueError):
        load_seg_config("configs/seg_base.yaml", ["eval.threshold=0.4"])
    assert seg_out_of_range(load_seg_config("configs/seg_base.yaml", ["train.batch_size=32"]))


def test_run_id_is_not_silently_reused(tmp_path):
    log = tmp_path / "exp.md"
    log.write_text(
        "## Test-set evaluation log\n| date-time | run ID | model run evaluated | test set |\n|---|---|---|---|\n"
        "| t | P4-SEG-007 | x | internal_test (headline) |\n"
    )
    dirs = SegTrainDirs(
        models=tmp_path / "models",
        metrics=tmp_path / "metrics",
        predictions=tmp_path / "pred",
        logs=tmp_path / "logs",
        experiments_md=log,
    )
    assert _claim_run_id("P4-SEG-001", dirs, False) == "P4-SEG-001"
    (dirs.models / "P4-SEG-001" / "best.pt").write_text("x")
    with pytest.raises(FileExistsError):
        _claim_run_id("P4-SEG-001", dirs, False)
    assert _claim_run_id("P4-SEG-001", dirs, True) == "P4-SEG-001"
    with pytest.raises(PermissionError):
        _claim_run_id("P4-SEG-007", dirs, True)  # evaluated on a test set: never retrained
    with pytest.raises(ValueError):
        _claim_run_id("P3-CLS-001", dirs, True)
    assert _claim_run_id(None, dirs, False) == "P4-SEG-008"


# ------------------------------------------------------------------ real dev rows: what the trainer loads
@pytest.mark.data
@needs_data
@pytest.mark.parametrize("include_empty", [False, True])
def test_loaders_hold_only_dev_rows_and_val_is_the_same_for_both_arms(include_empty):
    cfg = load_seg_config(
        "configs/seg_base.yaml", ["train.num_workers=0", f"train.include_empty={str(include_empty).lower()}"]
    )
    d = build_seg_data(cfg, 0)
    meta = pd.read_parquet(
        repo_path(cfg["paths"]["metadata_parquet"]), columns=["basename", "role", "split"]
    ).set_index("basename")
    for ds in (d.train_ds, d.val_ds):
        assert (meta.loc[ds.basenames, "role"] == "dev").all() and (meta.loc[ds.basenames, "split"] == "train").all()
    forbidden = set(pd.read_csv(repo_path("data/processed/internal_test.csv"))["basename"])
    forbidden |= set(pd.read_csv(repo_path("data/processed/exclusions.csv"))["basename"])
    assert not forbidden & set(d.train_ds.basenames + d.val_ds.basenames)
    assert d.val_ds.basenames == fold_split(0)[1]["basename"].tolist()
    train_rows = fold_split(0)[0]
    n_tumor, n_no = int((train_rows["class_code"] != "no").sum()), int((train_rows["class_code"] == "no").sum())
    assert (d.info["train"]["tumor"], d.info["train"]["no_tumor"]) == (n_tumor, n_no if include_empty else 0)
    assert not set(d.train_ds.basenames) & set(d.val_ds.basenames)


@pytest.mark.data
@needs_data
def test_dataset_returns_a_binary_mask_of_the_image_size():
    cfg = load_seg_config("configs/seg_base.yaml", ["train.num_workers=0"])
    d = build_seg_data(cfg, 0)
    x, y, _ = d.val_ds[0]
    assert x.shape == (3, 256, 256) and y.shape == (1, 256, 256) and set(y.unique().tolist()) <= {0.0, 1.0}


# ------------------------------------------------------------------ G6 counterfactual image hook
def test_counterfactual_identity_returns_the_stored_image(tmp_path):
    img = np.random.default_rng(0).integers(0, 256, (256, 256), np.uint8)
    path = tmp_path / "z.png"
    cv2.imwrite(str(path), img)
    row = {"crop_x0": 0, "crop_x1": 300, "pad_left": 22, "pad_right": 22, "processed_z_path": str(path)}
    cf = resolution_counterfactual_from_raw(row, padded_side(row), None, cfg=load_config("configs/preprocess.yaml"))
    assert cf.identity and np.array_equal(cf.image, img)


@pytest.mark.data
@needs_data
def test_counterfactual_keeps_the_mask_geometry_on_a_dev_image():
    """Dev row only: the degraded copy has the processed image's shape, so the unchanged ground-truth mask still fits."""
    cfg = load_seg_config("configs/seg_base.yaml")
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]))
    val = fold_split(0)[1]
    names = val.loc[val["class_code"] != "no", "basename"].tolist()
    big = meta.set_index("basename").loc[names]
    name = big.index[int(np.argmax(big["orig_crop_side_px"].to_numpy()))]
    row = meta.set_index("basename", drop=False).loc[name]
    cf = resolution_counterfactual_from_raw(row, 344, None)
    mask = cv2.imread(str(repo_path(row["mask_path"])), cv2.IMREAD_GRAYSCALE)
    stored = cv2.imread(str(repo_path(row["processed_z_path"])), cv2.IMREAD_GRAYSCALE)
    assert not cf.identity and cf.image.shape == mask.shape == stored.shape and not np.array_equal(cf.image, stored)
    own = resolution_counterfactual_from_raw(row, padded_side(row), None)
    assert own.identity and np.array_equal(own.image, stored)
    x, identity, got = CounterfactualDataset([name], 344, None)[0]
    assert x.shape == (3, 256, 256) and not bool(identity) and got == name
