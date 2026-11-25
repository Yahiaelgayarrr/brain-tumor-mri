"""P2.6 tests: loaders, transforms, sampling (CLAUDE.md L1, L2, L4, L6; D-008, D-010, D-013, D-019)."""
import albumentations as A
import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from btmri.data.datasets import ClassificationDataset, PlaneDataset, SegmentationDataset, fold_split
from btmri.data.sampling import class_weights, samples_seen_per_class, weighted_sampler
from btmri.data.splits import load_folds
from btmri.data.transforms import build_transform
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/preprocess.yaml")
ORDER = CFG["data"]["class_order"]
META = repo_path(CFG["paths"]["metadata_parquet"])
built = META.exists() and (repo_path("data/processed") / "folds.csv").exists() and (repo_path("data/processed/crops_z/images")).exists()
real = pytest.mark.skipif(not built, reason="processed data not built")
ID = build_transform(CFG, train=False)


@pytest.fixture(scope="module")
def split():
    return fold_split(0)


@real
def test_class_order_is_strings():
    assert ORDER == ["gl", "me", "pi", "no"] and CFG["data"]["plane_order"] == ["ax", "co", "sa"]


@real
def test_datasets_yield_only_dev_basenames(split):
    tr, va = split
    test_names = set(pd.read_csv(repo_path("data/processed/internal_test.csv"))["basename"])  # list read only, no image
    meta = pd.read_parquet(META, columns=["basename", "split"])
    test_names |= set(meta[meta["split"] == "test"]["basename"])
    for ds in (ClassificationDataset(va, CFG, ID), PlaneDataset(va, CFG, ID), SegmentationDataset(va, CFG, ID, include_empty=True)):
        assert not (set(ds.basenames) & test_names)
        assert set(ds.basenames) <= set(load_folds()["basename"])


@real
def test_non_dev_rows_are_refused():
    it = pd.read_csv(repo_path("data/processed/internal_test.csv")).head(3)
    with pytest.raises(PermissionError):
        ClassificationDataset(it, CFG, ID)


@real
def test_fold_split_is_dev_only_and_disjoint(split):
    tr, va = split
    assert set(tr["fold"]) == {1, 2, 3, 4} and set(va["fold"]) == {0}
    assert not set(tr["basename"]) & set(va["basename"]) and len(tr) + len(va) == len(load_folds())
    with pytest.raises(ValueError):
        fold_split(9)


@real
def test_plane_dataset_excludes_noisy(split):
    tr, _ = split
    ds = PlaneDataset(tr, CFG, ID)
    noisy = set(tr[tr["plane_label_noisy"].astype(bool)]["basename"])
    assert noisy and not (set(ds.basenames) & noisy) and len(ds) == len(tr) - len(noisy)
    x, y, b = ds[0]
    assert 0 <= y < 3


@real
def test_include_empty_masks_are_all_zero(split):
    _, va = split
    ds = SegmentationDataset(va, CFG, ID, include_empty=True)
    no_idx = [i for i, c in enumerate(ds.rows["class_code"]) if c == "no"]
    assert no_idx and len(ds) == len(va)
    for i in no_idx[:10]:
        assert ds[i][1].sum().item() == 0
    tumor_only = SegmentationDataset(va, CFG, ID, include_empty=False)
    assert len(tumor_only) == int((va["class_code"] != "no").sum())
    i = 0
    x, m, _ = tumor_only[i]
    assert m.shape == (1, 256, 256) and set(torch.unique(m).tolist()) <= {0.0, 1.0} and m.sum() > 0


@real
def test_sample_has_no_metadata(split):
    _, va = split
    for ds in (ClassificationDataset(va, CFG, ID), PlaneDataset(va, CFG, ID), SegmentationDataset(va, CFG, ID)):
        s = ds[0]
        assert len(s) == 3 and isinstance(s[2], str) and s[0].shape == (3, 256, 256) and s[0].dtype == torch.float32
        assert isinstance(s[1], (int, torch.Tensor))


def test_no_vertical_flip_and_val_has_no_random_op():
    ops = build_transform(CFG, train=True).transforms
    assert any(isinstance(o, A.HorizontalFlip) for o in ops) and not any(isinstance(o, A.VerticalFlip) for o in ops)
    aff = next(o for o in ops if isinstance(o, A.Affine))
    assert tuple(aff.rotate) == (-15, 15) and tuple(aff.scale["x"]) == (0.9, 1.1) and aff.border_mode == cv2.BORDER_CONSTANT
    assert aff.mask_interpolation == cv2.INTER_NEAREST
    val_ops = build_transform(CFG, train=False).transforms
    assert [type(o).__name__ for o in val_ops] == ["Normalize", "ToTensorV2"]
    x = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    a, b = ID(image=x)["image"], ID(image=x)["image"]
    assert torch.equal(a, b)


def test_extra_ops_come_from_config_only():
    cfg = {**CFG, "data": {**CFG["data"], "augmentation": {**CFG["data"]["augmentation"],
                                                           "extra": [{"name": "Downscale", "scale_range": [0.5, 1.0], "p": 0.4}]}}}
    assert any(isinstance(o, A.Downscale) for o in build_transform(cfg, train=True).transforms)
    cfg["data"]["augmentation"]["extra"] = [{"name": "Nope"}]
    with pytest.raises(ValueError):
        build_transform(cfg, train=True)


def test_mask_alignment_iou_over_50_draws():
    """Paint a disc into image channel 0 and the same disc into the mask; after augmentation both must still coincide (IoU >= 0.98)."""
    t = build_transform(CFG, train=True)
    t.set_random_seed(42)
    img = np.zeros((256, 256, 3), np.uint8)
    mask = np.zeros((256, 256), np.uint8)
    cv2.circle(img, (110, 140), 45, (255, 255, 255), -1)
    cv2.circle(mask, (110, 140), 45, 1, -1)
    ious = []
    for _ in range(50):
        out = t(image=img, mask=mask)
        ch = out["image"][0].numpy()
        painted = ch > (ch.min() + ch.max()) / 2     # brightness/contrast move levels; mid-level threshold finds the disc
        m = out["mask"].numpy() > 0
        ious.append((painted & m).sum() / max((painted | m).sum(), 1))
    assert min(ious) >= 0.98, min(ious)


def _rows(counts: dict) -> pd.DataFrame:
    return pd.DataFrame({"class_code": sum(([c] * n for c, n in counts.items()), [])})


def test_class_weights_documented_normalization():
    w = class_weights(_rows({"gl": 100, "me": 200, "pi": 300, "no": 400}), ORDER)
    assert w.sum().item() == pytest.approx(4.0)
    inv = np.array([1 / 100, 1 / 200, 1 / 300, 1 / 400])
    assert np.allclose(w.numpy(), inv / inv.sum() * 4)
    assert torch.allclose(class_weights(_rows({c: 50 for c in ORDER}), ORDER), torch.ones(4))
    with pytest.raises(ValueError):
        class_weights(_rows({"gl": 5, "me": 5}), ORDER)


@real
def test_class_weights_use_train_rows_only(split):
    tr, va = split
    w_tr = class_weights(tr, ORDER)
    n = tr["class_code"].value_counts().reindex(ORDER).to_numpy(float)
    assert np.allclose(w_tr.numpy(), (1 / n) / (1 / n).sum() * 4)
    assert not torch.allclose(w_tr, class_weights(pd.concat([tr, va]), ORDER), atol=1e-9)  # val rows would change them


@real
def test_sampler_length_and_balance(split):
    tr, _ = split
    ds = ClassificationDataset(tr, CFG, ID)
    s = weighted_sampler(tr, ORDER, seed=42)
    assert len(s) == len(ds)
    loader = torch.utils.data.DataLoader(ds, batch_size=32, sampler=s)
    seen = samples_seen_per_class(loader, 3, 4)
    assert seen.shape == (3, 4) and (seen.sum(axis=1) == len(ds)).all()
    shares = seen.sum(0) / seen.sum()
    assert np.abs(shares - 0.25).max() < 0.03     # near-uniform draws from a 22-29% imbalanced set
