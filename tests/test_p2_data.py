"""P2.6 tests: loaders, transforms, sampling (CLAUDE.md L1, L2, L4, L6; D-008, D-010, D-013, D-019)."""

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from btmri.data.datasets import ClassificationDataset, PlaneDataset, SegmentationDataset, fold_split, read_gray3
from btmri.data.resolution_reference import build_reference
from btmri.data.sampling import class_weights, samples_seen_per_class, weighted_sampler
from btmri.data.splits import load_folds
from btmri.data.transforms import build_transform, resolution_perturbation_processed
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/preprocess.yaml")
ORDER = CFG["data"]["class_order"]
META = repo_path(CFG["paths"]["metadata_parquet"])
built = (
    META.exists()
    and (repo_path("data/processed") / "folds.csv").exists()
    and (repo_path("data/processed/crops_z/images")).exists()
)
real = pytest.mark.skipif(not built, reason="processed data not built")
ID = build_transform(CFG, train=False)


@pytest.fixture(scope="module")
def split():
    return fold_split(0)


@pytest.mark.data
@real
def test_class_order_is_strings():
    assert ORDER == ["gl", "me", "pi", "no"] and CFG["data"]["plane_order"] == ["ax", "co", "sa"]


@pytest.mark.data
@real
def test_datasets_yield_only_dev_basenames(split):
    tr, va = split
    test_names = set(pd.read_csv(repo_path("data/processed/internal_test.csv"))["basename"])  # list read only, no image
    meta = pd.read_parquet(META, columns=["basename", "split"])
    test_names |= set(meta[meta["split"] == "test"]["basename"])
    for ds in (
        ClassificationDataset(va, CFG, ID),
        PlaneDataset(va, CFG, ID),
        SegmentationDataset(va, CFG, ID, include_empty=True),
    ):
        assert not (set(ds.basenames) & test_names)
        assert set(ds.basenames) <= set(load_folds()["basename"])


@pytest.mark.data
@real
def test_non_dev_rows_are_refused():
    it = pd.read_csv(repo_path("data/processed/internal_test.csv")).head(3)
    with pytest.raises(PermissionError):
        ClassificationDataset(it, CFG, ID)


@pytest.mark.data
@real
def test_fold_split_is_dev_only_and_disjoint(split):
    tr, va = split
    assert set(tr["fold"]) == {1, 2, 3, 4} and set(va["fold"]) == {0}
    assert not set(tr["basename"]) & set(va["basename"]) and len(tr) + len(va) == len(load_folds())
    with pytest.raises(ValueError):
        fold_split(9)


@pytest.mark.data
@real
def test_plane_dataset_excludes_noisy(split):
    tr, _ = split
    ds = PlaneDataset(tr, CFG, ID)
    noisy = set(tr[tr["plane_label_noisy"].astype(bool)]["basename"])
    assert noisy and not (set(ds.basenames) & noisy) and len(ds) == len(tr) - len(noisy)
    x, y, b = ds[0]
    assert 0 <= y < 3


@pytest.mark.data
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


@pytest.mark.data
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
    assert (
        tuple(aff.rotate) == (-15, 15)
        and tuple(aff.scale["x"]) == (0.9, 1.1)
        and aff.border_mode == cv2.BORDER_CONSTANT
    )
    assert aff.mask_interpolation == cv2.INTER_NEAREST
    val_ops = build_transform(CFG, train=False).transforms
    assert [type(o).__name__ for o in val_ops] == ["Normalize", "ToTensorV2"]
    x = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    a, b = ID(image=x)["image"], ID(image=x)["image"]
    assert torch.equal(a, b)


def test_downscale_in_train_only_and_from_config():
    d = CFG["data"]["augment"]["downscale"]
    assert d == {"scale_min": 0.5, "scale_max": 1.0, "p": 0.4}
    ds = [o for o in build_transform(CFG, train=True).transforms if isinstance(o, A.Downscale)]
    assert len(ds) == 1 and tuple(ds[0].scale_range) == (0.5, 1.0) and ds[0].p == 0.4
    assert ds[0].interpolation_pair == {"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR}
    assert not any(isinstance(o, A.Downscale) for o in build_transform(CFG, train=False).transforms)
    bad = {**CFG, "data": {**CFG["data"], "augmentation": {**CFG["data"]["augmentation"], "extra": [{"name": "Nope"}]}}}
    with pytest.raises(ValueError):
        build_transform(bad, train=True)


def _synthetic_head(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Black background, textured bright ellipse (the 'head') and a disc mask inside it."""
    rng = np.random.default_rng(seed)
    g = np.zeros((256, 256), np.uint8)
    cv2.ellipse(g, (128, 128), (90, 105), 0, 0, 360, 120, -1)
    g[g > 0] = np.clip(g[g > 0].astype(int) + rng.integers(-40, 40, int((g > 0).sum())), 1, 255).astype(np.uint8)
    mask = np.zeros((256, 256), np.uint8)
    cv2.circle(mask, (120, 130), 25, 1, -1)
    return np.repeat(g[:, :, None], 3, axis=2), mask


def test_zeros_after_geometric_step_stay_zero_over_50_draws():
    """Brightness/contrast and Downscale must never lift the black background (re-zeroing step); Downscale forced on (p = 1) in half the draws."""
    img, mask = _synthetic_head()
    for p_down in (CFG["data"]["augment"]["downscale"]["p"], 1.0):
        cfg = {
            **CFG,
            "data": {
                **CFG["data"],
                "augment": {"downscale": {**CFG["data"]["augment"]["downscale"], "p": p_down}},
                "augmentation": {
                    **CFG["data"]["augmentation"],
                    "brightness_contrast": {**CFG["data"]["augmentation"]["brightness_contrast"], "p": 1.0},
                },
            },
        }
        t = build_transform(cfg, train=True)
        t.set_random_seed(7)
        lifted = 0
        for _ in range(25):
            out, m, zero = t.augment(img, mask)
            assert zero.any() and (out[zero] == 0).all() and out.shape == img.shape and m.shape == mask.shape
            lifted += int(((t.photometric(image=img.copy())["image"] != 0) & (img == 0)).any())
        assert lifted > 0 or p_down < 1.0  # sanity: without re-zeroing the photometric ops WOULD lift the background


@pytest.mark.data
@real
def test_zero_preserved_on_real_dev_image(split):
    tr, _ = split
    ds = ClassificationDataset(tr.head(8), CFG, ID)
    t = build_transform(CFG, train=True)
    t.set_random_seed(3)
    for i in range(len(ds)):
        img = read_gray3(ds.paths.at[i, "img"])
        for _ in range(5):
            out, _, zero = t.augment(img)
            assert (out[zero] == 0).all()


def test_resolution_perturbation_processed_properties():
    img, _ = _synthetic_head()
    g = img[:, :, 0]
    out = resolution_perturbation_processed(g, 128)
    assert out.shape == (256, 256) and out.dtype == np.uint8 and (out[g == 0] == 0).all()
    assert resolution_perturbation_processed(g, 256) is g and np.array_equal(
        resolution_perturbation_processed(g, 344), g
    )
    cb = (100 + ((np.indices((256, 256)).sum(0)) % 2) * 100).astype(
        np.uint8
    )  # pixel checkerboard 100/200 (no zeros) = maximal high frequency
    cb[:40] = 0
    cf = resolution_perturbation_processed(cb, 100)

    def hf(a):
        # mean horizontal gradient below the zero band
        return float(np.abs(np.diff(a.astype(float), axis=1))[60:].mean())

    assert hf(cf) < 0.25 * hf(cb) and (cf[:40] == 0).all()  # energy drops, zero band preserved
    assert resolution_perturbation_processed(np.repeat(g[:, :, None], 3, 2), 128).shape == (256, 256, 3)


@pytest.mark.data
@real
def test_orig_crop_side_matches_scale_and_bins_complete():
    m = pd.read_parquet(META, columns=["orig_crop_side_px", "orig_side_bin", "scale"])
    assert (m["orig_crop_side_px"] - np.round(256 / m["scale"].astype(float))).abs().max() <= 1
    assert set(m["orig_side_bin"].astype(str)) == {"Q1", "Q2", "Q3", "Q4"}


@pytest.mark.data
@real
def test_resolution_reference_is_dev_only():
    import json

    j = json.loads(repo_path("reports/metrics/p2_resolution_reference.json").read_text())
    assert j["run_id"] == "P2-PRE-007" and j["metrics"]["n_dev"] == len(load_folds())
    meta = pd.read_parquet(META, columns=["basename", "class_code", "orig_crop_side_px", "role"])
    dev = meta[meta["basename"].isin(set(load_folds()["basename"]))]
    assert (dev["role"].astype(str) == "dev").all()
    # a reference rebuilt from DEV rows reproduces the JSON; one rebuilt from all rows would differ (test rows enter the median)
    ref = build_reference(dev)
    assert ref["counterfactual_target_side_px"] == j["metrics"]["counterfactual_target_side_px"]
    assert ref["scale_bins"]["inner_edges_px"] == j["metrics"]["scale_bins"]["inner_edges_px"]
    names = set(pd.read_csv(repo_path("data/processed/internal_test.csv"))["basename"]) | set(
        meta[meta["role"].astype(str) != "dev"]["basename"]
    )
    assert not names & set(dev["basename"])  # lists only, no image read
    assert CFG["data"]["resolution_reference"]["counterfactual_target_side_px"] == ref["counterfactual_target_side_px"]
    assert sum(sum(v.values()) for v in j["metrics"]["scale_bins"]["per_class_counts"].values()) == len(load_folds())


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
        painted = ch > (ch.min() + ch.max()) / 2  # brightness/contrast move levels; mid-level threshold finds the disc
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


@pytest.mark.data
@real
def test_class_weights_use_train_rows_only(split):
    tr, va = split
    w_tr = class_weights(tr, ORDER)
    n = tr["class_code"].value_counts().reindex(ORDER).to_numpy(float)
    assert np.allclose(w_tr.numpy(), (1 / n) / (1 / n).sum() * 4)
    assert not torch.allclose(w_tr, class_weights(pd.concat([tr, va]), ORDER), atol=1e-9)  # val rows would change them


@pytest.mark.data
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
    assert np.abs(shares - 0.25).max() < 0.03  # near-uniform draws from a 22-29% imbalanced set


# ------------------------------------------------------------------ P2.6b-fix1: raw-space counterfactual, validity record, worker seeding
from btmri.data.counterfactual import padded_side, render_from_raw, resolution_counterfactual_from_raw  # noqa: E402
from btmri.preprocessing.zero_background import zero_background  # noqa: E402
from btmri.utils.seed import make_loader, seed_worker  # noqa: E402

CF = CFG["data"]["resolution_reference"]["counterfactual"]


def _dev_meta_rows(n: int, seed: int = 1) -> list[pd.Series]:
    meta = pd.read_parquet(META).set_index("basename")
    names = load_folds().sample(n, random_state=seed)["basename"]
    return [meta.loc[b] for b in names]


@pytest.mark.data
@real
def test_cf_config_matches_reference_json():
    import json

    j = json.loads(repo_path("reports/metrics/p2_resolution_reference.json").read_text())
    assert CF["space"] == "raw" and CF["target_side"] == j["metrics"]["counterfactual_target_side_px"]
    assert CF["variants"] == {"A1": {"jpeg_quality": None}, "A2": {"jpeg_quality": 90}}


@pytest.mark.data
@real
def test_raw_render_with_own_side_equals_standard_image():
    """Target = the image's own padded side: the full raw path (no shortcut) must reproduce the stored zeroed image (max |diff| <= 1) on 20 dev images."""
    for r in _dev_meta_rows(20):
        out = render_from_raw(r, padded_side(r), None, CFG)
        ref = cv2.imread(str(repo_path(r["processed_z_path"])), cv2.IMREAD_GRAYSCALE)
        assert out.shape == ref.shape and np.abs(out.astype(int) - ref.astype(int)).max() <= 1


@pytest.mark.data
@real
def test_counterfactual_variants_shape_dtype_and_zero_background():
    target = CF["target_side"]
    rows = [r for r in _dev_meta_rows(30, seed=2) if padded_side(r) > target][:6]
    assert rows
    for r in rows:
        std = cv2.imread(str(repo_path(r["processed_z_path"])), cv2.IMREAD_GRAYSCALE)
        for q in (None, 90):
            res = resolution_counterfactual_from_raw(r, target, q, CFG)
            assert res.identity is False and res.image.shape == (256, 256) and res.image.dtype == np.uint8
            assert np.array_equal(
                zero_background(res.image, 10, CFG["standardize"]["threshold"], CFG["standardize"]["morph_kernel"]),
                res.image,
            )  # nothing outside the dilated head
            assert (res.image == 0).mean() > 0.1 and not np.array_equal(
                res.image, std
            )  # real change, background still black
    r = rows[0]
    assert not np.array_equal(
        resolution_counterfactual_from_raw(r, target, None, CFG).image,
        resolution_counterfactual_from_raw(r, target, 90, CFG).image,
    )


@pytest.mark.data
@real
def test_identity_flag_when_side_not_above_target():
    meta = pd.read_parquet(META).set_index("basename")
    dev = meta.loc[load_folds()["basename"]]
    small = dev[(dev["orig_crop_side_px"] <= CF["target_side"])].iloc[0]
    res = resolution_counterfactual_from_raw(small, CF["target_side"], 90, CFG)
    ref = cv2.imread(str(repo_path(small["processed_z_path"])), cv2.IMREAD_GRAYSCALE)
    assert res.identity is True and np.array_equal(res.image, ref)
    big = dev[dev["orig_crop_side_px"] > CF["target_side"]].iloc[0]
    assert resolution_counterfactual_from_raw(big, CF["target_side"], None, CFG).identity is False
    assert (
        resolution_counterfactual_from_raw(big, int(big["orig_crop_side_px"]), None, CFG).identity is True
    )  # side == target -> identity


@pytest.mark.data
@real
def test_validity_record_is_dev_only_and_complete():
    import json

    j = json.loads(repo_path("reports/metrics/p2_counterfactual_validity.json").read_text())
    assert (
        j["run_id"] == "P2-PRB-008" and j["metrics"]["verdict"] and j["metrics"]["target_side_px"] == CF["target_side"]
    )
    pred = pd.read_parquet(repo_path("reports/metrics/p2_counterfactual_validity_predictions.parquet"))
    dev = load_folds()
    meta = pd.read_parquet(META, columns=["basename", "role", "split"])
    forbidden = set(pd.read_csv(repo_path("data/processed/internal_test.csv"))["basename"]) | set(
        meta[meta["role"].astype(str) != "dev"]["basename"]
    )  # lists only
    assert set(pred["basename"]) <= set(dev["basename"]) and not set(pred["basename"]) & forbidden
    tumor = dev[dev["class_code"] != "no"]
    assert (
        set(pred["basename"]) == set(tumor["basename"])
        and set(pred["model"]) == {"hgb", "lr"}
        and set(pred["variant"]) == {"A1", "A2"}
    )
    assert j["metrics"]["n_tumor_dev"] == len(tumor)
    # every image was predicted by the probe fitted WITHOUT its fold (out-of-fold), and no group spans the two sides
    fold_of = dev.set_index("basename")["fold"]
    assert (pred["fold"].to_numpy() == fold_of.loc[pred["basename"]].to_numpy()).all()
    assert not (set(dev[dev["fold"] != 0]["split_group"]) & set(dev[dev["fold"] == 0]["split_group"]))


class _AugDs(torch.utils.data.Dataset):
    """Always returns the augmentation of the SAME image, so equal indices expose only the random stream of the worker."""

    def __init__(self):
        self.transform = A.Compose(
            [A.HorizontalFlip(p=0.5), A.Affine(rotate=(-15, 15), p=1.0), A.RandomBrightnessContrast(p=1.0)]
        )
        self.img = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)

    def __len__(self) -> int:
        return 8

    def __getitem__(self, i: int):
        return torch.from_numpy(self.transform(image=self.img)["image"].copy())


def _batches(seed: int, nw: int = 2) -> list[torch.Tensor]:
    dl = make_loader(
        _AugDs(), batch_size=1, shuffle=False, seed=seed, num_workers=nw, pin_memory=False, persistent_workers=False
    )
    return list(dl)


def test_workers_draw_different_augmentations_and_runs_repeat():
    a, b = _batches(42), _batches(42)
    assert all(torch.equal(x, y) for x, y in zip(a, b))  # same seed -> identical batches
    # batch_size 1, 2 workers: batches alternate worker 0, 1, 0, 1 ... and every batch shows the same image
    assert not torch.equal(a[0], a[1]) and not torch.equal(a[2], a[3])  # different workers, same image
    assert not torch.equal(a[0], a[2])  # same worker, consecutive draws
    assert not all(torch.equal(x, y) for x, y in zip(a, _batches(43)))  # another seed -> another stream


def test_seed_worker_is_exported_and_old_name_kept():
    from btmri.utils import seed as S

    assert S.worker_init_fn is seed_worker and callable(make_loader)
