"""L1/L3: what the trainer actually loads contains no internal-test, official-test or excluded image, in every fold.
Only id lists are compared; no image of a test set is opened."""

import numpy as np
import pandas as pd
import pytest

from btmri.data.datasets import fold_split
from btmri.train.data import build_data, subsample_groups
from btmri.utils.config import load_run_config
from btmri.utils.metrics_io import repo_path

built = all(
    repo_path(f"data/processed/{f}").exists()
    for f in ("folds.csv", "metadata.parquet", "internal_test.csv", "exclusions.csv")
)
pytestmark = pytest.mark.skipif(not built, reason="processed data not built")
pytestmark = [pytestmark, pytest.mark.data]


@pytest.fixture(scope="module")
def forbidden() -> set[str]:
    meta = pd.read_parquet(repo_path("data/processed/metadata.parquet"), columns=["basename", "split"])
    out = set(pd.read_csv(repo_path("data/processed/internal_test.csv"))["basename"])
    out |= set(meta[meta["split"] == "test"]["basename"])
    out |= set(pd.read_csv(repo_path("data/processed/exclusions.csv"))["basename"])
    assert len(out) > 1000
    return out


@pytest.mark.parametrize("config", ["configs/cls_base.yaml", "configs/plane.yaml"])
@pytest.mark.parametrize("fold", range(5))
def test_loaders_never_contain_forbidden_ids(config, fold, forbidden):
    cfg = load_run_config(config, ["train.num_workers=0"])
    d = build_data(cfg, fold)
    folds = pd.read_csv(repo_path("data/processed/folds.csv")).set_index("basename")
    for loader in (d.train_loader, d.val_loader, d.train_eval_loader):
        assert not set(loader.dataset.basenames) & forbidden
    train, val = set(d.train_ds.basenames), set(d.val_ds.basenames)
    assert not train & val
    assert not set(folds.loc[list(train), "split_group"]) & set(folds.loc[list(val), "split_group"])
    assert (folds.loc[list(val), "fold"] == fold).all() and (folds.loc[list(train), "fold"] != fold).all()
    if cfg["task"] == "plane":
        for names in (train, val):
            assert not folds.loc[list(names), "plane_label_noisy"].astype(bool).any()
        assert d.info["n_val"] + d.info["n_val_dropped_plane_noisy"] == int((folds["fold"] == fold).sum())
    else:
        assert d.info["n_val"] == int((folds["fold"] == fold).sum())


def test_class_weights_and_sampler_use_training_rows_only():
    cfg = load_run_config("configs/cls_base.yaml", ["train.num_workers=0", "train.imbalance=weighted_sampler"])
    d = build_data(cfg, 0)
    n = np.bincount(d.train_ds.labels, minlength=4).astype(float)
    assert list(d.info["train_class_counts"].values()) == n.astype(int).tolist()
    assert np.allclose(d.class_weights.numpy(), (1 / n) / (1 / n).sum() * 4)
    assert d.train_loader.sampler.num_samples == len(d.train_ds)


@pytest.mark.parametrize("fraction", [0.10, 0.25, 0.50])
def test_train_fraction_keeps_whole_groups_and_every_class_on_fold0(fraction):
    """Learning curve (P3.4): the subset is part of fold-0 train, no split group is cut, every class is present."""
    full, _ = fold_split(0)
    sub = subsample_groups(full, fraction, "class_code", 42)
    assert set(sub["basename"]) <= set(full["basename"])
    assert int(full["split_group"].isin(set(sub["split_group"])).sum()) == len(sub)
    assert set(sub["class_code"]) == set(full["class_code"])
    assert abs(len(sub) / len(full) - fraction) < 0.02
