"""Tests for the P1.6 shortcut probes (grouped folds, test-audit gate, SMOTE inside folds only, thumbnails, metrics)."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from btmri.audit import probes
from btmri.audit.probe_features import (THUMB_COLS, assert_no_group_leak, grouped_folds, labels, load_thumbnails,
                                        probe_splits, thumbnail)
from btmri.audit.probe_smote import assert_validation_untouched, fold0_before_after, make_demo_pipeline
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/audit.yaml")
META = repo_path(CFG["metadata"]["parquet"])
CONF = repo_path(CFG["paths"]["processed_dir"]) / "label_conflicts.csv"
needs_data = pytest.mark.skipif(not (META.exists() and CONF.exists()), reason="run `make audit` first")


# ---------- grouped folds ----------
@pytest.mark.data
@needs_data
def test_real_folds_have_no_group_leak_and_no_conflicts():
    meta = pd.read_parquet(META).reset_index(drop=True)
    conf = pd.read_csv(CONF)
    tr, te = probe_splits(meta, conf)
    train_conflicts = set(conf.loc[conf["split"] == "train", "basename"])
    assert len(train_conflicts) == 4
    assert not (set(meta["basename"].iloc[tr]) & train_conflicts)             # the 4 train conflicts are absent
    assert set(meta["basename"].iloc[te]) >= set(conf.loc[conf["split"] == "test", "basename"])   # the 2 test ones stay
    assert (meta["split"].iloc[tr] == "train").all() and (meta["split"].iloc[te] == "test").all()
    y4 = labels(meta)["4class"][tr]
    groups = meta["dup_cluster_t1"].to_numpy()[tr]
    folds = grouped_folds(y4, groups)
    assert len(folds) == 5
    assert_no_group_leak(folds, groups)                                        # also asserted inside grouped_folds
    for k, (a, b) in enumerate(folds):                                         # explicit double check
        assert not (set(groups[a]) & set(groups[b])), f"fold {k}"


def test_group_leak_detector_fires():
    groups = np.array(["g1", "g1", "g2", "g2"])
    bad = [(np.array([0, 2]), np.array([1, 3])), (np.array([1, 3]), np.array([0, 2]))]   # g1 and g2 straddle both parts
    with pytest.raises(AssertionError):
        assert_no_group_leak(bad, groups)


def test_synthetic_grouped_folds_partition_rows():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(200), 3)
    y = np.repeat(rng.integers(0, 4, 200), 3)
    folds = grouped_folds(y, groups)
    assert sorted(np.concatenate([va for _, va in folds])) == list(range(600))


# ---------- official-test gate ----------
def test_official_test_path_refuses_without_flag(monkeypatch):
    monkeypatch.setattr(probes, "load_inputs", lambda cfg: pytest.fail("test data must not be loaded without the flag"))
    with pytest.raises(SystemExit) as e:
        probes.main(["--stage", "test"])
    assert e.value.code == 2
    probes.require_audit_flag("cv", False)                                     # the CV stage needs no flag
    probes.require_audit_flag("test", True)                                    # and the flag opens the test stage


def test_test_stage_refuses_to_overwrite_existing_audit(monkeypatch, tmp_path):
    cfg = dict(CFG)
    cfg["paths"] = {**CFG["paths"], "metrics_dir": str(tmp_path)}
    (tmp_path / probes.TEST_JSON).write_text("{}")
    monkeypatch.setattr(probes, "load_config", lambda p: cfg)
    monkeypatch.setattr(probes, "load_inputs", lambda c: pytest.fail("must refuse before reading data"))
    with pytest.raises(SystemExit) as e:
        probes.main(["--stage", "test", "--official-test-audit"])
    assert e.value.code == 2


# ---------- SMOTE only touches training rows ----------
def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.8).astype(int)                                      # 80% tumor, 20% no-tumor
    X = pd.DataFrame({"width": 512.0 - 30 * y + rng.normal(0, 5, n), "height": 512.0 + rng.normal(0, 5, n),
                      "jpeg_qt_chroma_mean": np.where(rng.random(n) < 0.3, np.nan, 13.9),
                      "jpeg_subsampling": rng.choice(["1", "2", "NA"], n)})
    return X, y


@pytest.mark.parametrize("method", ["none", "class_weight", "smote", "adasyn"])
@pytest.mark.parametrize("model", ["lr", "hgb"])
def test_oversampling_pipeline_leaves_validation_untouched(model, method):
    X, y = _toy()
    tr, va = np.arange(300), np.arange(300, 400)
    y_val_before = y[va].copy()
    pipe = make_demo_pipeline(model, method, X).fit(X.iloc[tr], y[tr])
    assert_validation_untouched(pipe, X.iloc[va], y[va])
    assert len(pipe.predict(X.iloc[va])) == 100
    assert (y[va] == y_val_before).all()                                       # validation labels/counts unchanged
    assert np.bincount(y[va]).tolist() == np.bincount(y_val_before).tolist()


def test_smote_balances_training_counts_only():
    X, y = _toy()
    tr = np.arange(300)
    c = fold0_before_after(X, y, tr)
    assert c["before"] == {"no_tumor": int((y[tr] == 0).sum()), "tumor": int((y[tr] == 1).sum())}
    assert c["smote"]["no_tumor"] == c["smote"]["tumor"] == c["before"]["tumor"]   # minority grown to the majority size
    assert abs(c["adasyn"]["no_tumor"] - c["adasyn"]["tumor"]) <= 3                # ADASYN is only approximately balanced


# ---------- thumbnails ----------
def test_thumbnail_shape_and_range(tmp_path):
    arr = (np.random.default_rng(1).random((90, 70, 3)) * 255).astype(np.uint8)
    p = tmp_path / "x.jpg"
    Image.fromarray(arr).save(p)
    t = thumbnail(p)
    assert t.shape == (64,) and t.min() >= 0.0 and t.max() <= 1.0
    meta = pd.DataFrame({"basename": ["x.jpg"], "rel_path": ["x.jpg"]})
    th = load_thumbnails(meta, tmp_path, tmp_path / "thumb.npy")
    assert th.shape == (1, 64) and len(THUMB_COLS) == 64
    assert np.allclose(th[0], t)
    assert load_thumbnails(meta, tmp_path, tmp_path / "thumb.npy").shape == (1, 64)   # cached path


def test_thumbnail_is_block_average_for_a_constant_image(tmp_path):
    Image.fromarray(np.full((64, 64), 128, np.uint8)).save(tmp_path / "c.png")
    assert np.allclose(thumbnail(tmp_path / "c.png"), 128 / 255, atol=1e-6)


@pytest.mark.data
@needs_data
def test_cached_thumbnails_cover_all_rows():
    p = repo_path("data/processed/thumb8.npy")
    if not p.exists():
        pytest.skip("thumbnail cache not built")
    arr = np.load(p)
    assert arr.shape == (6000, 64) and arr.min() >= 0 and arr.max() <= 1


# ---------- metrics against hand-computed values ----------
def test_task_metrics_binary_hand_example():
    y = np.array([0, 0, 0, 0, 1, 1])
    proba = np.array([[.9, .1], [.8, .2], [.4, .6], [.7, .3], [.2, .8], [.6, .4]])   # preds 0,0,1,0,1,0
    m = probes.task_metrics(y, proba, np.array([0, 1]), "binary")
    assert m["specificity"] == pytest.approx(0.75) and m["sensitivity"] == pytest.approx(0.5)
    assert m["balanced_accuracy"] == pytest.approx(0.625) and m["accuracy"] == pytest.approx(4 / 6)
    # AUC: positives scores .8,.4 vs negatives .1,.2,.6,.3 -> pairs won: (.8>all 4)=4, (.4>.1,.2,.3)=3 -> 7/8
    assert m["roc_auc"] == pytest.approx(7 / 8)


def test_task_metrics_subset_missing_class_gives_no_auc():
    y = np.array([1, 1, 1])
    proba = np.array([[.1, .9], [.3, .7], [.6, .4]])
    m = probes.task_metrics(y, proba, np.array([0, 1]), "binary")
    assert m["roc_auc"] is None and m["balanced_accuracy"] == pytest.approx(2 / 3)


def test_task_metrics_4class_perfect():
    y = np.array([0, 1, 2, 3])
    m = probes.task_metrics(y, np.eye(4), np.arange(4), "4class")
    assert m["balanced_accuracy"] == m["accuracy"] == m["macro_f1"] == m["roc_auc"] == 1.0


def test_config_grid_and_run_ids():
    keys = probes.config_keys()
    assert len(keys) == 12 and len(set(keys)) == 12
    assert [probes.test_run_id(i) for i in (0, 11)] == ["P1-PRB-002", "P1-PRB-013"]
