"""P2.5 tests: shortcut probes on processed images (D-004 amendment A9, CLAUDE.md L1, L2, L4, L5, L7).

Synthetic tests always run; real-data tests run on the files `python -m btmri.audit.probes_p2 --stage features|cv` writes.
"""

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from btmri.audit import features_p2 as F
from btmri.audit import probes_p2 as P
from btmri.audit.probes import make_probe
from btmri.utils.metrics_io import load_config, repo_path

CFG = load_config("configs/preprocess.yaml")
PCFG = CFG["probes_p2"]
MDIR = repo_path(CFG["paths"]["metrics_dir"])
FEATS = repo_path(PCFG["features_parquet"])
CV_JSON, CV_PRED = MDIR / PCFG["cv_json"], MDIR / PCFG["cv_predictions"]
TEST_JSON, TEST_PRED = MDIR / PCFG["test_json"], MDIR / PCFG["test_predictions"]
FOLDS, INTERNAL = repo_path("data/processed/folds.csv"), repo_path("data/processed/internal_test.csv")
have_feats = FEATS.exists() and FOLDS.exists() and INTERNAL.exists()
real = pytest.mark.skipif(not have_feats, reason="run `python -m btmri.audit.probes_p2 --stage features` first")
have_cv = have_feats and CV_JSON.exists() and CV_PRED.exists()
real_cv = pytest.mark.skipif(not have_cv, reason="run `python -m btmri.audit.probes_p2 --stage cv` first")


# ------------------------------------------------------------------ feature functions on synthetic images
def _blocky(n: int = 64, seed: int = 0, noise: float = 0.5) -> np.ndarray:
    """Every 8x8 block is one random constant (what a heavy JPEG leaves behind), plus a little pixel noise."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(40, 200, (n // 8, n // 8)).astype(np.float64)
    return np.kron(blocks, np.ones((8, 8))) + rng.normal(0, noise, (n, n))


def _ratios(img: np.ndarray, period: float = 8, phase: float = 0) -> dict:
    valid = np.ones(img.shape, bool)
    return F.blockiness(
        img, valid, F.grid_boundaries(img.shape[1], period, phase), F.grid_boundaries(img.shape[0], period, phase)
    )


def test_grid_boundaries_sit_between_pixels_7_8():
    assert F.grid_boundaries(32, 8, 0).tolist() == [7, 15, 23]  # difference d[7] = |I[8] - I[7]|
    assert F.grid_boundaries(10, 5.12, 0.0).tolist() == [4, 9] or F.grid_boundaries(10, 5.12, 0.0).tolist() == [4]


def test_pure_8x8_blocky_image_has_ratio_far_above_1_5():
    r = _ratios(_blocky())
    assert r["h"] > 1.5 and r["v"] > 1.5 and r["all"] > 1.5


def test_smooth_image_has_ratio_about_one():
    yy, xx = np.mgrid[0:64, 0:64]
    r = _ratios(2.0 * xx + 3.0 * yy)
    assert r["all"] == pytest.approx(1.0, abs=1e-6)


def test_blockiness_respects_the_valid_mask():
    img = _blocky()
    valid = np.zeros(img.shape, bool)  # nothing inside the brain -> undefined, not a number
    r = F.blockiness(img, valid, F.grid_boundaries(64, 8, 0), F.grid_boundaries(64, 8, 0))
    assert np.isnan(r["all"])


def test_projected_grid_follows_crop_box_and_scale():
    """Raw blocky image, crop box offset (3, 5), resized by 2/3: the PROJECTED grid must see the blocks, a shifted grid must not."""
    raw = _blocky(128, seed=1)
    x0, y0, side, out = 3, 5, 96, 64
    crop = raw[y0 : y0 + side, x0 : x0 + side]
    proc = cv2.resize(crop, (out, out), interpolation=cv2.INTER_AREA)
    row = {"crop_x0": x0, "crop_y0": y0, "pad_left": 0, "pad_top": 0, "scale": out / side}
    px, phx = F.projected_phase(x0, 0, row["scale"])
    py, phy = F.projected_phase(y0, 0, row["scale"])
    ok = F.blockiness(proc, np.ones(proc.shape, bool), F.grid_boundaries(out, px, phx), F.grid_boundaries(out, py, phy))
    bad = F.blockiness(
        proc,
        np.ones(proc.shape, bool),
        F.grid_boundaries(out, px, phx + px / 2),
        F.grid_boundaries(out, py, phy + py / 2),
    )
    assert ok["all"] > 1.3 and ok["all"] > bad["all"] + 0.2


def test_all_zero_background_has_zero_fraction_one():
    gray = np.zeros((64, 64), np.uint8)
    f = F.background_features(gray, np.zeros(gray.shape, bool))  # nothing is brain -> everything is background
    assert f["bg_zero_frac"] == 1.0 and f["bg_le2_frac"] == 1.0 and f["bg_mean"] == 0.0 and f["bg_lap_mad"] == 0.0
    assert all(f[f"bg_bin_{a}_{b}"] == 0.0 for a, b in F.BG_BINS)


def test_background_features_only_look_outside_the_dilated_mask():
    gray = np.zeros((64, 64), np.uint8)
    gray[20:44, 20:44] = 200  # bright "brain"
    brain = F.brain_mask(gray, 20, 5)
    dil = F.dilate_mask(brain, 10)
    f = F.background_features(gray, dil)
    assert f["bg_zero_frac"] == 1.0 and f["bg_mean"] == 0.0  # no brain pixel leaks into the background statistics
    assert (~dil).sum() < (~brain).sum()


def test_brain_mask_fills_holes_and_dilation_grows_it():
    gray = np.zeros((80, 80), np.uint8)
    cv2.circle(gray, (40, 40), 30, 150, -1)
    cv2.circle(gray, (40, 40), 8, 0, -1)  # dark "ventricle"
    m = F.brain_mask(gray, 20, 5)
    assert m[40, 40] and not m[2, 2]
    assert F.dilate_mask(m, 5).sum() > m.sum()


def test_png_header_reads_ihdr(tmp_path):
    img = np.zeros((30, 20), np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), img)
    h = F.png_header(tmp_path / "a.png")
    assert (h["png_width"], h["png_height"], h["png_bit_depth"], h["png_color_type"]) == (20, 30, 8, 0)


def test_feature_rows_never_returns_internal_test():
    meta = pd.DataFrame(
        {
            "basename": list("abcdef"),
            "role": ["dev", "internal_test", "official_test", "excluded", "dropped_duplicate", "internal_test"],
        }
    )
    assert set(F.feature_rows(meta)["role"]) == {"dev", "official_test"}
    assert F.ALLOWED_ROLES == ("dev", "official_test")


# ------------------------------------------------------------------ L4: fitted parts live inside Pipelines, fitted on training rows only
def test_every_fit_call_in_probes_p2_is_a_pipeline_or_a_dummy():
    src = (Path(P.__file__)).read_text().splitlines()
    fits = [ln for ln in src if re.search(r"\.fit\(", ln) and not ln.strip().startswith(("#", '"""'))]
    assert fits, "expected fit calls"
    for ln in fits:
        assert "make_probe(" in ln or "DummyClassifier(" in ln, f"bare fit outside a Pipeline: {ln.strip()}"
    assert "StandardScaler(" not in "\n".join(src) and "SimpleImputer(" not in "\n".join(src)


def test_probe_is_a_pipeline_and_scaler_sees_training_rows_only():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(0, 1, (200, 3)), columns=list("abc"))
    X.iloc[100:] += 5.0  # validation rows have a very different mean
    y = (rng.random(200) > 0.5).astype(int)
    tr, va = np.arange(100), np.arange(100, 200)
    for model in P.MODELS:
        pipe = make_probe(model, X)
        assert isinstance(pipe, Pipeline) and isinstance(pipe.named_steps["prep"], ColumnTransformer)
    lr = make_probe("lr", X).fit(X.iloc[tr], y[tr])
    scaler = lr.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
    assert np.allclose(scaler.mean_, X.iloc[tr].mean().to_numpy()) and not np.allclose(
        scaler.mean_, X.mean().to_numpy()
    )
    assert va.size == 100


def test_cv_one_covers_every_row_exactly_once_and_constant_features_give_chance():
    rng = np.random.default_rng(1)
    n = 300
    fold = np.arange(n) % 5
    y = np.where(rng.random(n) > 0.6, 1, 0)
    X = pd.DataFrame({"const": np.ones(n)})
    pairs = P.fold_pairs(fold, 5)
    pf, oof, classes = P.cv_one(X, y, "lr", pairs, "binary")
    assert oof.shape == (n, 2) and not np.isnan(oof).any() and list(classes) == [0, 1]
    assert np.mean([f["balanced_accuracy"] for f in pf]) == pytest.approx(0.5)


# ------------------------------------------------------------------ gates (L5)
def test_official_stage_refuses_without_flag_or_failed_criterion(tmp_path, capsys):
    """The gate reads ``criterion_a12`` (A12: the audit needs the redefined criterion (ii*) to pass; the A9 verdicts are history)."""
    with pytest.raises(SystemExit):
        P.require_audit_flag("test", False)
    P.require_audit_flag("cv", False)  # other stages need no flag
    fake = {"paths": {"metrics_dir": str(tmp_path)}, "probes_p2": {"cv_json": "cv.json"}}
    (tmp_path / "cv.json").write_text(
        json.dumps({"metrics": {"criterion_zeroed": {"pass": True}}})
    )  # an old A9 pass is NOT enough
    with pytest.raises(SystemExit):
        P.require_criterion_pass(fake)
    (tmp_path / "cv.json").write_text(
        json.dumps({"metrics": {"criterion_a12": {"pass": False, "binary": {"max": 0.9}, "four_class": {"max": 0.7}}}})
    )
    with pytest.raises(SystemExit):
        P.require_criterion_pass(fake)
    (tmp_path / "cv.json").write_text(
        json.dumps({"metrics": {"criterion_a12": {"pass": True, "binary": {"max": 0.5}, "four_class": {"max": 0.3}}}})
    )
    assert P.require_criterion_pass(fake)["pass"] is True


def test_audit_guard_refuses_a_second_run(tmp_path):
    """One scoring per configuration (L5): an existing audit JSON OR predictions file stops the stage; there is no override flag."""
    j, pr = tmp_path / "audit.json", tmp_path / "pred.parquet"
    P.require_fresh_audit(j, pr)  # nothing exists -> fine
    j.write_text("{}")
    with pytest.raises(SystemExit):
        P.require_fresh_audit(j, pr)
    j.unlink()
    pr.write_text("x")
    with pytest.raises(SystemExit):
        P.require_fresh_audit(j, pr)
    import inspect

    assert "rebuild" not in inspect.getsource(P.main).lower(), "no override flag may exist"


def test_makefile_guard_refuses_when_audit_exists():
    mk = Path(__file__).resolve().parents[1].joinpath("Makefile").read_text()
    blk = mk.split("probes-p2-test:")[1].split("\n\n")[0]
    assert "p2_probe_test_audit.json" in blk and "exit 1" in blk, (
        "make probes-p2-test must refuse when the audit JSON exists"
    )


def test_a12_criterion_feature_list_excludes_every_projected_grid_feature():
    cols = set(F.FEATURE_SETS["ii_a12"])
    assert not cols & set(F.JPEG_PROJ_COLS) and not any(c.startswith("blk_proj") for c in cols)
    assert set(F.JPEG_P8_COLS) <= cols and set(F.BG_COLS) <= cols and cols == set(F.BG_COLS) | set(F.JPEG_P8_COLS)
    assert set(F.FEATURE_SETS["res_projgrid"]) == set(
        F.JPEG_PROJ_COLS
    )  # the residual probe is exactly the removed half
    assert not any(c.startswith("blk_proj") for c in F.FEATURE_SETS["ii_a12"]) and {
        "scale",
        "log10_crop_side",
    }.isdisjoint(cols)


def test_audit_configuration_grid_is_24_with_unique_ids():
    cfgs = P.test_configs()
    assert len(cfgs) == len(set(cfgs)) == 24 and {c[0] for c in cfgs} == set(P.AUDIT_PROBES) == {
        "i",
        "ii_a12",
        "ii",
        "iii",
        "iv",
        "ref_scale",
    }
    ids = [P.test_run_id(i) for i in range(24)]
    assert ids[0] == "P2-PRB-006-01" and ids[-1] == "P2-PRB-006-24" and len(set(ids)) == 24


def test_dry_audit_core_runs_on_synthetic_tables_and_never_needs_official_rows():
    """The whole audit path (fit, score, subsets, breakdowns, 4:4:4 answer) on synthetic data: 24 configs x len(target) rows."""
    rng = np.random.default_rng(0)

    def table(n, off):
        cls = rng.choice(["gl", "me", "pi", "no"], n)
        t = pd.DataFrame(
            {
                "basename": [f"{'o' if off else 'd'}{i}" for i in range(n)],
                "class_code": cls,
                "is_excluded": False,
                "clean_t1": off,
                "clean_t2": False,
                "jpeg_subsampling": rng.choice([0, 2, -1], n),
            }
        )
        for c in set(sum(F.FEATURE_SETS.values(), [])) | set(F.THUMB_R_COLS):
            t[c] = rng.normal(size=n)
        for c in F.FILE_COLS_I:
            t[c] = rng.normal(size=n)
        return t

    tr, te = table(400, False), table(120, True)
    meta = pd.DataFrame(
        {
            "plane_code": "ax",
            "scale": rng.random(520) + 0.2,
            "crop_x0": 0,
            "crop_x1": 100,
            "crop_y0": 0,
            "crop_y1": 120,
        },
        index=[*tr["basename"], *te["basename"]],
    )
    metrics, pred = P.run_audit(tr, te, meta, dry=True)
    assert (
        len(metrics["runs"]) == 24
        and pred.groupby("run_id").size().eq(len(te)).all()
        and pred["run_id"].nunique() == 24
    )
    assert set(metrics["runs"][0]["metrics"]) == {
        "all_1000",
        "non_excluded_990",
        "clean_t1",
    }  # empty subsets (clean_t2) are dropped
    m444 = metrics["meningioma_444"]
    assert (
        m444["n_official_meningioma_444"] == int(((te["class_code"] == "me") & (te["jpeg_subsampling"] == 0)).sum())
        and len(m444["per_binary_config"]) == 12
    )


def test_criterion_verdict_uses_both_models_and_both_tasks():
    def cfgs(b_lr, b_hgb, f_lr, f_hgb):
        mk = lambda v: {"mean": {"balanced_accuracy": v}}  # noqa: E731
        return {
            "ii-binary-lr": mk(b_lr),
            "ii-binary-hgb": mk(b_hgb),
            "ii-4class-lr": mk(f_lr),
            "ii-4class-hgb": mk(f_hgb),
        }

    lim = {"binary": 0.65, "four_class": 0.40}
    assert P.criterion_verdict(cfgs(0.60, 0.64, 0.30, 0.39), lim)["pass"] is True
    assert P.criterion_verdict(cfgs(0.60, 0.66, 0.30, 0.39), lim)["pass"] is False  # one model above the binary limit
    assert P.criterion_verdict(cfgs(0.60, 0.64, 0.30, 0.41), lim)["pass"] is False  # 4-class limit


# ------------------------------------------------------------------ real data: isolation of the internal-test, coverage of dev
@pytest.mark.data
@real
def test_no_internal_test_basename_in_any_feature_table_or_prediction_table():
    internal = set(pd.read_csv(INTERNAL)["basename"])
    ft = pd.read_parquet(FEATS)
    assert set(ft["role"].unique()) == {"dev", "official_test"}
    assert not (set(ft["basename"]) & internal)
    assert len(ft) == 4920 and (ft["role"] == "dev").sum() == 3920 and (ft["role"] == "official_test").sum() == 1000
    for path in (CV_PRED, TEST_PRED):
        if path.exists():
            assert not (set(pd.read_parquet(path, columns=["basename"])["basename"]) & internal)
    if CV_JSON.exists():
        d = json.loads(CV_JSON.read_text())["metrics"]["design"]
        assert d["internal_test_used"] is False and d["internal_test_rows_in_feature_table"] == 0


@pytest.mark.data
@real
def test_feature_columns_exist_and_have_no_unexpected_nans():
    ft = pd.read_parquet(FEATS)
    for name, cols in F.FEATURE_SETS.items():
        assert set(cols) <= set(ft.columns), name
    assert not ft[F.THUMB_P_COLS + F.THUMB_R_COLS + F.FILE_COLS_I].isna().any().any()
    assert (ft["png_width"] == 256).all() and (ft["png_height"] == 256).all() and (ft["png_bit_depth"] == 8).all()


@pytest.mark.data
@real_cv
def test_oof_predictions_cover_every_dev_row_exactly_once_with_folds_csv_folds():
    folds = pd.read_csv(FOLDS)
    pr = pd.read_parquet(CV_PRED)
    assert pr["config"].nunique() >= 40
    for key, g in pr.groupby("config"):
        assert len(g) == len(folds) and g["basename"].is_unique, key
        assert set(g["basename"]) == set(folds["basename"]), key
    one = pr[pr["config"] == "ii-binary-lr"].merge(folds[["basename", "fold"]], on="basename", suffixes=("", "_csv"))
    assert (one["fold"] == one["fold_csv"]).all()
    assert pr["p_tumor"].dropna().between(0, 1).all()


@pytest.mark.data
@real_cv
def test_cv_json_has_required_fields_criterion_and_sanity_rows():
    rec = json.loads(CV_JSON.read_text())
    for f in (
        "run_id",
        "phase",
        "task",
        "timestamp",
        "git_hash",
        "git_dirty",
        "config",
        "seed",
        "data_manifest_hash",
        "split",
        "metrics",
        "artifacts",
        "env",
    ):
        assert f in rec, f
    m = rec["metrics"]
    c = m["criterion"]
    assert set(c) >= {"binary", "four_class", "pass"} and c["pass"] == (c["binary"]["pass"] and c["four_class"]["pass"])
    for k in ("i0-binary-lr", "i0-binary-hgb"):
        assert m["configs"][k]["mean"]["balanced_accuracy"] == pytest.approx(0.5)
    for k in ("i0-4class-lr", "i0-4class-hgb"):
        assert m["configs"][k]["mean"]["balanced_accuracy"] == pytest.approx(0.25)
    for k, v in m["label_shuffle"]["configs"].items():  # permuted labels: chance within a few points
        assert abs(v["mean"] - v["chance"]) < 0.03, k


@pytest.mark.data
@real_cv
def test_comparison_copies_p1_numbers_exactly():
    path = MDIR / "p2_probe_comparison.json"
    if not path.exists():
        pytest.skip("comparison not built")
    cmp = json.loads(path.read_text())["metrics"]
    p1cv = json.loads((MDIR / "p1_probe_cv.json").read_text())["metrics"]["configs"]
    p1te = {r["config"]: r for r in json.loads((MDIR / "p1_probe_test_audit.json").read_text())["metrics"]["runs"]}
    n = 0
    for r in cmp["rows"]:
        if r["p1_equivalent"]:
            k = f"{r['p1_equivalent']}-{r['task']}-{r['model']}"
            assert (
                r["p1_cv"]["mean"] == p1cv[k]["mean"]["balanced_accuracy"]
                and r["p1_official"] == p1te[k]["metrics"]["balanced_accuracy"]
            )
            n += 1
    assert n == 12


# ------------------------------------------------------------------ L5: the official test is scored once per configuration
@pytest.mark.data
@real_cv
def test_criterion_a12_block_is_consistent_and_old_verdicts_are_marked_superseded():
    m = json.loads(CV_JSON.read_text())["metrics"]
    if "criterion_a12" not in m:
        pytest.skip("cv_a12 not run")
    c = m["criterion_a12"]
    assert (
        c["pass"] == (c["binary"]["pass"] and c["four_class"]["pass"])
        and c["binary"]["limit"] == 0.65
        and c["four_class"]["limit"] == 0.40
    )
    assert set(c["removed_features"]) == set(F.JPEG_PROJ_COLS) and not set(c["feature_columns"]) & set(F.JPEG_PROJ_COLS)
    assert c["binary"]["max"] == max(c["binary"]["lr"], c["binary"]["hgb"])
    for old in (m["criterion"], m["criterion_zeroed"]):
        assert "superseded_by" in old
    assert set(m["residual_shortcut"]["probes"]) == {"scale_only", "log_original_crop_side", "projected_grid_only"}
    assert "documented residual shortcut (A12)" in m["residual_shortcut"]["label"]


@pytest.mark.data
@real_cv
def test_official_audit_is_gated_by_the_a12_criterion_and_logged_once_per_config():
    crit = json.loads(CV_JSON.read_text())["metrics"].get("criterion_a12")
    if crit is None:
        pytest.skip("A12 CV not run")
    log = (repo_path("docs/03_EXPERIMENTS.md")).read_text()
    ids = re.findall(r"\|\s*(P2-PRB-006-\d\d)\s*\|", log)
    if not crit["pass"]:
        assert not TEST_JSON.exists() and not TEST_PRED.exists(), "criterion failed: the official audit must not exist"
        assert ids == [], "criterion failed: no official scoring may be logged"
        return
    if not TEST_JSON.exists():
        pytest.skip("audit not run yet")
    audit = json.loads(TEST_JSON.read_text())["metrics"]
    run_ids = audit["run_ids"]
    assert len(run_ids) == len(set(run_ids)) == 24 == len(P.test_configs())
    assert sorted(ids) == sorted(run_ids) and len(ids) == len(set(ids)), "one test-set log row per configuration"
    pr = pd.read_parquet(TEST_PRED)
    assert pr.groupby("run_id").size().eq(1000).all() and pr["run_id"].nunique() == 24
    assert pr.groupby("config").size().eq(1000).all() and pr.groupby("config")["basename"].nunique().eq(1000).all()
    internal = set(pd.read_csv(INTERNAL)["basename"])
    assert not (set(pr["basename"]) & internal), "no internal-test basename in the official predictions"
    meta = pd.read_parquet(repo_path("data/processed/metadata.parquet"), columns=["basename", "role"])
    assert set(pr["basename"]) == set(meta.loc[meta["role"] == "official_test", "basename"])


@pytest.mark.data
@real_cv
def test_official_audit_subsets_come_from_the_same_predictions():
    if not TEST_JSON.exists():
        pytest.skip("audit not run yet")
    audit = json.loads(TEST_JSON.read_text())["metrics"]
    pr = pd.read_parquet(TEST_PRED)
    for r in audit["runs"]:
        g = pr[pr["run_id"] == r["run_id"]]
        assert r["metrics"]["all_1000"]["n"] == 1000 == len(g)
        assert r["metrics"]["non_excluded_990"]["n"] == int((~g["is_excluded"].astype(bool)).sum()) == 990
        assert r["metrics"]["clean_t1"]["n"] == int(g["clean_t1"].astype(bool).sum())
        assert r["metrics"]["clean_t2"]["n"] == int(g["clean_t2"].astype(bool).sum())
        acc = float((g["y_pred"] == g["y_true"]).mean())
        assert r["metrics"]["all_1000"]["accuracy"] == pytest.approx(acc)
