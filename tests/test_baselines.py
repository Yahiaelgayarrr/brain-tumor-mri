"""Baseline ladder: fitting on training rows only, val reproduction and the test gate for scikit-learn models.

Rows, features, models and the log are temporary fixtures; no test file of the project is opened."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from btmri.data import splits
from btmri.eval import gate, runner
from btmri.eval.baseline_report import mark_ladder_rows
from btmri.eval.runner import EvalEnv, run_eval
from btmri.models import baselines as B
from btmri.train.baselines import fit_baseline, load_baseline_config
from btmri.train.classify import TrainDirs

ORDER = ["gl", "me", "pi", "no"]
LOG = """# Experiments

## Test-set evaluation log (leakage rule L5)
| date-time | run ID | model run evaluated | test set | reason | metrics JSON | approved by |
|---|---|---|---|---|---|---|
"""


def _rows(prefix: str, codes: list[str], col: str = "split_group") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "basename": [f"{prefix}_{i:03d}" for i in range(len(codes))],
            "class_code": codes,
            col: [f"{prefix}g{i // 2}" for i in range(len(codes))],
        }
    )


TRAIN = _rows("tr", ["pi"] * 14 + ["gl"] * 8 + ["me"] * 10 + ["no"] * 8)
VAL = _rows("va", ORDER * 5)


def fake_split(fold: int):
    return TRAIN.copy(), VAL.copy()


def fake_features(cfg: dict, rows: pd.DataFrame, final: bool = False) -> pd.DataFrame:
    """One informative column per class plus noise (deterministic per basename)."""
    y = np.array([ORDER.index(c) for c in rows["class_code"]])
    noise = np.array([np.random.default_rng(sum(map(ord, b))).normal(size=4) for b in rows["basename"]])
    return pd.DataFrame(np.eye(4)[y] + 0.5 * noise, columns=list("abcd"))


def fake_info(names, cfg) -> pd.DataFrame:
    return pd.DataFrame(
        {"plane": "ax", "orig_crop_side_px": 400, "orig_side_bin": "Q2"}, index=pd.Index(list(names), name="basename")
    )


@pytest.fixture()
def dirs(tmp_path: Path) -> TrainDirs:
    log = tmp_path / "exp.md"
    log.write_text(LOG)
    return TrainDirs(
        models=tmp_path / "models",
        metrics=tmp_path / "metrics",
        predictions=tmp_path / "pred",
        logs=tmp_path / "logs",
        experiments_md=log,
    )


@pytest.fixture()
def cfg() -> dict:
    return load_baseline_config("configs/baselines.yaml")


def _fit(name: str, cfg: dict, dirs: TrainDirs, features=fake_features) -> str:
    return fit_baseline(name, cfg, 0, dirs, split_fn=fake_split, features_fn=features, info_fn=fake_info, n_boot=20)


def _test_env(dirs: TrainDirs, seen: list) -> EvalEnv:
    def load_rows(split, fold, final):
        assert final, "the runner must pass --final to the loaders"
        return _rows("te", ORDER * 4, "split_group" if split == "internal_test" else "split_group_all")

    def features(cfg, rows, final=False):
        seen.append((final, "INCOMPLETE" in dirs.experiments_md.read_text()))
        return fake_features(cfg, rows)

    return EvalEnv(
        experiments_md=dirs.experiments_md,
        models_dir=dirs.models,
        metrics_dir=dirs.metrics,
        predictions_dir=dirs.predictions,
        load_rows=load_rows,
        load_exclusions=lambda: set(),
        baseline_features=features,
        sample_info=fake_info,
    )


@pytest.mark.data
@pytest.mark.parametrize("name", ["majority", "scale_lr", "scale_hgb", "logreg32"])
def test_fit_scores_val_and_the_saved_model_reproduces_it(name, cfg, dirs):
    fitted_on = []

    def features(c, rows, final=False):
        fitted_on.append(rows["basename"].str[:2].unique().tolist())
        return fake_features(c, rows)

    run_id = _fit(name, cfg, dirs, features)
    assert run_id == "P3-BAS-001" and fitted_on[:2] == [["tr"], ["va"]]
    fit = json.loads((dirs.metrics / f"{run_id}.json").read_text())["metrics"]
    ev = json.loads((dirs.metrics / f"{run_id}_val.json").read_text())["metrics"]
    assert fit["n_train"] == len(TRAIN) and fit["n_val"] == len(VAL)
    assert ev["reproduces_saved_val"] == {"same_rows": True, "max_abs_logit_diff": 0.0}
    assert ev["rules"]["argmax"]["overall"]["panel"]["macro_f1"] == pytest.approx(fit["val"]["macro_f1"])
    assert len(pd.read_parquet(dirs.predictions / f"{run_id}_val.parquet")) == len(VAL)
    assert (dirs.models / run_id / B.MODEL_FILE).is_file() and dirs.experiments_md.read_text() == LOG


@pytest.mark.data
def test_majority_is_the_most_frequent_training_class(cfg, dirs):
    run_id = _fit("majority", cfg, dirs)
    df = pd.read_parquet(dirs.predictions / f"{run_id}_val.parquet")
    assert (df["pred_argmax"] == "pi").all() and np.allclose(df["prob_pi"], 1.0)


@pytest.mark.data
@pytest.mark.parametrize("split", gate.TEST_SPLITS)
def test_baseline_gate_needs_final_logs_one_row_and_refuses_a_second(split, cfg, dirs):
    run_id, seen = _fit("scale_lr", cfg, dirs), []
    env = _test_env(dirs, seen)
    with pytest.raises(gate.GateError, match="--final"):
        run_eval(run_id, split, env=env, n_boot=20)
    assert seen == [] and dirs.experiments_md.read_text() == LOG
    if split == "official":
        env.load_rows = lambda s, k, final: _rows("te", ORDER * 4, "split_group_all").assign(is_excluded=False)
    if split.startswith("clean"):
        env.load_rows = lambda s, k, final: _rows("te", ORDER * 4, "split_group_all")
    run_eval(run_id, split, final=True, env=env, n_boot=20)
    assert seen == [(True, True)]  # features computed with final, after the row was claimed
    rows = [ln for ln in dirs.experiments_md.read_text().splitlines() if f"| {run_id} |" in ln]
    assert len(rows) == 1 and "macro-F1" in rows[0] and "scale_lr" in rows[0] and "INCOMPLETE" not in rows[0]
    after = dirs.experiments_md.read_text()
    with pytest.raises(gate.GateError, match="already evaluated"):
        run_eval(run_id, split, final=True, env=env, n_boot=20)
    assert dirs.experiments_md.read_text() == after and len(seen) == 1


@pytest.mark.data
def test_counterfactual_is_refused_before_anything_is_claimed(cfg, dirs):
    run_id = _fit("majority", cfg, dirs)
    with pytest.raises(ValueError, match="counterfactual"):
        run_eval(run_id, "internal_test", final=True, counterfactual=True, env=_test_env(dirs, []), n_boot=20)
    assert dirs.experiments_md.read_text() == LOG


def test_default_test_rows_come_from_the_guarded_loaders(monkeypatch):
    calls = []

    def fake(final=False):
        return calls.append(final) or pd.DataFrame({"basename": []})

    monkeypatch.setattr(splits, "load_internal_test", fake)
    monkeypatch.setattr(splits, "load_official_test", fake)
    runner.load_rows("internal_test", 0, True)
    runner.load_rows("official", 0, True)
    assert calls == [True, True] and EvalEnv().load_rows is runner.load_rows


@pytest.mark.data
@pytest.mark.parametrize("kind", B.KINDS)
def test_real_features_refuse_non_dev_rows_without_final(kind, cfg):
    cfg = {**cfg, "model": {"kind": kind, "size": 32}}
    with pytest.raises(PermissionError):
        B.baseline_features(cfg, pd.DataFrame({"basename": ["not_a_dev_image"]}))


@pytest.mark.data
def test_real_features_of_dev_rows(cfg):
    rows = splits.load_folds().head(3)
    shapes = {kind: B.baseline_features({**cfg, "model": {"kind": kind, "size": 32}}, rows).shape for kind in B.KINDS}
    assert shapes == {"majority": (3, 1), "scale_probe": (3, 1), "thumb_probe": (3, 64), "logreg_pixels": (3, 1024)}


def test_ladder_row_is_the_better_variant():
    f1 = {
        "majority": 0.1,
        "scale_lr": 0.4,
        "scale_hgb": 0.5,
        "thumb8_lr": 0.7,
        "thumb8_hgb": 0.6,
        "logreg32": 0.8,
        "small_cnn": 0.9,
    }
    out = mark_ladder_rows([{"model": m, "macro_f1": {"point": v}} for m, v in f1.items()])
    assert [e["model"] for e in out if e["ladder_row"]] == [
        "majority",
        "scale_hgb",
        "thumb8_lr",
        "logreg32",
        "small_cnn",
    ]
    with pytest.raises(ValueError):
        mark_ladder_rows([{"model": "majority", "macro_f1": {"point": 0.1}}])
