"""The test gate (CLAUDE.md L5). Everything is a temporary fixture: random-noise images, a tiny untrained model, a copy-like log.
No project data, model or log is read or written."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import Dataset

from btmri.data import splits
from btmri.eval import gate
from btmri.eval.runner import EvalEnv, run_eval
from btmri.models import build_model
from btmri.utils.config import load_run_config
from btmri.utils.paths import REPO_ROOT

ORDER = ["gl", "me", "pi", "no"]
LOG = """# Experiments

## Test-set evaluation log (leakage rule L5)
Intro text.
| date-time | run ID | model run evaluated | test set | reason | metrics JSON | approved by |
|---|---|---|---|---|---|---|
| 2026-11-24 23:39 | P1-PRB-002 | probe | official — paper-comparable, leakage-affected | audit | `x.json` | brief |
"""


class FakeDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, order: list[str]):
        self.rows = rows.reset_index(drop=True)
        self.basenames = self.rows["basename"].tolist()
        self.labels = np.array([order.index(c) for c in self.rows["class_code"]])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        return torch.randn(3, 32, 32, generator=g), int(self.labels[i]), self.basenames[i]


def fake_rows(split: str, fold: int, final: bool) -> pd.DataFrame:
    assert final, "the runner must pass the --final flag to the loaders"
    col = "split_group" if split == "internal_test" else "split_group_all"
    df = pd.DataFrame({"basename": [f"dummy_{i:02d}" for i in range(16)], "class_code": ORDER * 4, col: [f"g{i // 2}" for i in range(16)]})
    if split == "official":
        df["is_excluded"] = [True] + [False] * 15
    return df


def fake_info(names, cfg) -> pd.DataFrame:
    return pd.DataFrame({"plane": [("ax", "co")[i % 2] for i in range(len(names))], "orig_crop_side_px": 400, "orig_side_bin": "Q2"},
                        index=pd.Index(list(names), name="basename"))


@pytest.fixture()
def env(tmp_path: Path) -> EvalEnv:
    cfg = load_run_config("configs/cls_base.yaml", ["model.name=small_cnn", "train.num_workers=0", "train.batch_size=8"])
    cfg.update(fold=0)
    model_dir = tmp_path / "models" / "dummy-run"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    torch.manual_seed(0)
    torch.save({"state_dict": build_model("small_cnn", 4, False, 0.3).state_dict()}, model_dir / "best.pt")
    log = tmp_path / "log.md"
    log.write_text(LOG)
    return EvalEnv(experiments_md=log, models_dir=tmp_path / "models", metrics_dir=tmp_path / "metrics",
                   predictions_dir=tmp_path / "pred", load_rows=fake_rows, load_exclusions=lambda: {"dummy_03"},
                   make_dataset=lambda rows, cfg, spec, final: FakeDataset(rows, list(spec.order)), sample_info=fake_info)


def _rows(log: Path, run_id: str = "dummy-run") -> list[str]:
    return [ln for ln in log.read_text().splitlines() if f"| {run_id} |" in ln]


@pytest.mark.parametrize("split", gate.TEST_SPLITS)
def test_non_val_without_final_is_refused(env, split):
    before = env.experiments_md.read_text()
    with pytest.raises(gate.GateError, match="--final"):
        run_eval("dummy-run", split, env=env, n_boot=20)
    assert env.experiments_md.read_text() == before and not env.metrics_dir.exists()


@pytest.mark.parametrize("split", gate.TEST_SPLITS)
def test_cli_exits_non_zero_without_final(split):
    log = REPO_ROOT / "docs" / "03_EXPERIMENTS.md"
    before = log.read_bytes()
    p = subprocess.run([sys.executable, "-m", "btmri.eval", "--run-id", "no-such-run", "--split", split], cwd=REPO_ROOT,
                       capture_output=True, text=True)
    assert p.returncode == 2 and "REFUSED" in p.stdout and log.read_bytes() == before


def test_cli_has_no_option_to_redirect_the_log():
    p = subprocess.run([sys.executable, "-m", "btmri.eval", "--help"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert "--log" not in p.stdout and "--experiments" not in p.stdout


def test_final_appends_exactly_one_row_and_second_final_is_refused(env):
    n_lines = len(env.experiments_md.read_text().splitlines())
    path, m = run_eval("dummy-run", "internal_test", final=True, env=env, n_boot=20)
    assert len(env.experiments_md.read_text().splitlines()) == n_lines + 1
    rows = _rows(env.experiments_md)
    assert len(rows) == 1 and "internal_test (headline" in rows[0] and "macro-F1" in rows[0] and "INCOMPLETE" not in rows[0]
    assert "tumor sens/spec" in rows[0] and "git " in rows[0] and "n=15" in rows[0]
    assert path.exists() and (env.predictions_dir / "dummy-run_internal_test.parquet").exists()
    assert m["cluster_col"] == "split_group" and m["n_excluded_removed"] == 1 and m["n"] == 15 and m["primary_rule"] == "argmax"
    after = env.experiments_md.read_text()
    with pytest.raises(gate.GateError, match="already evaluated"):
        run_eval("dummy-run", "internal_test", final=True, env=env, n_boot=20)
    assert env.experiments_md.read_text() == after


def test_official_keeps_all_rows_and_flags_excluded(env):
    _, m = run_eval("dummy-run", "official", final=True, env=env, n_boot=20)
    assert m["n"] == 16 and m["n_excluded_flagged_kept"] == 1 and m["cluster_col"] == "split_group_all"
    assert "paper-comparable, leakage-affected" in _rows(env.experiments_md)[0]
    df = pd.read_parquet(env.predictions_dir / "dummy-run_official.parquet")
    assert df["is_excluded"].sum() == 1
    assert ("dummy-run", "official") in gate.logged_pairs(env.experiments_md)


def test_a_failed_final_run_stays_logged_and_blocks_a_retry(env):
    def broken(rows, cfg, spec, final):
        raise OSError("disk")

    env.make_dataset = broken
    with pytest.raises(OSError):
        run_eval("dummy-run", "clean_t1", final=True, env=env, n_boot=20)
    rows = _rows(env.experiments_md)
    assert len(rows) == 1 and "ABORTED (OSError)" in rows[0]
    with pytest.raises(gate.GateError):
        run_eval("dummy-run", "clean_t1", final=True, env=env, n_boot=20)


def test_existing_outputs_refuse_even_if_the_log_row_was_removed(env):
    run_eval("dummy-run", "clean_t2", final=True, env=env, n_boot=20)
    env.experiments_md.write_text(LOG)
    with pytest.raises(gate.GateError, match="outputs already exist"):
        run_eval("dummy-run", "clean_t2", final=True, env=env, n_boot=20)


def test_missing_log_section_refuses(env):
    env.experiments_md.write_text("# nothing here\n")
    with pytest.raises(gate.GateError):
        run_eval("dummy-run", "official", final=True, env=env, n_boot=20)
    assert not env.metrics_dir.exists()


def test_final_on_val_is_refused(env):
    with pytest.raises(gate.GateError):
        run_eval("dummy-run", "val", final=True, env=env)


def test_loaders_are_a_second_lock():
    from btmri.eval.runner import load_rows
    for split in gate.TEST_SPLITS:
        with pytest.raises(PermissionError):
            load_rows(split, 0, final=False)
    with pytest.raises(PermissionError):
        splits.load_internal_test()


def test_real_log_is_parsable():
    """The gate must be able to read the project's own table (P1/P2 audit rows)."""
    pairs = gate.logged_pairs(REPO_ROOT / "docs" / "03_EXPERIMENTS.md")
    assert ("P1-PRB-002", "official") in pairs


def test_threshold_rule_is_reported_next_to_argmax_and_labelled_in_the_log(env):
    model_dir = env.models_dir / "dummy-run"
    (model_dir / "calibration.json").write_text('{"temperature": 1.3}')
    (model_dir / "threshold.json").write_text('{"temperature": 1.3, "threshold": 0.2}')
    path, m = run_eval("dummy-run", "internal_test", final=True, env=env, n_boot=20)
    assert m["primary_rule"] == "threshold" and set(m["rules"]) == {"argmax", "threshold"} and m["temperature"] == 1.3
    assert m["ece"]["temperature_scaled"] is not None and "rule threshold" in _rows(env.experiments_md)[0]
    df = pd.read_parquet(env.predictions_dir / "dummy-run_internal_test.parquet")
    p_tumor = 1 - df["prob_no"]
    assert ((df["pred_threshold"] != "no") == (p_tumor >= 0.2)).all()


def test_plane_model_has_no_tumor_block_and_no_sens_spec(env):
    cfg = load_run_config("configs/plane.yaml", ["model.name=small_cnn", "train.num_workers=0", "train.batch_size=8"])
    cfg.update(fold=0)
    model_dir = env.models_dir / "dummy-plane"
    model_dir.mkdir()
    (model_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    torch.save({"state_dict": build_model("small_cnn", 3, False, 0.3).state_dict()}, model_dir / "best.pt")

    class FakePlane(FakeDataset):
        def __init__(self, rows):
            self.rows = rows.reset_index(drop=True)
            self.basenames = self.rows["basename"].tolist()
            self.labels = np.arange(len(rows)) % 3

    env.load_rows = lambda split, fold, final: fake_rows(split, fold, final).assign(
        plane_code=[("ax", "co", "sa")[i % 3] for i in range(16)], plane_label_noisy=[i in (1, 2) for i in range(16)])
    env.make_dataset = lambda rows, cfg, spec, final: FakePlane(rows[~rows["plane_label_noisy"]])
    env.make_image_dataset = lambda rows, cfg, final: FakeDataset(rows, ORDER)
    _, m = run_eval("dummy-plane", "official", final=True, env=env, n_boot=20)
    assert m["class_order"] == ["ax", "co", "sa"] and "binary_tumor" not in m["rules"]["argmax"]["overall"]["panel"]
    assert "per_plane" not in m["rules"]["argmax"] and "tumor sens/spec —" in _rows(env.experiments_md, "dummy-plane")[0]
    assert m["n"] == 14 and m["n_plane_noisy_dropped"] == 2
    noisy = m["plane"]["label_noisy"]["images"]
    assert [x["image_id"] for x in noisy] == ["dummy_01", "dummy_02"]
    assert not set(pd.read_parquet(env.predictions_dir / "dummy-plane_official.parquet")["image_id"]) & {"dummy_01", "dummy_02"}


A15_FILE = ('{"temperature": 1.3, "threshold": 0.5, "rule": "A15: tumor if P(tumor) >= 0.5", '
            '"secondary_rules": ["argmax", "t_rule 0.969 (pre-registered)"], "t_rule": 0.8}')


def test_a15_three_labelled_rules_from_one_run(env):
    model_dir = env.models_dir / "dummy-run"
    (model_dir / "calibration.json").write_text('{"temperature": 1.3}')
    (model_dir / "threshold.json").write_text(A15_FILE)
    _, m = run_eval("dummy-run", "official", final=True, env=env, n_boot=20)
    assert m["primary_rule"] == "threshold" and set(m["rules"]) == {"argmax", "threshold", "t_rule"}
    assert m["rule_thresholds"] == {"threshold": 0.5, "t_rule": 0.8} and m["rule_labels"]["t_rule"] == "t_rule 0.969 (pre-registered)"
    df = pd.read_parquet(env.predictions_dir / "dummy-run_official.parquet")
    for name, t in m["rule_thresholds"].items():
        assert ((df[f"pred_{name}"] != "no") == (1 - df["prob_no"] >= t)).all()
    overall = m["rules"]["t_rule"]["overall"]
    assert overall["small_n_classes"] == ORDER                      # 4 images per class, all below 30
    assert {"precision_gl", "recall_no", "f1_pi"} <= set(overall["ci95"])
    assert all(v["sparse"] for v in m["rules"]["argmax"]["per_scale_bin"]["Q2"]["per_class"].values())
    assert set(m["ece"]["per_plane"]) == {"ax", "co"}
    row = _rows(env.experiments_md)[0]
    assert "rule threshold (t = 0.5)" in row and "paper-comparable, leakage-affected: 56.6% near-duplicates" in row
    assert gate.logged_pairs(env.experiments_md)[-1] == ("dummy-run", "official")
    assert len(_rows(env.experiments_md)) == 1                      # three rules, one evaluation, one row


def test_tag_is_refused_on_a_test_split(env):
    before = env.experiments_md.read_text()
    with pytest.raises(gate.GateError, match="--tag"):
        run_eval("dummy-run", "official", final=True, env=env, tag="again")
    assert env.experiments_md.read_text() == before


def test_tagged_val_run_leaves_the_untagged_outputs_alone(env):
    env.load_rows = lambda split, fold, final: fake_rows("internal_test", fold, True)
    path, _ = run_eval("dummy-run", "val", env=env, n_boot=20)
    saved = path.read_text()
    tagged, m = run_eval("dummy-run", "val", env=env, n_boot=20, tag="a15")
    assert tagged.name == "dummy-run_val_a15.json" and path.read_text() == saved
    assert m["reproduces_saved_val"] == {"same_rows": True, "max_abs_logit_diff": 0.0}
