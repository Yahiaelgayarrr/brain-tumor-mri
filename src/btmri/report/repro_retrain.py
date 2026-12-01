"""R3: retrain the three final models from scratch and compare them with the originals, on fold-0 validation only.

``python -m btmri.report.repro_retrain run [--smoke]``      (``make repro-retrain``)

Why: R4 shows that the released weights give the reported numbers; R3 asks the other question, whether the recorded recipe gives a
comparably good model again. The recipe of each run is the exact config saved with the released weights. Nothing here is selected or
tuned for reporting: the headline numbers stay with the released P3/P4 models.

Order, one process per training so that never two GPU jobs run: gate -> cls -> plane -> seg -> recompute (val metrics, temperature,
A15 check, min-area, guard threshold) -> tolerance table in ``p7_repro_retrain.json``. A value OUTSIDE tolerance is reported, not an
error. ``--smoke`` runs the same chain with 1-epoch configs and writes only under ``logs/p7_smoke/``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

from btmri.utils.code_hash import compute_code_hash
from btmri.utils.config import load_run_config, load_seg_config
from btmri.utils.metrics_io import load_config, repo_path, sha256_file, write_metrics_json
from btmri.utils.paths import DATA_PROCESSED, LOGS, METRICS, MODELS, REPO_ROOT
from btmri.utils.run_meta import git_state

RUN_ID = "P7-REP-003"
OUT = "p7_repro_retrain.json"
FOLD = 0
SPLIT = "val"  # the only split this module ever passes to the evaluation code
STAGES = ("cls", "pln", "seg", "recompute")
TOL_EPS = 1e-9  # a difference exactly on the tolerance passes despite float rounding
NOT_RECIPE = ("run_id", "fold")
GATE_FILES = ("manifest.csv", "metadata.parquet", "folds.csv", "internal_test.csv", "exclusions.csv")


@dataclass(frozen=True)
class Model:
    source: str  # released run
    new: str  # P7 run
    smoke: str  # scratch ID under logs/
    kind: str


MODEL_PLAN = {
    "cls": Model("P3-CLS-006", "P7-CLS-001", "P7-CLS-901", "CLS"),
    "pln": Model("P3-PLN-002", "P7-PLN-001", "P7-PLN-901", "PLN"),
    "seg": Model("P4-SEG-005", "P7-SEG-001", "P7-SEG-901", "SEG"),
}
ETA_MIN = {"cls": 4, "pln": 11, "seg": 14, "recompute": 8}  # from the original runs' seconds, rounded up


@dataclass(frozen=True)
class Places:
    models: Path
    metrics: Path
    logs: Path
    smoke: bool

    def run_id(self, key: str) -> str:
        return MODEL_PLAN[key].smoke if self.smoke else MODEL_PLAN[key].new

    def preds(self, key: str) -> Path:
        """Predictions stay next to the P7 weights (git-ignored): nothing is added to reports/predictions/."""
        return self.models / self.run_id(key) / "preds"


def places(smoke: bool) -> Places:
    root = LOGS / "p7_smoke"
    return (
        Places(root / "models", root / "metrics", root / "logs", True)
        if smoke
        else Places(MODELS, METRICS, LOGS, False)
    )


def say(msg: str) -> None:
    print(f"[repro-retrain] {msg}", flush=True)


# ------------------------------------------------------------------ pure parts
def tolerance_table(items: list[dict]) -> list[dict]:
    """PASS / OUTSIDE per item {quantity, original, reproduced, tolerance, source}; tolerance 0 means "must be equal".

    A missing reproduced value is OUTSIDE. The boundary itself passes (the Brief says "within ±x").
    """
    rows = []
    for item in items:
        a, b, tol = item["original"], item["reproduced"], float(item["tolerance"])
        diff = None if a is None or b is None else float(b) - float(a)
        ok = diff is not None and abs(diff) <= tol + TOL_EPS
        rows.append({**item, "difference": diff, "verdict": "PASS" if ok else "OUTSIDE"})
    return rows


def config_diff(a: dict, b: dict, prefix: str = "") -> dict[str, list]:
    """{dotted key: [value in a, value in b]} for every difference of two nested configs ("<absent>" for a missing key)."""
    out: dict[str, list] = {}
    for k in sorted(set(a) | set(b), key=str):
        va, vb = a.get(k, "<absent>"), b.get(k, "<absent>")
        if isinstance(va, dict) and isinstance(vb, dict):
            out.update(config_diff(va, vb, f"{prefix}{k}."))
        elif va != vb:
            out[f"{prefix}{k}"] = [va, vb]
    return out


# ------------------------------------------------------------------ recipes and gate
def released_config(key: str) -> dict:
    """The config saved with the released weights, checked against the release manifest and the committed run JSON."""
    src = MODEL_PLAN[key].source
    path = MODELS / src / "config.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `make models` first")
    entry = next(m for m in load_config(repo_path("configs/models.yaml"))["models"] if m["run_id"] == src)
    expected = next(f["sha256"] for f in entry["files"] if f["name"] == "config.yaml")
    if sha256_file(path) != expected:
        raise RuntimeError(f"{path}: sha256 differs from the released file in configs/models.yaml")
    cfg = yaml.safe_load(path.read_text())
    committed = json.loads((METRICS / f"{src}.json").read_text())["config"]
    diff = config_diff(cfg, committed)
    if diff:
        raise RuntimeError(f"{src}: released config differs from reports/metrics/{src}.json: {diff}")
    return cfg


def recipe(key: str, smoke: bool) -> dict:
    """What the trainer gets: the released config without its run ID and fold, or the 1-epoch config for the smoke chain."""
    if smoke:
        if key == "seg":
            return load_seg_config("configs/seg_smoke.yaml")
        return (
            load_run_config("configs/cls_smoke.yaml")
            if key == "cls"
            else load_run_config("configs/plane.yaml", ["train.epochs=1"])
        )
    return {k: v for k, v in released_config(key).items() if k not in NOT_RECIPE}


def check_gate() -> dict:
    """STEP 0: R2 passed, and the processed files that training reads still have the reference hashes."""
    r2 = json.loads((METRICS / "p7_repro_data.json").read_text())
    if r2["run_id"] != "P7-REP-002" or r2["metrics"]["pass"] is not True:
        raise RuntimeError("gate: reports/metrics/p7_repro_data.json is not a PASS of P7-REP-002 (R2)")
    reference = json.loads((METRICS / "p7_processed_reference.json").read_text())["metrics"]["files"]
    for name in GATE_FILES:
        if sha256_file(DATA_PROCESSED / name) != reference[name]["sha256"]:
            raise RuntimeError(f"gate: data/processed/{name} differs from the R2 reference")
    return {"r2_run_id": r2["run_id"], "r2_pass": True, "files_rehashed": list(GATE_FILES)}


def check_dev_only() -> dict:
    """L1: the rows behind every loader of this chain are dev rows on neither the internal-test nor the exclusion list."""
    from btmri.data.datasets import fold_split

    train, val = fold_split(FOLD)
    names = set(train["basename"]) | set(val["basename"])
    meta = pd.read_parquet(DATA_PROCESSED / "metadata.parquet", columns=["basename", "role"])
    roles = meta.loc[meta["basename"].isin(names), "role"].astype(str)
    held = set(pd.read_csv(DATA_PROCESSED / "internal_test.csv", usecols=["basename"])["basename"])
    excluded = set(pd.read_csv(DATA_PROCESSED / "exclusions.csv", usecols=["basename"])["basename"])
    assert len(roles) == len(names) and (roles == "dev").all(), "a training or validation row is not a dev row"
    assert not names & held and not names & excluded, "a held-out or excluded image is in a data loader"
    return {
        "n_train_rows": int(len(train)),
        "n_val_rows": int(len(val)),
        "all_role_dev": True,
        "n_in_internal_test_or_excluded": 0,
    }


def preflight() -> dict:
    gate_info, rows = check_gate(), check_dev_only()
    say(f"gate passed: {gate_info}")
    say(f"data loaders: {rows}")
    current = {
        "cls": load_run_config("configs/cls_base.yaml"),
        "pln": load_run_config("configs/plane.yaml"),
        "seg": load_seg_config("configs/seg_base.yaml"),
    }
    diffs = {}
    for key, m in MODEL_PLAN.items():
        released = {k: v for k, v in released_config(key).items() if k not in NOT_RECIPE}
        diffs[m.source] = config_diff(released, current[key])
        say(
            f"{m.source}: released config.yaml = committed reports/metrics config (no difference); recipe for {m.new} = released"
        )
        say(
            f"{m.source}: [released, current base config] differences (informational, the released value is used): {diffs[m.source]}"
        )
    return {"gate": gate_info, "rows": rows, "released_vs_current_base_config": diffs}


# ------------------------------------------------------------------ training stages
def forget_postprocess(model_dir: Path) -> None:
    """Drop the min-area file an earlier retrain left in its own P7 folder.

    Why: the trainer's val evaluation applies it if it exists. The first run had none, so a re-run that kept it would write a
    val table that differs from the released one for a reason that has nothing to do with training.
    """
    from btmri.eval.seg_runner import POSTPROCESS

    if not model_dir.name.startswith("P7-"):
        raise ValueError(f"{model_dir}: only a P7 retraining folder may be reset")
    (model_dir / POSTPROCESS).unlink(missing_ok=True)


def train(key: str, p: Places) -> None:
    cfg, run_id = recipe(key, p.smoke), p.run_id(key)
    experiments = REPO_ROOT / "docs" / "03_EXPERIMENTS.md"  # read only (run-ID and test-log checks)
    if key == "seg":
        from btmri.train.segment import SegTrainDirs, train_seg

        dirs = SegTrainDirs(p.models, p.metrics, p.preds(key), p.logs, experiments)
        forget_postprocess(p.models / run_id)
        train_seg(cfg, FOLD, run_id, dirs=dirs, overwrite=True)
    else:
        from btmri.train.classify import TrainDirs, train_run

        train_run(cfg, FOLD, TrainDirs(p.models, p.metrics, p.preds(key), p.logs, experiments), run_id=run_id)
    saved = yaml.safe_load((p.models / run_id / "config.yaml").read_text())
    diff = config_diff(cfg if p.smoke else released_config(key), saved)
    say(f"{run_id}: config diff vs {'smoke recipe' if p.smoke else MODEL_PLAN[key].source}: {diff}")
    if set(diff) - set(NOT_RECIPE):
        raise RuntimeError(f"{run_id}: the saved config differs from the recipe: {diff}")


# ------------------------------------------------------------------ recompute on fold-0 val
def evaluate_val(key: str, p: Places, tag: str | None = None) -> dict:
    from btmri.eval.runner import EvalEnv, run_eval

    env = EvalEnv(models_dir=p.models, metrics_dir=p.metrics, predictions_dir=p.preds(key))
    return run_eval(p.run_id(key), SPLIT, env=env, tag=tag)[1]


def calibrate(p: Places) -> dict:
    """T on the new classifier's fold-0 val logits (D-011), then the A15 rule at t = 0.5 beside plain argmax."""
    from btmri.eval import calibration as C
    from btmri.eval.apply_a15 import PRIMARY_T, RULE_TEXT
    from btmri.eval.predictions import arrays_from_frame

    run_id = p.run_id("cls")
    model_dir = p.models / run_id
    for name in (C.CALIBRATION_FILE, C.THRESHOLD_FILE):  # a re-run starts uncalibrated, like the first
        (model_dir / name).unlink(missing_ok=True)
    plain = evaluate_val("cls", p)
    order = plain["class_order"]
    y, logits, _ = arrays_from_frame(pd.read_parquet(p.preds("cls") / f"{run_id}_val.parquet"), order)
    t = C.fit_temperature(logits.astype(float), y)
    (model_dir / C.CALIBRATION_FILE).write_text(json.dumps({"temperature": t}) + "\n")
    (model_dir / C.THRESHOLD_FILE).write_text(
        json.dumps(
            {"threshold": PRIMARY_T, "temperature": t, "rule": RULE_TEXT, "secondary_rules": ["argmax"]}, indent=2
        )
        + "\n"
    )
    a15 = evaluate_val("cls", p, tag="a15")

    def point(rules: dict, name: str) -> dict:
        panel = rules[name]["overall"]["panel"]
        return {
            "macro_f1": panel["macro_f1"],
            "accuracy": panel["accuracy"],
            **{k: panel["binary_tumor"][k] for k in ("sensitivity", "specificity", "fn", "fp", "tp", "tn")},
        }

    return {"temperature": t, "argmax": point(plain["rules"], "argmax"), "a15_rule": point(a15["rules"], "threshold")}


def min_area(p: Places) -> dict:
    """The P4 selection rule (0..50 px) on the new segmenter's saved val masks."""
    from btmri.eval import seg_postprocess as S

    run_id = p.run_id("seg")
    cfg = yaml.safe_load((p.models / run_id / "config.yaml").read_text())
    df, preds, gts = S.load_val(run_id, cfg, p.preds("seg"))
    S.check_matches_saved(df, preds, gts)
    sweep = S.sweep_masks(preds, gts, df["is_tumor"].to_numpy(bool), df["brain_area_px"].to_numpy(float))
    if not S.fp_is_non_increasing(sweep):
        raise RuntimeError("the FP count rose with min_area: the filter is wrong")
    chosen = S.choose_min_area(sweep)
    at = {r["min_area"]: r for r in sweep}
    original = json.loads((METRICS / "p4_postprocess.json").read_text())["metrics"]["chosen_min_area"]
    (p.models / run_id / S.POSTPROCESS).write_text(
        json.dumps(
            {"min_area": chosen, "threshold": 0.5, "rule": S.RULE_TEXT, "source": f"{p.metrics.name}/{OUT}"}, indent=2
        )
        + "\n"
    )
    return {
        "chosen_min_area": chosen,
        "at_min_area_0": at[0],
        "at_chosen": at[chosen],
        "at_original_min_area": at[original],
        "dice_range_over_sweep": max(r["mean_dice"] for r in sweep) - min(r["mean_dice"] for r in sweep),
        "sweep": sweep,
    }


def guard_threshold(p: Places) -> dict:
    """The A21 rule on the new classifier: false-warning rate on truly no-tumor val images over the grid 0.20..0.50."""
    from btmri.data.transforms import build_transform
    from btmri.inference import guard_sweep as G
    from btmri.inference.parity import val_rows
    from btmri.train.engine import amp_dtype
    from btmri.xai import model_io

    cfg = load_config(repo_path("configs/p6_inference.yaml"))
    cfg["guard_sweep"]["catch_transforms"] = []  # the rule uses only the images as stored
    meta = val_rows(cfg)  # asserts dev, fold 0, on neither held-out list
    clf = model_io.load_classifier(p.run_id("cls"), p.models)
    models = SimpleNamespace(
        classifier=clf.model,
        class_order=tuple(clf.order),
        temperature=clf.temperature,
        threshold=float(cfg["classifier"]["decision_threshold"]),
        preprocess_params=clf.cfg["standardize"],
        transform=build_transform(clf.cfg, train=False),
        device=clf.device,
        amp=amp_dtype(),
        lock=threading.Lock(),
        batch={"classifier": int(cfg["inference"]["reference_batch"]["classifier"])},
    )
    with model_io.val_only_guard([]):
        frame = G.collect(meta, cfg, models)
        fw = G.false_warnings(frame, cfg)
        sc = cfg["guard_sweep"]
        rates = {float(t): v["rate"] for t, v in fw["table"].items()}
        selection = (
            G.choose_threshold(rates, sc["max_false_warning"], sc["revisit_above"])
            if fw["n"]
            else {"chosen_t": None, "note": "no image is both labelled and predicted no-tumor"}
        )
    return {"rule": G.RULE, "selection": selection, "false_warning": fw}


def originals() -> dict:
    """The like-for-like fold-0 val records of the released runs."""

    def m(name: str) -> dict:
        return json.loads((METRICS / name).read_text())["metrics"]

    def point(rules: dict, rule: str) -> dict:
        panel = rules[rule]["overall"]["panel"]
        return {
            "macro_f1": panel["macro_f1"],
            "accuracy": panel["accuracy"],
            **{k: panel["binary_tumor"][k] for k in ("sensitivity", "specificity", "fn", "fp", "tp", "tn")},
        }

    post = m("p4_postprocess.json")
    return {
        "argmax": point(m("P3-CLS-006_val.json")["rules"], "argmax"),
        "a15_rule": point(m("P3-CLS-006_val_a15.json")["rules"], "threshold"),
        "plane_accuracy": m("P3-PLN-002_val.json")["rules"]["argmax"]["overall"]["panel"]["accuracy"],
        "seg_dice_raw": m("P4-SEG-005_val_seg.json")["raw"]["tumor"]["overall"]["dice"]["mean"],
        "seg_dice_post": post["at_chosen"]["mean_dice"],
        "min_area": post["chosen_min_area"],
        "temperature": m("p3_calibration.json")["temperature"],
        "guard_t": m("p6_guard_threshold.json")["selection"]["chosen_t"],
    }


def tolerance_items(old: dict, new: dict) -> list[dict]:
    """The Brief's tolerances (R3), each against the record it is compared with."""

    def item(quantity: str, a, b, tol: float, source: str) -> dict:
        return {
            "quantity": quantity,
            "original": a,
            "reproduced": b,
            "tolerance": tol,
            "source": f"reports/metrics/{source}",
        }

    return [
        item(
            "classifier val macro-F1 (argmax)",
            old["argmax"]["macro_f1"],
            new["argmax"]["macro_f1"],
            0.010,
            "P3-CLS-006_val.json",
        ),
        item(
            "classifier val macro-F1 (A15 rule)",
            old["a15_rule"]["macro_f1"],
            new["a15_rule"]["macro_f1"],
            0.010,
            "P3-CLS-006_val_a15.json",
        ),
        item("plane val accuracy", old["plane_accuracy"], new["plane_accuracy"], 0.005, "P3-PLN-002_val.json"),
        item(
            "seg val mean Dice (min_area 0)", old["seg_dice_raw"], new["seg_dice_raw"], 0.010, "P4-SEG-005_val_seg.json"
        ),
        item(
            "seg val mean Dice (chosen min_area)",
            old["seg_dice_post"],
            new["seg_dice_post"],
            0.010,
            "p4_postprocess.json",
        ),
        item("temperature T", old["temperature"], new["temperature"], 0.05, "p3_calibration.json"),
        item("seg min_area (px)", old["min_area"], new["min_area"], 0, "p4_postprocess.json"),
        item("guard threshold t", old["guard_t"], new["guard_t"], 0, "p6_guard_threshold.json"),
    ]


def recompute(p: Places) -> None:
    check_dev_only()
    cal = calibrate(p)
    plane = evaluate_val("pln", p)
    seg_eval = json.loads((p.metrics / f"{p.run_id('seg')}_{SPLIT}_seg.json").read_text())["metrics"]
    area = min_area(p)
    guard = guard_threshold(p)
    old = originals()
    new = {
        "argmax": cal["argmax"],
        "a15_rule": cal["a15_rule"],
        "plane_accuracy": plane["rules"]["argmax"]["overall"]["panel"]["accuracy"],
        "seg_dice_raw": seg_eval["raw"]["tumor"]["overall"]["dice"]["mean"],
        "seg_dice_post": area["at_chosen"]["mean_dice"],
        "min_area": area["chosen_min_area"],
        "temperature": cal["temperature"],
        "guard_t": guard["selection"]["chosen_t"],
    }
    table = tolerance_table(tolerance_items(old, new))
    runs = {}
    for key, m in MODEL_PLAN.items():
        run = json.loads((p.metrics / f"{p.run_id(key)}.json").read_text())
        runs[p.run_id(key)] = {
            "source_run": m.source,
            "git_hash": run["git_hash"],
            "git_dirty": run["git_dirty"],
            "best_epoch": run["metrics"]["best_epoch"],
            "early_stop_epoch": run["metrics"]["early_stop_epoch"],
            "data_manifest_hash": run["data_manifest_hash"],
            "checkpoint_sha256": sha256_file(p.models / p.run_id(key) / "best.pt"),
        }
    metrics = {
        "smoke": p.smoke,
        "split": "dev fold 0 validation",
        "test_sets_read": False,
        "runs": runs,
        "tolerance_table": table,
        "n_pass": sum(r["verdict"] == "PASS" for r in table),
        "n_outside": sum(r["verdict"] == "OUTSIDE" for r in table),
        "a15_check": {
            "original": {k: old[k] for k in ("argmax", "a15_rule")},
            "reproduced": {k: new[k] for k in ("argmax", "a15_rule")},
        },
        "min_area": area,
        "guard": guard,
        "red_flag": {
            "cls_val_accuracy_ge_99": max(cal["argmax"]["accuracy"], cal["a15_rule"]["accuracy"]) >= 0.99,
            "seg_val_dice_ge_95": max(new["seg_dice_raw"], new["seg_dice_post"]) >= 0.95,
        },
        "note": "reproduction check only: no reported number changes; the headline stays with the released P3/P4 weights",
    }
    cfg = {
        "seed": 42,
        "paths": {"manifest_csv": "data/processed/manifest.csv"},
        "fold": FOLD,
        "smoke": p.smoke,
        "recipes": {p.run_id(k): recipe(k, p.smoke) for k in MODEL_PLAN},
    }
    path = write_metrics_json(
        p.metrics / OUT,
        run_id=RUN_ID,
        phase=7,
        task="REP",
        cfg=cfg,
        metrics=metrics,
        artifacts=[str((p.metrics / OUT).relative_to(REPO_ROOT))],
        split="dev fold 0 validation",
    )
    for r in table:
        say(
            f"{r['verdict']:7s} {r['quantity']}: original {r['original']} reproduced {r['reproduced']} (tolerance {r['tolerance']})"
        )
    say(f"red flags: {metrics['red_flag']} -> {path}")


# ------------------------------------------------------------------ review of a finished run (verdicts, exact match, L8)
TIMING_KEYS = ("sec", "vram")  # history columns that measure the machine, not the training
L8_ACCURACY = 0.99


def add_bands(table: list[dict]) -> list[dict]:
    """Band, 2x band and the FAR OUTSIDE mark (|difference| > 2x band; for "equal" rows any difference) per row."""
    out = []
    for r in table:
        d, band = r["difference"], r["tolerance"]
        far = r["verdict"] == "OUTSIDE" and (d is None or abs(d) > 2 * band + TOL_EPS)
        out.append({**r, "band": band, "two_x_band": 2 * band, "far_outside": far})
    return out


def same_history(a: list[dict], b: list[dict]) -> bool:
    """True if two epoch histories are equal in everything except timing and memory columns."""

    def strip(h: list[dict]) -> list[dict]:
        return [{k: v for k, v in row.items() if not any(t in k for t in TIMING_KEYS)} for row in h]

    return strip(a) == strip(b)


def binary_accuracy(tp: int, tn: int, n: int) -> float:
    """Tumor / no-tumor accuracy, the derived value L8 also covers."""
    return (tp + tn) / n


def exact_match(key: str, p: Places) -> dict:
    """Compare weights, epoch history and saved val predictions of one retrained model with its released run."""
    import numpy as np
    import torch

    source, new = MODEL_PLAN[key].source, p.run_id(key)
    a, b = (torch.load(MODELS / r / "best.pt", map_location="cpu", weights_only=False) for r in (source, new))
    sa, sb = a["state_dict"], b["state_dict"]
    runs = [json.loads((METRICS / f"{r}.json").read_text()) for r in (source, new)]
    # the segmenter keeps its history inside the run JSON, the classifiers in a second file
    hist = [
        r["metrics"].get("history") or json.loads((METRICS / f"{i}_history.json").read_text())["metrics"]["history"]
        for i, r in zip((source, new), runs)
    ]
    preds = {}
    for suffix in {"cls": ("val", "val_a15"), "pln": ("val",), "seg": ("val_seg",)}[key]:
        old = pd.read_parquet(REPO_ROOT / "reports" / "predictions" / f"{source}_{suffix}.parquet")
        got = pd.read_parquet(p.preds(key) / f"{new}_{suffix}.parquet")
        shared = [c for c in got.columns if c in old.columns]
        preds[suffix] = {
            "n_rows": [len(old), len(got)],
            "n_shared_columns": len(shared),
            "columns_only_in_original": [c for c in old.columns if c not in got.columns],
            "columns_only_in_retrain": [c for c in got.columns if c not in old.columns],
            "shared_columns_equal": bool(old[shared].equals(got[shared])),
        }
    out = {
        "source_run": source,
        "n_tensors": len(sa),
        "n_tensors_unequal": sum(k not in sb or not torch.equal(sa[k], sb[k]) for k in sa) + len(set(sb) - set(sa)),
        "n_epochs": [len(h) for h in hist],
        "history_equal_except_timing": same_history(*hist),
        "predictions": preds,
        "deterministic_algorithms": {
            "original": runs[0]["metrics"]["deterministic_algorithms"],
            "retrain": runs[1]["metrics"]["deterministic_algorithms"],
        },
        "git_hash": {"original": runs[0]["git_hash"], "retrain": runs[1]["git_hash"]},
        "same_env": runs[0]["env"] == runs[1]["env"],
    }
    if key == "seg":
        with (
            np.load(REPO_ROOT / "reports" / "predictions" / f"{source}_val_seg_masks.npz") as old,
            np.load(p.preds(key) / f"{new}_val_seg_masks.npz") as got,
        ):
            out["masks"] = {
                "n_arrays": len(old.files),
                "same_names": set(old.files) == set(got.files),
                "n_unequal": sum(k not in got.files or not np.array_equal(old[k], got[k]) for k in old.files),
            }
    return out


def review(p: Places) -> None:
    """Add the verdict bands, the exact-match evidence and the full L8 check to the tolerance record. Reads val files only."""
    path = p.metrics / OUT
    record = json.loads(path.read_text())
    m = record["metrics"]
    m["tolerance_table"] = add_bands(m["tolerance_table"])
    m["n_far_outside"] = sum(r["far_outside"] for r in m["tolerance_table"])
    m["exact_match"] = {p.run_id(k): exact_match(k, p) for k in MODEL_PLAN}

    sweep = json.loads((METRICS / "p4_postprocess.json").read_text())["metrics"]["sweep"]
    guard = json.loads((METRICS / "p6_guard_threshold.json").read_text())["metrics"]["false_warning"]["table"]
    m["selection_curves_equal"] = {
        "min_area_sweep": sweep == m["min_area"]["sweep"],
        "guard_false_warning_table": guard == m["guard"]["false_warning"]["table"],
    }

    n_val = m["exact_match"][p.run_id("cls")]["predictions"]["val"]["n_rows"][1]
    values = {
        f"classifier derived binary accuracy ({rule})": binary_accuracy(v["tp"], v["tn"], n_val)
        for rule, v in m["a15_check"]["reproduced"].items()
    }
    values.update(
        {f"classifier 4-class accuracy ({rule})": v["accuracy"] for rule, v in m["a15_check"]["reproduced"].items()}
    )
    for label, at in (("min_area 0", m["min_area"]["at_min_area_0"]), ("chosen min_area", m["min_area"]["at_chosen"])):
        tp, tn = at["n_tumor"] - at["n_tumor_empty"], at["n_no_tumor"] - at["n_fp"]
        values[f"segmenter mask-derived accuracy ({label})"] = binary_accuracy(tp, tn, at["n_tumor"] + at["n_no_tumor"])
    m["red_flag"].update(
        {
            "threshold_accuracy": L8_ACCURACY,
            "n_val": n_val,
            "accuracies": values,
            "at_or_above_threshold": [k for k, v in values.items() if v >= L8_ACCURACY],
            "plane": "exempt (CLAUDE.md L8)",
        }
    )
    m["explanations"] = {r["quantity"]: None for r in m["tolerance_table"] if r["verdict"] == "OUTSIDE"}
    m["review"] = {
        "timestamp": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(timespec="seconds"),
        "git_hash": git_state()[0],
        "git_dirty": git_state()[1],
        "code_hash": compute_code_hash(),
    }
    path.write_text(json.dumps(record, indent=2) + "\n")
    for r in m["tolerance_table"]:
        say(
            f"{r['verdict']:7s} {r['quantity']}: difference {r['difference']} band {r['band']} far_outside {r['far_outside']}"
        )
    for run_id, e in m["exact_match"].items():
        say(
            f"{run_id}: {e['n_tensors_unequal']}/{e['n_tensors']} tensors differ, history equal {e['history_equal_except_timing']}, "
            f"deterministic {e['deterministic_algorithms']}"
        )
    say(f"selection curves equal: {m['selection_curves_equal']}")
    say(f"L8 accuracies: {values}")


# ------------------------------------------------------------------ chain
def run(smoke: bool) -> int:
    p = places(smoke)
    preflight()
    say(f"{'SMOKE ' if smoke else ''}start; outputs under {p.models} and {p.metrics}")
    if not smoke:
        say(f"ETA (minutes, rounded up from the original runs): {ETA_MIN}, total about {sum(ETA_MIN.values())}")
    for stage in STAGES:  # one child process each, one after the other
        t0 = time.time()
        say(f"=== {stage}: start")
        cmd = [sys.executable, "-u", "-m", "btmri.report.repro_retrain", "stage", stage] + (
            ["--smoke"] if smoke else []
        )
        code = subprocess.run(cmd, cwd=REPO_ROOT).returncode
        say(f"=== {stage}: end, wall {time.time() - t0:.0f} s, exit {code}")
        if code:
            return code
    say("all stages finished")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("run", "stage", "review"))
    ap.add_argument("stage", nargs="?", choices=STAGES)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if a.command == "run":
        return run(a.smoke)
    p = places(a.smoke)
    if a.command == "review":
        review(p)
        return 0
    recompute(p) if a.stage == "recompute" else train(a.stage, p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
