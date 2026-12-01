"""R4: do the released checkpoints reproduce the committed prediction files?  (Brief exception E-P7)

``python -m btmri.report.repro_weights``              (``make repro-weights``: sha256 check of models/ first)
``python -m btmri.report.repro_weights --val-only``   fold-0 validation only, no test set opened

Why: a reported number is only tied to the released weights if running those weights again gives the saved per-image outputs. So the
evaluation's own loaders, datasets, batch sizes and forward passes are called again, and only *equality with the saved file* is
recorded. No metric against labels is reported or saved here, and nothing is chosen or tuned. (The counterfactual helpers of the
evaluation also compute summaries internally; those are thrown away.)

Settings of every comparison (temperature, thresholds, min-area, counterfactual, batch size) are read from the committed JSON of the
run that wrote the file, because they differ between files (e.g. the segmentation val file predates the min-area choice).

Order and gate: every validation comparison first; any FAIL stops before a test set is read. Each model x test set gets its own row
in the test-set log, written *before* its rows are read (L5); the first FAIL stops the run. New predictions go only to
``logs/p7_r4_preds/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from btmri.eval import gate, runner, seg_runner
from btmri.eval.calibration import load_calibration, load_rule_set
from btmri.eval.metrics import decide_threshold
from btmri.eval.predictions import predictions_frame, sample_info
from btmri.eval.seg_predict import CF_PREFIX, load_masks, predict_masks, save_masks
from btmri.models.seg import build_unet
from btmri.train.data import task_spec
from btmri.train.engine import amp_dtype, predict
from btmri.utils.metrics_io import load_config, repo_path, sha256_file, write_metrics_json
from btmri.utils.paths import DOCS, LOGS, METRICS, MODELS, REPORTS
from btmri.utils.run_meta import git_state
from btmri.utils.seed import set_seed
from btmri.xai import model_io
from btmri.xai import run as xai_run

RUN_ID = "P7-REP-004"
OUT = "p7_repro_weights.json"
CLS_RUN, PLN_RUN, SEG_RUN = "P3-CLS-006", "P3-PLN-002", "P4-SEG-005"
CAM_RUNS = {"val": "P5-XAI-002", "internal_test": "P5-XAI-003"}
SAVED = REPORTS / "predictions"
SCRATCH = LOGS / "p7_r4_preds"
EXPERIMENTS = DOCS / "03_EXPERIMENTS.md"

EXACT, BF16, FAIL = "EXACT", "BF16-TOL", "FAIL"
EXACT_TOL = 1e-6  # task: max |Δp| (and CAM |Δ|) of an exact reproduction
PROB_TOL, DICE_TOL = 1e-4, 0.999  # documented bf16 tolerance (A22; reports/metrics/p6_parity.json)
BF16_LABEL = "within documented bf16 tolerance"
CAM_KEYS = ("layer4_low", "layer3_low", "layer4_low_bf16", "layer3_low_bf16")
APPROVED = "Brief exception E-P7"
REASON = "reproduction (E-P7): saved predictions re-computed and compared; nothing chosen"


class Mismatch(RuntimeError):
    """The two sides do not describe the same images / columns, so no difference between them means anything."""


def say(msg: str) -> None:
    print(f"[repro-weights] {msg}", flush=True)


# ------------------------------------------------------------------ pure comparisons
def _same_ids(saved, new, what: str) -> None:
    if list(saved) != list(new):
        raise Mismatch(f"{what}: image IDs differ or are in another order ({len(saved)} saved, {len(new)} recomputed)")


def _max_abs(a: np.ndarray, b: np.ndarray, what: str) -> float:
    """max |a - b|; a missing value (NaN) must be missing on both sides."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or (np.isnan(a) != np.isnan(b)).any():
        raise Mismatch(f"{what}: shape or missing-value pattern differs")
    d = np.abs(a - b)[~np.isnan(a)]
    return float(d.max()) if d.size else 0.0


def compare_tables(saved: pd.DataFrame, new: pd.DataFrame) -> dict:
    """Column-by-column equality of two prediction tables over the same images in the same order."""
    _same_ids(saved["image_id"], new["image_id"], "table")
    if set(saved.columns) != set(new.columns):
        raise Mismatch(
            f"columns differ: only saved {sorted(set(saved) - set(new))}, only new {sorted(set(new) - set(saved))}"
        )
    max_abs, n_differ = {}, {}
    for col in saved.columns:
        a, b = saved[col], new[col]
        if pd.api.types.is_float_dtype(a) or pd.api.types.is_float_dtype(b):
            max_abs[col] = _max_abs(a.to_numpy(float), b.to_numpy(float), col)
        else:
            va, vb = a.to_numpy(object), b.to_numpy(object)
            n_differ[col] = int(sum(not (x == y or (pd.isna(x) and pd.isna(y))) for x, y in zip(va, vb)))
    return {"n": int(len(saved)), "max_abs_diff_per_column": max_abs, "n_differ_per_column": n_differ}


def classifier_summary(cmp: dict) -> dict:
    """The numbers the verdict uses: probability differences and the count of equal decisions and labels."""
    probs = {c: v for c, v in cmp["max_abs_diff_per_column"].items() if c.startswith("prob_") or c.endswith("_prob_no")}
    logits = [v for c, v in cmp["max_abs_diff_per_column"].items() if "logit_" in c]
    other = {c: v for c, v in cmp["max_abs_diff_per_column"].items() if c not in probs and "logit_" not in c}
    n = cmp["n"]
    out = {
        "n": n,
        "max_abs_dp_per_column": probs,
        "max_abs_dp": max(probs.values()),
        "max_abs_dlogit": max(logits),
        "n_argmax_equal": n - cmp["n_differ_per_column"]["pred_argmax"],
        "n_a15_equal": n - cmp["n_differ_per_column"]["pred_threshold"]
        if "pred_threshold" in cmp["n_differ_per_column"]
        else None,
        "max_abs_diff_other_numeric": max(other.values(), default=0.0),
        "n_differ_per_column": cmp["n_differ_per_column"],
    }
    return out


def verdict_probs(summary: dict) -> str:
    """EXACT / BF16-TOL / FAIL. Any changed label, decision or non-probability value is a FAIL, whatever |Δp| is."""
    if any(summary["n_differ_per_column"].values()) or summary["max_abs_diff_other_numeric"] > EXACT_TOL:
        return FAIL
    if summary["max_abs_dp"] <= EXACT_TOL:
        return EXACT
    return BF16 if summary["max_abs_dp"] <= PROB_TOL else FAIL


def compare_masks(saved: dict[str, np.ndarray], new: dict[str, np.ndarray]) -> dict:
    """Per-image mask equality; Dice here is between the two predictions (1 when both are empty), never against ground truth."""
    _same_ids(sorted(saved), sorted(new), "masks")
    identical, min_dice = 0, 1.0
    for name, a in saved.items():
        b = new[name]
        if a.shape != b.shape:
            raise Mismatch(f"mask shape differs for {name}")
        identical += int(np.array_equal(a, b))
        total = int(a.sum()) + int(b.sum())
        min_dice = min(min_dice, 2.0 * int((a & b).sum()) / total if total else 1.0)
    return {"n": len(saved), "n_identical": identical, "min_dice_new_vs_saved": float(min_dice)}


def verdict_masks(masks: list[dict], columns: dict) -> str:
    """EXACT needs every mask identical and every per-image column equal; BF16-TOL needs min Dice >= 0.999."""
    columns_equal = (
        not any(columns["n_differ_per_column"].values())
        and max(columns["max_abs_diff_per_column"].values(), default=0.0) <= EXACT_TOL
    )
    if all(m["n_identical"] == m["n"] for m in masks):
        return EXACT if columns_equal else FAIL  # same masks must give the same columns
    return BF16 if min(m["min_dice_new_vs_saved"] for m in masks) >= DICE_TOL else FAIL


def compare_maps(saved: np.ndarray, new: np.ndarray) -> dict:
    """max |Δ| per CAM map and the count of identical maps (N x h x w)."""
    if saved.shape != new.shape:
        raise Mismatch(f"map stacks differ in shape: {saved.shape} vs {new.shape}")
    per_map = np.abs(saved.astype(np.float64) - new.astype(np.float64)).reshape(len(saved), -1).max(axis=1)
    return {
        "n": int(len(saved)),
        "n_identical": int(sum(np.array_equal(a, b) for a, b in zip(saved, new))),
        "max_abs_diff": float(per_map.max()),
        "n_above_exact_tolerance": int((per_map > EXACT_TOL).sum()),
    }


def verdict_maps(maps: dict[str, dict]) -> str:
    """The documented bf16 tolerance names probabilities and Dice only, so a CAM difference above 1e-6 is not covered: FAIL."""
    return EXACT if max(m["max_abs_diff"] for m in maps.values()) <= EXACT_TOL else FAIL


# ------------------------------------------------------------------ inputs shared by the recomputations
def committed(stem: str) -> dict:
    return json.loads((METRICS / f"{stem}.json").read_text())


def check_run(record: dict, run_id: str, cfg: dict) -> None:
    """The released weights and config must be the ones the committed run recorded."""
    m = record["metrics"]
    if m["checkpoint_sha256"] != sha256_file(MODELS / run_id / "best.pt"):
        raise Mismatch(f"{run_id}: best.pt differs from the checkpoint the run recorded")
    for key in ("batch_size", "num_workers"):
        if cfg["train"][key] != record["config"]["train"][key]:
            raise Mismatch(f"{run_id}: released config train.{key} differs from the run's")


def split_rows(split: str, fold: int) -> pd.DataFrame:
    """The evaluation's own row loading: guarded loader, exclusions removed except on the official set (flagged there)."""
    rows = runner.load_rows(split, fold, split != "val").reset_index(drop=True)
    if split != "official":
        rows = rows[~rows["basename"].isin(runner.load_exclusions())].reset_index(drop=True)
    return rows


def device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("R4 compares GPU bf16 outputs: no CUDA device")
    return torch.device("cuda")


# ------------------------------------------------------------------ classifier and plane
def recompute_classifier(run_id: str, split: str, record: dict, rules: bool) -> pd.DataFrame:
    """The prediction table of ``btmri.eval`` for one saved run, without any of its metrics."""
    model_dir, m = MODELS / run_id, record["metrics"]
    cfg = yaml.safe_load((model_dir / "config.yaml").read_text())
    check_run(record, run_id, cfg)
    spec = task_spec(cfg)
    order, fold = list(spec.order), int(cfg["fold"])
    temperature, threshold = m["temperature"], m["threshold"]
    if temperature is not None and (temperature, threshold) != load_calibration(model_dir):
        raise Mismatch(f"{run_id}: released calibration/threshold differ from the run's")
    set_seed(int(cfg["seed"]))
    dev, dtype = device(), amp_dtype()
    model, _ = runner._load_model(model_dir, cfg, len(order), dev)
    rows = split_rows(split, fold)
    ds = runner.make_dataset(rows, cfg, spec, split != "val")
    rows = rows.set_index("basename").loc[ds.basenames].reset_index()
    logits, y, names = predict(model, runner._loader(ds, cfg), dev, dtype)
    if names != ds.basenames:
        raise Mismatch("prediction order changed")
    cluster = runner.CLUSTER_COL[split]
    df = predictions_frame(names, y, logits, order, cluster, rows[cluster], sample_info(names, cfg), temperature)
    if spec.name == "plane":
        df["tumor_class"] = rows["class_code"].to_numpy()
    if split == "official":
        df["is_excluded"] = rows["is_excluded"].astype(bool).to_numpy()
    if rules and threshold is not None:
        extra = load_rule_set(model_dir)["extra_thresholds"]
        thresholds = {"threshold": threshold, **extra}
        if thresholds != m["rule_thresholds"]:
            raise Mismatch(f"{run_id}: released rule thresholds differ from the run's")
        probs = df[[f"prob_{c}" for c in order]].to_numpy(float)
        for name, t in thresholds.items():
            df[f"pred_{name}"] = [order[i] for i in decide_threshold(probs, t, order.index("no"))]
    if "counterfactual" in m:  # the saved file has cf_* columns: same helper, its summary is discarded
        rule = m["counterfactual"]["rule"]
        env = runner.EvalEnv()
        _, df = runner._counterfactual(
            env,
            model,
            df,
            order,
            cluster,
            cfg,
            split != "val",
            temperature,
            threshold,
            rule,
            1,
            int(cfg["seed"]),
            dev,
            dtype,
        )
    return df


def classifier_job(run_id: str, split: str, suffix: str = "") -> dict:
    stem = f"{run_id}_{split}{suffix}"
    record = committed(stem)
    saved = pd.read_parquet(SAVED / f"{stem}.parquet")
    new = recompute_classifier(run_id, split, record, rules="pred_threshold" in saved.columns)
    new.to_parquet(SCRATCH / f"{stem}.parquet", index=False)
    summary = classifier_summary(compare_tables(saved, new))
    return {
        "saved_file": f"reports/predictions/{stem}.parquet",
        "batch_size": record["config"]["train"]["batch_size"],
        **summary,
        "verdict": verdict_probs(summary),
    }


# ------------------------------------------------------------------ segmentation
def seg_job(split: str) -> dict:
    stem = f"{SEG_RUN}_{split}_seg"
    record = committed(stem)
    m = record["metrics"]
    model_dir = MODELS / SEG_RUN
    cfg = yaml.safe_load((model_dir / "config.yaml").read_text())
    check_run(record, SEG_RUN, cfg)
    min_area = int(m["min_area"])
    if min_area and min_area != seg_runner.configured_min_area(model_dir, cfg)[0]:
        raise Mismatch("released postprocess.json differs from the run's min_area")
    set_seed(int(cfg["seed"]))
    if not cfg["train"]["deterministic"]:
        torch.use_deterministic_algorithms(False)
    dev, dtype, final = device(), amp_dtype(), split != "val"
    model = build_unet(cfg["model"], pretrained=False)
    model.load_state_dict(torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True)["state_dict"])
    model = model.to(dev).eval()
    rows = split_rows(split, int(cfg["fold"]))
    flags = dict(zip(rows["basename"], rows["is_excluded"].astype(bool))) if split == "official" else {}
    ds = seg_runner.make_seg_dataset(rows, cfg, final)
    preds, gts, names, _, _ = predict_masks(model, seg_runner._loader(ds, cfg), dev, dtype)
    if names != ds.basenames:
        raise Mismatch("prediction order changed")
    df = seg_runner.prediction_table(names, preds, gts, seg_runner.seg_sample_info(names, cfg), min_area)
    if split == "official":
        df["is_excluded"] = [flags[n] for n in names]
    masks = dict(zip(names, preds))
    if "counterfactual" in m:
        env = seg_runner.SegEvalEnv()
        df, _, cf_masks = seg_runner.counterfactual_columns(
            env,
            model,
            df,
            dict(zip(names, gts)),
            cfg,
            runner.CLUSTER_COL[split],
            final,
            min_area,
            1,
            int(cfg["seed"]),
            dev,
            dtype,
        )
        masks.update({CF_PREFIX + k: v for k, v in cf_masks.items()})
    df.to_parquet(SCRATCH / f"{stem}.parquet", index=False)
    new_path = save_masks(SCRATCH / f"{stem}_masks.npz", masks)
    saved_path = SAVED / f"{stem}_masks.npz"
    mask_cmp = {"masks": compare_masks(load_masks(saved_path), load_masks(new_path))}
    if "counterfactual" in m:
        mask_cmp["counterfactual_masks"] = compare_masks(
            load_masks(saved_path, CF_PREFIX), load_masks(new_path, CF_PREFIX)
        )
    columns = compare_tables(pd.read_parquet(SAVED / f"{stem}.parquet"), df)
    return {
        "saved_file": f"reports/predictions/{stem}.parquet",
        "batch_size": record["config"]["train"]["batch_size"],
        "min_area": min_area,
        "n": columns["n"],
        **mask_cmp,
        "n_columns_compared": len(columns["max_abs_diff_per_column"]) + len(columns["n_differ_per_column"]),
        "max_abs_diff_numeric_columns": max(columns["max_abs_diff_per_column"].values(), default=0.0),
        "n_differ_other_columns": int(sum(columns["n_differ_per_column"].values())),
        "verdict": verdict_masks(list(mask_cmp.values()), columns),
    }


# ------------------------------------------------------------------ Grad-CAM
def cam_job(split: str) -> dict:
    run_id = CAM_RUNS[split]
    record = committed(run_id)
    cfg = load_config(repo_path("configs/xai.yaml"))
    if cfg["gradcam"]["batch_size"] != record["config"]["gradcam"]["batch_size"]:
        raise Mismatch("configs/xai.yaml gradcam.batch_size differs from the run's")
    path = SAVED / f"{run_id}_{split}_cam.npz"
    with np.load(path) as z:
        saved = {k: z[k] for k in z.files}
    clf = model_io.load_classifier(CLS_RUN)
    if clf.checkpoint_sha256 != record["metrics"]["checkpoint_sha256"]:
        raise Mismatch("best.pt differs from the checkpoint the Grad-CAM run recorded")
    data = xai_run.load_split(split, clf)
    with data.guard:
        maps = xai_run.collect(cfg, clf, data, bf16=True)
        new_path = SCRATCH / f"{run_id}_{split}_cam.npz"
        xai_run.save_npz(new_path, maps, clf, data.rows)
    with np.load(new_path) as z:
        new = {k: z[k] for k in z.files}
    _same_ids(saved["basenames"].tolist(), new["basenames"].tolist(), "cam")
    per = {k: compare_maps(saved[k], new[k]) for k in CAM_KEYS}
    meta = {k: int((saved[k] != new[k]).sum()) for k in ("class_true", "class_target", "fp32_decision")}
    dp = float(np.abs(saved["p_tumor"] - new["p_tumor"]).max())
    return {
        "saved_file": f"reports/predictions/{path.name}",
        "batch_size": cfg["gradcam"]["batch_size"],
        "n": len(new["basenames"]),
        "maps": per,
        "max_abs_diff": max(v["max_abs_diff"] for v in per.values()),
        "n_differ_stored_labels": meta,
        "max_abs_diff_p_tumor": dp,
        "verdict": FAIL if any(meta.values()) or dp > EXACT_TOL else verdict_maps(per),
    }


# ------------------------------------------------------------------ order, test log, output
def val_jobs() -> list[tuple[str, str, object]]:
    return [
        ("classifier", "val", lambda: classifier_job(CLS_RUN, "val")),
        ("classifier", "val_a15", lambda: classifier_job(CLS_RUN, "val", "_a15")),
        ("plane", "val", lambda: classifier_job(PLN_RUN, "val")),
        ("segmenter", "val", lambda: seg_job("val")),
        ("gradcam", "val", lambda: cam_job("val")),
    ]


def test_jobs() -> list[tuple[str, str, object]]:
    jobs: list[tuple[str, str, object]] = []
    for split in gate.TEST_SPLITS:
        jobs += [
            ("classifier", split, lambda s=split: classifier_job(CLS_RUN, s)),
            ("plane", split, lambda s=split: classifier_job(PLN_RUN, s)),
            ("segmenter", split, lambda s=split: seg_job(s)),
        ]
    jobs.append(("gradcam", "internal_test", lambda: cam_job("internal_test")))
    return jobs


MODEL_KEY = {
    "classifier": (CLS_RUN, "resnet50 (tumor4)"),
    "plane": (PLN_RUN, "efficientnet_b0 (plane)"),
    "segmenter": (SEG_RUN, "U-Net resnet34 (seg)"),
    "gradcam": (f"{CLS_RUN} · gradcam", "resnet50 (tumor4), Grad-CAM"),
}


def log_row(section: str, split: str, reason: str) -> str:
    key, model = MODEL_KEY[section]
    return gate.make_row(
        gate.now(),
        f"{RUN_ID} · {key}",
        model,
        gate.SPLIT_LABELS[split],
        reason,
        f"`reports/metrics/{OUT}` → {section}.{split}",
        APPROVED,
    )


def append_row(log_path: Path, row: str) -> None:
    """Append to the test-set log. Every run adds its own rows (L5): a repeat of ``make reproduce`` is recorded again."""
    with gate._locked_lines(Path(log_path)) as lines:
        start, end = gate._section(lines)
        lines.insert(max(i for i in range(start, end) if lines[i].startswith("|")) + 1, row)


def run_job(section: str, split: str, job) -> dict:
    began = time.monotonic()
    result = job()
    result["wall_seconds"] = round(time.monotonic() - began, 1)
    if result["verdict"] == BF16:
        result["label"] = BF16_LABEL
    say(f"{section:10s} {split:13s} n={result['n']} {result['verdict']} ({result['wall_seconds']}s)")
    return result


def run(val_only: bool = False, log_path: Path = EXPERIMENTS) -> int:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    git_hash, dirty = git_state()
    began = time.monotonic()
    metrics: dict = {
        "purpose": REASON,
        "exception": APPROVED,
        "label_metrics_computed": False,
        "red_flag_check": "not applicable: no metric against labels is computed",
        "tolerances": {
            "exact_max_abs": EXACT_TOL,
            "bf16_prob": PROB_TOL,
            "bf16_min_dice": DICE_TOL,
            "gradcam": "max |Δ| <= 1e-6; no bf16 band is documented for CAM maps",
        },
        "amp_dtype": str(amp_dtype()).replace("torch.", ""),
        "scratch": "logs/p7_r4_preds (git-ignored)",
        "git_at_start": {"hash": git_hash, "dirty": dirty},
        "test_sets_read": False,
        "complete": False,
    }
    out = SCRATCH / OUT if val_only else METRICS / OUT

    def write(status: str) -> None:
        metrics["status"] = status
        metrics["wall_seconds"] = round(time.monotonic() - began, 1)
        cfg = {
            "seed": 42,
            "paths": {"manifest_csv": "data/processed/manifest.csv"},
            "models": [CLS_RUN, PLN_RUN, SEG_RUN],
            "released_weights": "configs/models.yaml",
        }
        write_metrics_json(
            out,
            run_id=RUN_ID,
            phase=7,
            task="REP",
            cfg=cfg,
            metrics=metrics,
            artifacts=[f"reports/metrics/{OUT}"],
            split="fold-0 val" if val_only else "fold-0 val + test sets",
        )

    def one(section: str, split: str, job) -> bool:
        metrics.setdefault(section, {})[split] = result = run_job(section, split, job)
        return result["verdict"] != FAIL

    results = [one(*j) for j in val_jobs()]  # every val comparison runs, so a failure is fully described
    metrics["val_gate_passed"] = all(results)
    if not all(results):
        write("STOPPED: a validation comparison is outside tolerance; no test set was read")
        say(f"STOP: validation outside tolerance, see {out}")
        return 3
    if val_only:
        write("validation only")
        return 0
    for section, split, job in test_jobs():
        row = log_row(section, split, f"INCOMPLETE {REASON}")
        append_row(log_path, row)  # claimed before any test row is read
        metrics["test_sets_read"] = True
        try:
            ok = one(section, split, job)
        except BaseException as e:
            gate.replace_row(log_path, row, log_row(section, split, f"ABORTED ({type(e).__name__}) {REASON}"))
            write(f"ABORTED at {section}/{split}")
            raise
        res = metrics[section][split]
        note = f"{REASON}; n={res['n']}; verdict {res['verdict']}" + (
            f" ({BF16_LABEL})" if res["verdict"] == BF16 else ""
        )
        gate.replace_row(log_path, row, log_row(section, split, note))
        if not ok:
            write(f"STOPPED: {section}/{split} outside tolerance")
            say(f"STOP: {section}/{split} outside tolerance, see {out}")
            return 3
    metrics["complete"] = True
    write("all comparisons within tolerance")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-only", action="store_true", help="no test set is opened; JSON goes to the scratch folder")
    return run(ap.parse_args(argv).val_only)


if __name__ == "__main__":
    sys.exit(main())
