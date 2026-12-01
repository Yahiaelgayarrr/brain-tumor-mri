"""Grad-CAM maps of P3-CLS-006 for one split (D-016; CLAUDE.md L1, L5).

``python -m btmri.xai.run --config configs/xai.yaml --split val``            pre-flight: maps, precision check, hand-check, figure
``python -m btmri.xai.run --config configs/xai.yaml --split internal_test --final``   the one logged test run: bf16 + fp32 maps

The explained class is the A15 decision read from the SAVED P3 predictions, so the maps explain what the evaluated (mixed-precision)
model decided. Both runs compute the maps in float32 and under P3's bf16 autocast. The validation run measured how much the two
differ and applied the pre-registered rule, which FAILED; the Sub-Director then decided (recorded in ``configs/xai.yaml`` before any
test scoring) that bf16 is primary and fp32 a labelled secondary row. The test run is refused without that record, or if the weights
or library differ from the validation run, and goes through the same test-set gate as ``btmri.eval``.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Callable, ContextManager

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from btmri.eval import gate, runner
from btmri.eval.metrics import decide_threshold
from btmri.train.engine import amp_dtype
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import DOCS, FIGURES, METRICS, REPORTS
from btmri.utils.run_meta import git_state
from btmri.xai import gradcam, model_io, val_report

SPLITS = ("val", "internal_test")
GATE_SUFFIX = " · gradcam"  # its own key in the test-set log: the P3 classification evaluation keeps its row
NPZ_LIMIT_BYTES = 10 * 1024 * 1024
PRECISION_NOTE = (
    "maps *_low: float32 forward and backward; *_low_bf16: forward and backward under P3's autocast, captured "
    "activations and gradients cast to float32. Pre-ReLU. class_target and p_tumor come from the saved P3 predictions. "
    "Which precision is primary: see the run's metrics JSON (internal_test: bf16)."
)


@dataclass
class SplitData:
    rows: pd.DataFrame  # basename, class_code (exclusions already removed)
    dataset: object  # yields (tensor, label, basename)
    saved: pd.DataFrame  # saved P3 predictions: image_id, prob_*, pred_threshold
    guard: ContextManager = field(default_factory=nullcontext)


def load_split(split: str, clf: model_io.Classifier) -> SplitData:
    """Rows, evaluation dataset and saved decisions. Test rows come only from the guarded loaders with ``final=True``."""
    fold = int(clf.cfg["fold"])
    if split == "val":
        rows = model_io.val_rows(fold)
        meta = pd.read_parquet(repo_path(clf.cfg["paths"]["metadata_parquet"]), columns=["basename", "mask_path"])
        meta = meta[meta["basename"].isin(set(rows["basename"]))]
        masks = [repo_path(p) for p in meta["mask_path"].dropna()]
        guard = model_io.val_only_guard([*model_io.val_image_paths(rows, clf.cfg), *masks])
        saved = pd.read_parquet(model_io.PREDICTIONS / f"{clf.run_id}_val_a15.parquet")
        return SplitData(rows, model_io.val_dataset(rows, clf), saved, guard)
    rows = runner.load_rows(split, fold, True)
    rows = rows[~rows["basename"].isin(runner.load_exclusions())].reset_index(drop=True)
    saved = pd.read_parquet(model_io.PREDICTIONS / f"{clf.run_id}_{split}.parquet")
    return SplitData(rows, runner.make_dataset(rows, clf.cfg, clf.spec, True), saved)


@dataclass
class Env:
    """Locations and data sources (tests inject fakes). The CLI has no flag that redirects the test-set log."""

    experiments_md: Path = DOCS / "03_EXPERIMENTS.md"
    metrics_dir: Path = METRICS
    predictions_dir: Path = REPORTS / "predictions"
    figures_dir: Path = FIGURES
    load_classifier: Callable = field(default=model_io.load_classifier)
    expected_sha: Callable = field(default=model_io.evaluated_checkpoint_sha)
    load_split: Callable = field(default=load_split)


def targets_from_saved(
    saved: pd.DataFrame, names: list[str], order: list[str], threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """(target class index, saved P(tumor)) per image in ``names`` order; stops if the saved table is not what A15 gives."""
    if saved["image_id"].duplicated().any() or set(saved["image_id"]) != set(names) or len(saved) != len(names):
        raise RuntimeError("saved predictions and images are not the same set: stop and ask")
    s = saved.set_index("image_id").loc[names]
    probs = s[[f"prob_{c}" for c in order]].to_numpy(float)
    no_idx = order.index("no")
    stored = np.array([order.index(c) for c in s["pred_threshold"]])
    if (decide_threshold(probs, threshold, no_idx) != stored).any():
        raise RuntimeError("saved pred_threshold is not the A15 decision of the saved probabilities: stop and ask")
    return stored, 1.0 - probs[:, no_idx]


def collect(cfg: dict, clf: model_io.Classifier, data: SplitData, bf16: bool) -> dict:
    """All maps of one split, in dataset order, with the library-equality difference of every image and layer."""
    gc = cfg["gradcam"]
    layers = {name: int(spec["map_size"]) for name, spec in gc["layers"].items()}
    precisions = {"fp32": None, **({"bf16": amp_dtype()} if bf16 else {})}
    names = list(data.dataset.basenames)
    target, p_tumor = targets_from_saved(data.saved, names, clf.order, clf.threshold)
    loader = DataLoader(
        data.dataset,
        batch_size=int(gc["batch_size"]),
        shuffle=False,
        num_workers=int(clf.cfg["train"]["num_workers"]),
        pin_memory=clf.device.type == "cuda",
    )
    low, diff, logits = ({(p, n): [] for p in precisions for n in layers} for _ in range(3))
    seconds = dict.fromkeys(precisions, 0.0)
    if clf.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start, seen = time.perf_counter(), []
    for x, _, batch_names in loader:
        i = len(seen)
        seen += list(batch_names)
        x = x.to(clf.device)
        for precision, dtype in precisions.items():
            t0 = time.perf_counter()
            for layer, size in layers.items():
                out = gradcam.compute_cams(
                    clf.model, x, target[i : i + len(batch_names)], gradcam.target_layer(clf.model, layer), size, dtype
                )
                low[precision, layer].append(out.low)
                logits[precision, layer].append(out.logits)
                diff[precision, layer].append(np.abs(gradcam.upsample(out.low) - out.library).max(axis=(1, 2)))
            seconds[precision] += time.perf_counter() - t0
    total = time.perf_counter() - start
    if seen != names:
        raise RuntimeError("loader order differs from the dataset order")
    memory = (
        {
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }
        if clf.device.type == "cuda"
        else {}
    )
    return {
        "names": names,
        "target": target,
        "p_tumor": p_tumor,
        "low": {k: np.concatenate(v) for k, v in low.items()},
        "diff": {k: np.concatenate(v) for k, v in diff.items()},
        "logits": {k: np.concatenate(v) for k, v in logits.items()},
        "runtime": {
            "total_seconds": total,
            "seconds_per_precision": seconds,
            "batch_size": int(gc["batch_size"]),
            **memory,
        },
    }


def library_equality(maps: dict, tolerance: float) -> dict:
    """max |our upsampling - library output| per precision and layer; above the tolerance on any image: stop."""
    per = {
        f"{p}_{n}": {
            "max_abs_diff": float(d.max()),
            "n_checked": int(len(d)),
            "n_above_tolerance": int((d > tolerance).sum()),
        }
        for (p, n), d in maps["diff"].items()
    }
    if any(v["n_above_tolerance"] for v in per.values()):
        raise RuntimeError(f"upsampling does not equal the library output, stop and ask: {per}")
    return {"tolerance": tolerance, "per_variant": per, "max_abs_diff": max(v["max_abs_diff"] for v in per.values())}


def decision_check(maps: dict, key: tuple[str, str], clf: model_io.Classifier, rows: pd.DataFrame) -> dict:
    """A15 decision of the forward pass the gradients came from, against the saved decision (the explained class)."""
    probs = model_io.calibrated(maps["logits"][key], clf)
    mine = model_io.decide(probs, clf)
    truth = rows.set_index("basename").loc[maps["names"], "class_code"].to_numpy()
    p_tumor = 1.0 - probs[:, clf.no_idx]
    listed = [
        {
            "basename": maps["names"][i],
            "class_true": str(truth[i]),
            "saved_decision": clf.order[maps["target"][i]],
            "this_pass_decision": clf.order[mine[i]],
            "p_tumor_saved": float(maps["p_tumor"][i]),
            "p_tumor_this_pass": float(p_tumor[i]),
        }
        for i in np.flatnonzero(mine != maps["target"])
    ]
    return {
        "n_differ": len(listed),
        "images": listed,
        "max_abs_dp_tumor_vs_saved": float(np.abs(p_tumor - maps["p_tumor"]).max()),
    }


def save_npz(path: Path, maps: dict, clf: model_io.Classifier, rows: pd.DataFrame) -> int:
    """Compressed maps + what is needed to use them without the model. Returns the file size, refused above 10 MB."""
    order = np.array(clf.order)
    fp32 = model_io.calibrated(maps["logits"]["fp32", "layer4"], clf)
    arrays = {f"{n}_low" + ("" if p == "fp32" else f"_{p}"): v.astype(np.float32) for (p, n), v in maps["low"].items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **arrays,
        basenames=np.array(maps["names"]),
        class_true=rows.set_index("basename").loc[maps["names"], "class_code"].to_numpy().astype(str),
        class_target=order[maps["target"]],
        p_tumor=maps["p_tumor"],
        fp32_decision=order[model_io.decide(fp32, clf)],
        model_sha256=np.array(clf.checkpoint_sha256),
        library_version=np.array(version("grad-cam")),
        precision_note=np.array(PRECISION_NOTE),
    )
    size = path.stat().st_size
    if size >= NPZ_LIMIT_BYTES:
        raise RuntimeError(f"{path} is {size} bytes, limit {NPZ_LIMIT_BYTES}")
    return size


def require_decision(cfg: dict) -> dict:
    """The precision rule failed on validation, so the test run needs the written decision on which maps are primary."""
    decision = cfg["gradcam"].get("precision_decision") or {}
    if (
        (decision.get("primary"), decision.get("secondary")) != ("bf16", "fp32")
        or not str(decision.get("text", "")).strip()
        or not str(decision.get("recorded_at", "")).strip()
    ):
        raise gate.GateError(
            "no recorded precision decision (primary bf16, secondary fp32) in the config: stop and ask"
        )
    return decision


def require_preflight(path: Path, checkpoint_sha: str) -> None:
    """The test run follows a validation run: it must exist and be about the same weights and library."""
    if not path.is_file():
        raise gate.GateError(f"no validation pre-flight at {path}: run --split val first")
    m = json.loads(path.read_text())["metrics"]
    if m["checkpoint_sha256"] != checkpoint_sha or m["library_version"] != version("grad-cam"):
        raise gate.GateError("checkpoint or grad-cam version differs from the validation pre-flight")


def _val_outputs(cfg: dict, env: Env, clf: model_io.Classifier, data: SplitData, maps: dict) -> dict:
    """Precision rule, hand-check JSON and figure (validation only)."""
    gc, eq = cfg["gradcam"], cfg["gradcam"]["equivalence"]
    per_layer = {
        n: gradcam.equivalence(maps["low"]["fp32", n], maps["low"]["bf16", n], float(eq["tolerance_px"]))
        for n in gc["layers"]
    }
    rule = gradcam.equivalence_rule(
        per_layer[eq["layer"]], float(eq["min_median_spearman"]), float(eq["min_share_within"])
    )

    index = {n: i for i, n in enumerate(maps["names"])}
    info = data.rows[["basename", "class_code"]]
    code = info.set_index("basename").loc[maps["names"], "class_code"].to_numpy()
    population = np.where(code == "no", "no_tumor", "tumor")
    profile = {
        n: gradcam.disagreement_profile(
            maps["low"]["fp32", n], maps["low"]["bf16", n], population, float(eq["tolerance_px"])
        )
        for n in gc["layers"]
    }
    first = sorted(info.loc[info["class_code"] != "no", "basename"])[0]
    i = index[first]
    low = maps["low"]["fp32", "layer4"][i]
    truth = info.set_index("basename")["class_code"]
    check = val_report.handcheck(
        first, str(truth[first]), clf.order[maps["target"][i]], low, gradcam.upsample(low[None])[0]
    )
    check_path = env.metrics_dir / "p5_gradcam_handcheck_val.json"
    write_metrics_json(
        check_path,
        run_id=gc["run_id"],
        phase=5,
        task="XAI",
        cfg=cfg,
        metrics=check,
        artifacts=[runner._rel(check_path)],
        split="dev fold-0 validation",
    )

    fc = gc["figure"]
    grid = val_report.pick_tiles(info, int(fc["tumor_per_class"]), int(fc["notumor"]), int(cfg["seed"]))
    tiles = [n for row in grid for n in row]
    paths = data.dataset.paths.set_index("basename")
    images, masks = val_report.read_images(
        {n: repo_path(paths.at[n, "img"]) for n in tiles},
        {n: None if truth[n] == "no" else repo_path(paths.at[n, "mask_path"]) for n in tiles},
    )
    heat = {
        layer: dict(zip(tiles, gradcam.upsample(maps["low"]["fp32", layer][[index[n] for n in tiles]])))
        for layer in gc["layers"]
    }
    titles = {
        n: f"true {val_report.CLASS_NAMES[truth[n]]}, target {val_report.CLASS_NAMES[clf.order[maps['target'][index[n]]]]}, "
        f"P(tumor) {maps['p_tumor'][index[n]]:.2f}"
        for n in tiles
    }
    figure = env.figures_dir / "p5_gradcam_val_preflight.png"
    val_report.preflight_figure(
        figure, grid, images, masks, heat, titles, float(fc["alpha"]), fc["cmap"], int(fc["dpi"])
    )
    return {
        "equivalence": {
            "layers": per_layer,
            "rule_layer": eq["layer"],
            "rule": rule,
            "descriptive_after_outcome": {
                "note": "added after the rule outcome was seen; no ground truth used; "
                "the rule above was applied to all images and is unchanged",
                "layers": profile,
            },
        },
        "figure_tiles": grid,
        "handcheck": runner._rel(check_path),
        "figure": runner._rel(figure),
    }


def _run(cfg: dict, split: str, env: Env, clf: model_io.Classifier, npz: Path, out: Path, run_id: str) -> dict:
    gc, is_val = cfg["gradcam"], split == "val"
    data = env.load_split(split, clf)
    with data.guard:
        n, expected = len(data.dataset.basenames), int(gc["expected_n"][split])
        if n != expected:
            raise RuntimeError(f"{split}: {n} images, expected {expected}: stop and ask")
        print(f"{split}: {n} images, ETA about {n / 784 * 30:.0f} s", flush=True)
        maps = collect(cfg, clf, data, bf16=True)
        equality = library_equality(maps, float(gc["library_equality_tolerance"]))
        zero = {
            f"{p}_{name}": [maps["names"][i] for i in np.flatnonzero(gradcam.is_all_zero(v))]
            for (p, name), v in maps["low"].items()
        }
        metrics = {
            "model_run_id": clf.run_id,
            "checkpoint_sha256": clf.checkpoint_sha256,
            "library": "pytorch-grad-cam (grad-cam)",
            "library_version": version("grad-cam"),
            "split": split,
            "n": n,
            "temperature": clf.temperature,
            "threshold": clf.threshold,
            "target": "A15 decision from the saved P3 predictions",
            "target_file": f"{clf.run_id}_{split}{'_a15' if is_val else ''}.parquet",
            "layers": {
                name: {**spec, "module": f"model.{name}[-1]", "shape_asserted": True}
                for name, spec in gc["layers"].items()
            },
            "upsampling": "scale_cam_image(scale_cam_image(np.maximum(low, 0), (256, 256)))",
            "primary_precision": "float32" if is_val else "bf16",
            "n_all_zero": {k: len(v) for k, v in zero.items()},
            "all_zero_images": zero,
            "library_equality": equality,
            "fp32_vs_saved_decision": decision_check(maps, ("fp32", "layer4"), clf, data.rows),
            "runtime": maps["runtime"],
        }
        metrics["bf16_dtype"] = str(amp_dtype()).replace("torch.", "")
        metrics["bf16_vs_saved_decision"] = decision_check(maps, ("bf16", "layer4"), clf, data.rows)
        if not is_val:
            metrics["secondary_precision"] = "float32"
            metrics["precision_decision"] = require_decision(cfg)
            metrics["scoring_allowed"] = metrics["bf16_vs_saved_decision"]["n_differ"] == 0
        if is_val:
            metrics["fp32_vs_saved_decision"]["expected_n_differ"] = int(gc["expected_fp32_differ_val"])
        metrics["npz_bytes"] = save_npz(npz, maps, clf, data.rows)
        extra = []
        if is_val:
            n_test = int(gc["expected_n"]["internal_test"])
            fp32_only = maps["runtime"]["total_seconds"] - maps["runtime"]["seconds_per_precision"]["bf16"]
            metrics["eta_internal_test"] = {
                "n": n_test,
                "seconds": fp32_only / n * n_test,
                "basis": "validation loop time without the bf16 passes, per image; excludes model loading",
            }
            metrics.update(_val_outputs(cfg, env, clf, data, maps))
            extra = [metrics["handcheck"], metrics["figure"]]
        write_metrics_json(
            out,
            run_id=run_id,
            phase=5,
            task="XAI",
            cfg=cfg,
            metrics=metrics,
            artifacts=[runner._rel(out), runner._rel(npz), *extra],
            split="dev fold-0 validation" if is_val else gate.SPLIT_LABELS[split],
        )
    return metrics


def run_split(cfg: dict, split: str, final: bool = False, env: Env | None = None) -> dict:
    """Maps of one split; a test split needs ``--final``, a passed pre-flight and a free row in the test-set log."""
    gate.check_request(split, final)  # before anything is opened
    if split not in SPLITS:
        raise gate.GateError(f"Grad-CAM runs on {SPLITS} only, not {split!r}")
    env, gc = env or Env(), cfg["gradcam"]
    clf = env.load_classifier(cfg["model_run"])
    if int(clf.cfg["fold"]) != int(cfg["fold"]):
        raise RuntimeError("config fold differs from the model's validation fold")
    if clf.checkpoint_sha256 != env.expected_sha(clf.run_id):
        raise RuntimeError("best.pt differs from the checkpoint the P3 validation evaluation recorded: stop and ask")
    run_id = gc["run_id"] if split == "val" else gc["internal_test_run_id"]
    npz = env.predictions_dir / f"{run_id}_{split}_cam.npz"
    out = env.metrics_dir / f"{run_id}.json"
    if split == "val":
        return _run(cfg, split, env, clf, npz, out, run_id)

    require_decision(cfg)
    require_preflight(env.metrics_dir / f"{gc['run_id']}.json", clf.checkpoint_sha256)
    key = clf.run_id + GATE_SUFFIX
    ticket = gate.claim(env.experiments_md, key, split, [npz, out])  # claimed before any test row is read
    try:
        metrics = _run(cfg, split, env, clf, npz, out, run_id)
    except BaseException as e:
        gate.replace_row(
            env.experiments_md,
            ticket,
            gate.make_row(
                gate.now(),
                key,
                "—",
                gate.SPLIT_LABELS[split],
                f"ABORTED ({type(e).__name__}): test rows may have been read; a re-run needs approval",
                "—",
                "—",
            ),
        )
        raise
    git_hash, dirty = git_state()
    gate.replace_row(
        env.experiments_md,
        ticket,
        gate.make_row(
            gate.now(),
            key,
            f"{clf.cfg['model']['name']} (tumor4), frozen",
            gate.SPLIT_LABELS[split],
            f"final XAI run {run_id} (--final): bf16 (primary) and fp32 (secondary) Grad-CAM maps saved; n={metrics['n']}; git {git_hash}{'+dirty' if dirty else ''}",
            f"`{runner._rel(out)}`",
            "first Grad-CAM pass (gate)",
        ),
    )
    return metrics


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/xai.yaml")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--final", action="store_true", help="required for internal_test (CLAUDE.md L5)")
    args = ap.parse_args(argv)
    gate.check_request(args.split, args.final)
    m = run_split(load_config(repo_path(args.config)), args.split, args.final)
    print("n", m["n"], "| library equality max diff", m["library_equality"]["max_abs_diff"])
    print("all-zero maps", m["n_all_zero"])
    print("fp32 vs saved decision differs:", m["fp32_vs_saved_decision"]["n_differ"])
    print("runtime", m["runtime"], "| npz bytes", m["npz_bytes"])
    print("bf16 vs saved decision differs:", m["bf16_vs_saved_decision"]["n_differ"])
    if args.split != "val" and not m["scoring_allowed"]:
        print("STOP: bf16 decisions differ from the saved ones. Do not score; ask first.")
        raise SystemExit(3)
    if args.split == "val":
        for name, s in m["equivalence"]["layers"].items():
            print(name, s)
        print("rule", m["equivalence"]["rule"])
        print("ETA internal_test", m["eta_internal_test"])


if __name__ == "__main__":
    main()
