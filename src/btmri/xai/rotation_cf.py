"""A19 orientation counterfactual: turn fold-0 val images and see where the predicted probability goes.

``python -m btmri.xai.rotation_cf --config configs/xai.yaml``

Why: BRISC's coronal and sagittal no-tumor images are often rotated or inverted (A19 review), so "unusual orientation" could be a cue
for "no tumor". A *counterfactual* changes one thing and keeps the rest: here only the orientation of the same image. If the
probability a turned tumor image loses goes mainly to "no tumor", that is evidence of the cue; if it spreads over the other classes,
the model is just confused by an unfamiliar input. Inference only, no label is used to choose anything, no test image is opened.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from btmri.data.datasets import read_gray3
from btmri.eval.bootstrap import cluster_bootstrap
from btmri.utils.metrics_io import json_safe, load_config, repo_path, write_metrics_json
from btmri.utils.paths import FIGURES, METRICS
from btmri.xai import model_io

# All act on the 256x256 H x W x 3 uint8 image BEFORE normalization; the image is square, so the shape never changes.
TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "identity": lambda a: a,
    "hflip": lambda a: a[:, ::-1],
    "rot90cw": lambda a: np.rot90(a, k=-1, axes=(0, 1)),
    "rot90ccw": lambda a: np.rot90(a, k=1, axes=(0, 1)),
    "rot180": lambda a: np.rot90(a, k=2, axes=(0, 1)),
    "vflip": lambda a: a[::-1],
}
UNDEFINED = "undefined (no loss of true-class probability)"
CONCENTRATED = "concentrated on no-tumor (orientation-shortcut evidence)"
DIFFUSE = "not concentrated (generic out-of-distribution)"
PARQUET_NAME = "{run_id}_val_rotation_cf.parquet"


class TransformedDataset(Dataset):
    """The evaluation dataset with one geometric operation applied before its own normalization."""

    def __init__(self, base, op: Callable[[np.ndarray], np.ndarray]):
        self.base, self.op = base, op
        self.basenames = base.basenames

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        img = np.ascontiguousarray(self.op(read_gray3(self.base.paths.at[i, "img"])))
        return self.base.transform(image=img)["image"], int(self.base.labels[i]), self.basenames[i]


def per_image_table(
    info: pd.DataFrame,
    order: list[str],
    transform: str,
    probs: np.ndarray,
    pred: np.ndarray,
    base_probs: np.ndarray,
    base_pred: np.ndarray,
) -> pd.DataFrame:
    """One row per image for one transform: probabilities, A15 decision and the changes against the untransformed image."""
    no_idx = order.index("no")
    truth = np.array([order.index(c) for c in info["class_code"]])
    delta = probs - base_probs
    rows = np.arange(len(info))
    tumor = truth != no_idx
    out = info.reset_index(drop=True).copy()
    out["population"] = np.where(tumor, "tumor", "no_tumor")
    out["transform"] = transform
    for i, c in enumerate(order):
        out[f"p_{c}"] = probs[:, i]
        out[f"p_orig_{c}"] = base_probs[:, i]
    out["pred"] = np.array(order)[pred]
    out["pred_orig"] = np.array(order)[base_pred]
    out["dp_no"] = delta[:, no_idx]
    out["dp_true"] = delta[rows, truth]
    # tumor images: the two tumor classes that are not the true one, summed, so dp_no + dp_true + dp_other = 0
    out["dp_other_tumor"] = np.where(tumor, -delta[:, no_idx] - delta[rows, truth], np.nan)
    return out


def tumor_stats(d: pd.DataFrame) -> dict[str, float]:
    """Numbers of the tumor population on one sample. Flips are counted among images called tumor on the original."""
    was_tumor = (d["pred_orig"] != "no").to_numpy()
    now = d["pred"].to_numpy()
    n = int(was_tumor.sum())
    dp_no, loss = float(d["dp_no"].mean()), float(-d["dp_true"].mean())
    return {
        "mean_dp_no": dp_no,
        "mean_dp_true": float(d["dp_true"].mean()),
        "mean_dp_other_tumor": float(d["dp_other_tumor"].mean()),
        "mean_loss_true": loss,
        "concentration_index": dp_no / loss if loss > 0 else float("nan"),
        "flip_to_no": float((was_tumor & (now == "no")).sum() / n) if n else float("nan"),
        "flip_to_other_tumor": float((was_tumor & (now != "no") & (now != d["pred_orig"].to_numpy())).sum() / n)
        if n
        else float("nan"),
    }


def no_tumor_stats(d: pd.DataFrame) -> dict[str, float]:
    """Numbers of the no-tumor population on one sample. Flips are counted among images called "no" on the original."""
    was_no = (d["pred_orig"] == "no").to_numpy()
    n = int(was_no.sum())
    return {
        "mean_dp_no": float(d["dp_no"].mean()),
        "flip_to_tumor": float((was_no & (d["pred"] != "no").to_numpy()).sum() / n) if n else float("nan"),
    }


def concentration_reading(loss_ci: dict, index_ci: dict, uniform_share: float) -> dict:
    """Pre-registered reading of the concentration index = mean dP(no tumor) / mean(-dP(true class)).

    With no demonstrable loss of true-class probability (the loss interval reaches zero or below) the ratio has no meaning.
    Otherwise "concentrated" needs the interval's LOWER end above the share an even spread over three classes would give.
    """
    if not loss_ci["lo"] > 0:
        return {"index": None, "reading": UNDEFINED}
    return {"index": index_ci, "reading": CONCENTRATED if index_ci["lo"] > uniform_share else DIFFUSE}


def summarize(table: pd.DataFrame, cluster_col: str, n_boot: int, seed: int, uniform_share: float) -> dict:
    """Both populations of one transform, each with cluster-bootstrap 95% intervals."""
    out = {}
    for population, fn, called in (
        ("tumor", tumor_stats, lambda d: d["pred_orig"] != "no"),
        ("no_tumor", no_tumor_stats, lambda d: d["pred_orig"] == "no"),
    ):
        d = table[table["population"] == population]
        ci = cluster_bootstrap(fn, d, cluster_col, n_boot, seed)
        was = d[called(d)]
        block = {"n": int(len(d)), "n_clusters": int(d[cluster_col].nunique()), "n_flip_denominator": int(len(was))}
        if population == "tumor":
            index = ci.pop("concentration_index")
            block.update(
                {
                    "n_flip_to_no": int((was["pred"] == "no").sum()),
                    "n_flip_to_other_tumor": int(((was["pred"] != "no") & (was["pred"] != was["pred_orig"])).sum()),
                    "concentration": concentration_reading(ci["mean_loss_true"], index, uniform_share),
                }
            )
        else:
            block["n_flip_to_tumor"] = int((was["pred"] != "no").sum())
        out[population] = {**block, **ci}
    return out


def _bars(ax, names: list[str], series: list[tuple], ylabel: str, title: str) -> None:
    """Grouped bars with 95% interval whiskers; ``series`` = [(label, colour, hatch, [ci records])]."""
    x = np.arange(len(names))
    width = 0.8 / len(series)
    for i, (label, colour, hatch, recs) in enumerate(series):
        point = np.array([r["point"] for r in recs])
        err = np.clip([[r["point"] - r["lo"] for r in recs], [r["hi"] - r["point"] for r in recs]], 0, None)
        pos = x + (i - (len(series) - 1) / 2) * width
        ax.bar(
            pos,
            point,
            width * 0.92,
            yerr=err,
            capsize=3,
            color=colour,
            hatch=hatch,
            edgecolor="white",
            label=label,
            error_kw={"elinewidth": 1, "ecolor": "#222222"},
        )
        for xi, v, hi, lo in zip(pos, point, err[1], err[0]):
            up = v >= 0
            ax.annotate(
                f"{v:+.2f}" if ylabel.startswith("mean") else f"{v:.2f}",
                (xi, v + hi if up else v - lo),
                textcoords="offset points",
                xytext=(0, 3 if up else -3),
                ha="center",
                va="bottom" if up else "top",
                fontsize=7,
                color="#222222",
            )
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.set_xticks(x, names)
    ax.set_xlabel("transform of the input image")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.margins(y=0.14)
    ax.legend(fontsize=8, frameon=False)


def make_figure(m: dict, path: Path) -> None:
    """Probability changes (left) and flip rates (right) for tumor (top) and no-tumor (bottom) images, from the JSON metrics."""
    names = list(m["transforms"])
    t = [m["transforms"][n]["tumor"] for n in names]
    h = [m["transforms"][n]["no_tumor"] for n in names]
    orange, blue, green, purple = "#E69F00", "#0072B2", "#009E73", "#CC79A7"
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), gridspec_kw={"width_ratios": [1.5, 1]})
    _bars(
        axes[0, 0],
        names,
        [
            ("no tumor", orange, "", [r["mean_dp_no"] for r in t]),
            ("true class", blue, "//", [r["mean_dp_true"] for r in t]),
            ("other two tumor classes (sum)", green, "..", [r["mean_dp_other_tumor"] for r in t]),
        ],
        "mean change in calibrated probability",
        f"Tumor images (n = {t[0]['n']}): where the probability goes",
    )
    _bars(
        axes[0, 1],
        names,
        [
            ("to no tumor", orange, "", [r["flip_to_no"] for r in t]),
            ("to another tumor type", green, "..", [r["flip_to_other_tumor"] for r in t]),
        ],
        "share of images (0 to 1)",
        f"Tumor images: decisions that flip (A15, of {t[0]['n_flip_denominator']})",
    )
    _bars(
        axes[1, 0],
        names,
        [("no tumor", orange, "", [r["mean_dp_no"] for r in h])],
        "mean change in calibrated probability",
        f"No-tumor images (n = {h[0]['n']})",
    )
    _bars(
        axes[1, 1],
        names,
        [("to a tumor class", purple, "xx", [r["flip_to_tumor"] for r in h])],
        "share of images (0 to 1)",
        f"No-tumor images: decisions that flip (A15, of {h[0]['n_flip_denominator']})",
    )
    fig.suptitle(
        f"Orientation counterfactual, {m['model_run_id']}, fold-0 val, inference only, A19  "
        "(bars: mean; whiskers: 95% cluster bootstrap; hflip = control seen in training)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(cfg: dict) -> dict:
    """Identity check, all transforms, intervals; writes the per-image table and returns the metrics block."""
    rc, boot = cfg["rotation_cf"], cfg["bootstrap"]
    clf = model_io.load_classifier(cfg["model_run"])
    if int(clf.cfg["fold"]) != int(cfg["fold"]):
        raise RuntimeError("config fold differs from the model's validation fold")
    expected_sha = model_io.evaluated_checkpoint_sha(clf.run_id)
    if clf.checkpoint_sha256 != expected_sha:
        raise RuntimeError("best.pt differs from the checkpoint the P3 validation evaluation recorded: stop and ask")
    rows = model_io.val_rows(int(cfg["fold"]))
    images = model_io.val_image_paths(rows, clf.cfg)
    order, cluster = clf.order, boot["cluster_col"]
    with model_io.val_only_guard(images):
        saved = pd.read_parquet(model_io.PREDICTIONS / f"{clf.run_id}_val.parquet")
        saved_a15 = pd.read_parquet(model_io.PREDICTIONS / f"{clf.run_id}_val_a15.parquet")
        base = model_io.val_dataset(rows, clf)
        base_logits, names = model_io.infer(clf, base)
        identity = model_io.identity_check(
            names,
            base_logits,
            saved,
            saved_a15,
            clf.temperature,
            clf.threshold,
            order,
            float(cfg["identity_tolerance"]),
        )
        base_probs = model_io.calibrated(base_logits, clf)
        base_pred = model_io.decide(base_probs, clf)

        fp32_logits, fp32_names = model_io.infer(clf, base, fp32=True)
        assert fp32_names == names, "order changed"
        fp32_probs = model_io.calibrated(fp32_logits, clf)
        identity["fp32_without_autocast"] = {
            "max_abs_dp": float(np.abs(fp32_probs - base_probs).max()),
            "n_decisions_differ": int((model_io.decide(fp32_probs, clf) != base_pred).sum()),
        }

        info = saved.set_index("image_id").loc[names, ["true_label", "plane", cluster]].reset_index()
        info = info.rename(columns={"true_label": "class_code"})
        n = {"tumor": int((info["class_code"] != "no").sum()), "no_tumor": int((info["class_code"] == "no").sum())}
        if n != rc["expected_n"]:
            raise RuntimeError(f"population counts {n}, expected {rc['expected_n']}: stop and ask")

        tables, results, check = [], {}, {}
        for name in rc["transforms"]:
            logits, got = model_io.infer(clf, TransformedDataset(base, TRANSFORMS[name]))
            assert got == names, "order changed"
            probs = model_io.calibrated(logits, clf)
            if name == "identity":
                check = {"max_abs_dp_vs_baseline": float(np.abs(probs - base_probs).max())}
                if check["max_abs_dp_vs_baseline"] > float(cfg["identity_tolerance"]):
                    raise RuntimeError(f"identity transform changes the output: {check}")
            table = per_image_table(info, order, name, probs, model_io.decide(probs, clf), base_probs, base_pred)
            tables.append(table)
            results[name] = summarize(
                table, cluster, int(boot["n_resamples"]), int(boot["seed"]), float(rc["uniform_share"])
            )
            print(name, "done", flush=True)

    out_path = model_io.PREDICTIONS / PARQUET_NAME.format(run_id=rc["run_id"])
    pd.concat(tables, ignore_index=True).to_parquet(out_path, index=False)
    return {
        "model_run_id": clf.run_id,
        "checkpoint_sha256": clf.checkpoint_sha256,
        "fold": int(cfg["fold"]),
        "inference_only": True,
        "decision": "D-015 amendment A19 item 4",
        "temperature": clf.temperature,
        "threshold": clf.threshold,
        "n": n,
        "val_only_assert": "passed (guarded reads: fold-0 val images and val predictions only)",
        "identity_check": identity,
        "identity_transform_check": check,
        "bootstrap": {
            "n_resamples": int(boot["n_resamples"]),
            "seed": int(boot["seed"]),
            "cluster_col": cluster,
            "level": 0.95,
        },
        "definitions": {
            "delta": "calibrated probability on the transformed image minus on the original, mean over images",
            "mean_dp_other_tumor": "the two tumor classes other than the true one, summed (tumor images)",
            "flip_to_no": "share of images called tumor (A15) on the original that are called no tumor after the transform",
            "flip_to_other_tumor": "same denominator; called tumor after the transform but a different type than on the original",
            "flip_to_tumor": "share of images called no tumor (A15) on the original that are called tumor after the transform",
            "concentration_index": "mean dP(no tumor) / mean(-dP(true class)), tumor images",
            "reading_rule": f"concentrated if the index CI lower bound > {rc['uniform_share']:.4f}; undefined if the CI of "
            "mean(-dP(true class)) includes 0 or lies below it",
        },
        "transforms": results,
        "per_image": str(out_path.relative_to(repo_path("."))),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/xai.yaml")
    cfg = load_config(repo_path(ap.parse_args(argv).config))
    metrics = run(cfg)
    out = METRICS / "p5_rotation_counterfactual_val.json"
    figure = FIGURES / "p5_rotation_counterfactual_val.png"
    write_metrics_json(
        out,
        run_id=cfg["rotation_cf"]["run_id"],
        phase=5,
        task="XAI",
        cfg=cfg,
        metrics=metrics,
        artifacts=[str(out.relative_to(repo_path("."))), metrics["per_image"], str(figure.relative_to(repo_path(".")))],
        split="dev fold-0 validation",
    )
    make_figure(json_safe(metrics), figure)
    print("identity:", metrics["identity_check"])
    for name, r in metrics["transforms"].items():
        t, h = r["tumor"], r["no_tumor"]
        idx = t["concentration"]["index"]
        print(
            f"{name:9s} tumor dP(no) {t['mean_dp_no']['point']:+.4f} dP(true) {t['mean_dp_true']['point']:+.4f} "
            f"flip->no {t['flip_to_no']['point']:.4f} flip->type {t['flip_to_other_tumor']['point']:.4f} "
            f"index {'-' if idx is None else format(idx['point'], '.3f')} [{t['concentration']['reading']}] | "
            f"no-tumor dP(no) {h['mean_dp_no']['point']:+.4f} flip->tumor {h['flip_to_tumor']['point']:.4f}"
        )
    print("->", out)


if __name__ == "__main__":
    main()
