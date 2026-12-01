"""P3.5 temperature scaling and tumor-threshold candidates, from fold-0 validation only (D-011, L1).

``python -m btmri.eval.calibration_report --run-id P3-CLS-006``

1. checks that the saved fold-0 val logits are exactly what the checkpoint produces;
2. fits T (the official T = full fold-0 val fit), reports NLL / ECE before and after, plus a cross-fitted ECE;
3. lists the threshold candidates on the T-scaled probabilities and applies the pre-registered status logic.

Writes models/<run>/calibration.json always; models/<run>/threshold.json only when the status is "final". No test set is read.
The Director's correction (A15) is applied afterwards by ``btmri.eval.apply_a15``: run it again after re-running this script.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from btmri.data.datasets import fold_split  # noqa: E402
from btmri.eval import calibration as C  # noqa: E402
from btmri.eval import comparison_report as cr  # noqa: E402
from btmri.eval import runner  # noqa: E402
from btmri.eval.metrics import ece  # noqa: E402
from btmri.eval.predictions import arrays_from_frame  # noqa: E402
from btmri.train.data import task_spec  # noqa: E402
from btmri.train.engine import amp_dtype, predict  # noqa: E402
from btmri.utils.metrics_io import json_safe  # noqa: E402
from btmri.utils.paths import FIGURES, METRICS, MODELS, REPORTS  # noqa: E402
from btmri.utils.seed import set_seed  # noqa: E402

CAL_REP_ID, THR_REP_ID = "P3-REP-009", "P3-REP-010"
TARGET_SENSITIVITY = 0.98
N_VAL_FOLD0 = 784
N_PARTS = 5
REPRODUCTION_TOL = 1e-6
BLUE, ORANGE, GREEN, PINK, INK = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#333333"  # Okabe-Ito


def _style(ax) -> None:
    ax.grid(color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, name: str) -> str:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)
    return f"reports/figures/{name}"


def load_fold0_val(run_id: str) -> tuple[dict, pd.DataFrame]:
    """(run config, saved val predictions), asserted to be exactly the fold-0 validation rows."""
    cfg = yaml.safe_load((MODELS / run_id / "config.yaml").read_text())
    if cfg["fold"] != 0 or cfg["task"] != "tumor4":
        raise ValueError(f"{run_id}: calibration is fitted on the fold-0 tumor classifier only (D-011)")
    df = pd.read_parquet(REPORTS / "predictions" / f"{run_id}_val.parquet")
    val = fold_split(0)[1]
    if (
        len(df) != N_VAL_FOLD0
        or df["image_id"].tolist() != val["basename"].tolist()
        or df["split_group"].tolist() != val["split_group"].tolist()
    ):
        raise ValueError(f"{run_id}: the prediction table is not the {N_VAL_FOLD0} fold-0 validation rows")
    return cfg, df


def check_reproduces_model(run_id: str, cfg: dict, df: pd.DataFrame) -> dict:
    """Forward pass of the saved checkpoint over fold-0 val; its logits must equal the saved ones. Writes nothing."""
    set_seed(int(cfg["seed"]))
    spec = task_spec(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, sha = runner._load_model(MODELS / run_id, cfg, len(spec.order), device)
    ds = runner.make_dataset(fold_split(0)[1], cfg, spec, final=False)
    logits, y, names = predict(model, runner._loader(ds, cfg), device, amp_dtype())
    saved_y, saved_logits, _ = arrays_from_frame(df, list(spec.order))
    diff = float(np.abs(logits - saved_logits).max())
    val_json = json.loads((METRICS / f"{run_id}_val.json").read_text())["metrics"]
    if (
        names != df["image_id"].tolist()
        or (y != saved_y).any()
        or diff > REPRODUCTION_TOL
        or sha != val_json["checkpoint_sha256"]
    ):
        raise ValueError(f"{run_id}: the saved val logits do not reproduce the checkpoint (max diff {diff})")
    return {
        "rows": int(len(names)),
        "max_abs_logit_diff": diff,
        "tolerance": REPRODUCTION_TOL,
        "checkpoint_sha256": sha,
    }


# ------------------------------------------------------------------ calibration
def reliability_figure(panels: list[tuple[str, float, list[dict]]]) -> str:
    """panels: (title, ECE, bins). Top row: accuracy against confidence per bin; bottom row: images per bin."""
    fig, axes = plt.subplots(
        2, len(panels), figsize=(12, 8.2), sharex=True, sharey="row", gridspec_kw={"height_ratios": [2.4, 1]}
    )
    for col, (title, value, bins) in enumerate(panels):
        filled = [b for b in bins if b["n"]]
        top, bottom = axes[0][col], axes[1][col]
        top.plot([0, 1], [0, 1], "--", color=INK, linewidth=1.2, label="perfect calibration (diagonal)")
        top.plot(
            [b["confidence"] for b in filled],
            [b["accuracy"] for b in filled],
            "o-",
            color=BLUE,
            linewidth=2,
            markersize=7,
            label="bin accuracy vs mean confidence",
        )
        top.set_title(f"{title}: ECE = {value:.4f}")
        top.set_ylim(-0.03, 1.05)
        top.legend(loc="lower right", frameon=False, fontsize=9)
        _style(top)
        width = bins[0]["hi"] - bins[0]["lo"]
        bars = bottom.bar(
            [(b["lo"] + b["hi"]) / 2 for b in bins], [b["n"] for b in bins], width=width * 0.9, color=ORANGE
        )
        bottom.bar_label(bars, labels=[str(b["n"]) if b["n"] else "" for b in bins], fontsize=8, color=INK)
        bottom.set_xlabel("confidence = highest class probability (0–1)")
        _style(bottom)
    axes[0][0].set_ylabel("accuracy in the bin (share, 0–1)")
    axes[1][0].set_ylabel("images in the bin (count)")
    axes[1][0].set_ylim(0, max(b["n"] for _, _, bins in panels for b in bins) * 1.18)
    axes[0][0].set_xlim(0.2, 1.01)
    fig.suptitle(f"Reliability on fold-0 validation (n = {sum(b['n'] for b in panels[0][2])}), 15 equal-width bins")
    fig.tight_layout()
    return _save(fig, "p3_reliability.png")


def calibrate(
    run_id: str, df: pd.DataFrame, order: list[str], reproduction: dict
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit T, write calibration.json, p3_calibration.json and the figure. Returns (T, T-scaled probabilities, labels)."""
    y, logits, _ = arrays_from_frame(df, order)
    logits = logits.astype(float)
    t = C.fit_temperature(logits, y)
    before, after = C.apply_temperature(logits), C.apply_temperature(logits, t)
    if (before.argmax(1) != after.argmax(1)).any() or (after.argmax(1) != logits.argmax(1)).any():
        raise AssertionError("temperature scaling changed an argmax prediction")
    ece_before, bins_before = ece(before, y)
    ece_after, bins_after = ece(after, y)
    groups = df["split_group"].to_numpy()
    held, parts = C.cross_fit_temperature(logits, y, groups, N_PARTS)
    for p in parts:
        if set(groups[p["fit_idx"]]) & set(groups[p["held_idx"]]):
            raise AssertionError("cross-fitting: a split group is on both sides")
    ece_cross, bins_cross = ece(held, y)
    fig = reliability_figure(
        [("Before (T = 1)", ece_before, bins_before), (f"After (T = {t:.3f})", ece_after, bins_after)]
    )
    cal_file = MODELS / run_id / C.CALIBRATION_FILE
    cal_file.write_text(json.dumps({"temperature": t}) + "\n")
    out = {
        "model_run_id": run_id,
        "fold": 0,
        "split": "val",
        "n": int(len(y)),
        "n_split_groups": int(len(set(groups))),
        "temperature": t,
        "fitted_on": "all fold-0 validation rows, minimising the negative log-likelihood",
        "nll_before": C.nll(logits, y, 1.0),
        "nll_after": C.nll(logits, y, t),
        "ece_n_bins": len(bins_before),
        "ece_before": ece_before,
        "ece_after": ece_after,
        "ece_after_note": "measured on the rows T was fitted on; see ece_cross_fitted",
        "bins_before": bins_before,
        "bins_after": bins_after,
        "ece_cross_fitted": ece_cross,
        "bins_cross_fitted": bins_cross,
        "cross_fit": {
            "method": f"GroupKFold({N_PARTS}) over split_group; T fitted on 4 parts, ECE on the pooled held-out parts",
            "parts": [
                {
                    "part": p["part"],
                    "temperature": p["temperature"],
                    "n_fit": int(len(p["fit_idx"])),
                    "n_held_out": int(len(p["held_idx"])),
                    "shared_split_groups": 0,
                }
                for p in parts
            ],
        },
        "argmax_unchanged": True,
        "reproduces_checkpoint": reproduction,
        "calibration_file": f"models/{run_id}/{C.CALIBRATION_FILE}",
    }
    cr._write(
        "p3_calibration.json",
        CAL_REP_ID,
        out,
        [f"reports/predictions/{run_id}_val.parquet", fig],
        {"report": "calibration", "run_id_model": run_id, "fold": 0, "n_bins": len(bins_before), "n_parts": N_PARTS},
    )
    return t, after, y


# ------------------------------------------------------------------ threshold
def threshold_figure(res: dict) -> str:
    sweep, cands = res["sweep"], res["candidates"]
    t = [s["t"] for s in sweep]
    argmax = cands["argmax"]
    marks = (("t_rule", "t_rule", GREEN, "D"), ("t_keep", "t_keep", PINK, "s"), ("t_0.5", "t = 0.5", INK, "o"))
    low = min(min(cands[k]["sensitivity"], cands[k]["specificity"]) for k in cands)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    for ax, ylim, title in (
        (axes[0], (-0.02, 1.03), "full range"),
        (axes[1], (max(0.0, low - 0.02), 1.004), "zoom on the operating region"),
    ):
        ax.step(
            t, [s["sensitivity"] for s in sweep], where="pre", color=BLUE, linewidth=2, label="tumor sensitivity at t"
        )
        ax.step(t, [s["specificity"] for s in sweep], where="pre", color=ORANGE, linewidth=2, label="specificity at t")
        ax.axhline(
            argmax["sensitivity"],
            color=BLUE,
            linestyle=":",
            linewidth=1.4,
            label=f"argmax sensitivity {argmax['sensitivity']:.4f}",
        )
        ax.axhline(
            argmax["specificity"],
            color=ORANGE,
            linestyle=":",
            linewidth=1.4,
            label=f"argmax specificity {argmax['specificity']:.4f}",
        )
        for key, name, color, marker in marks:
            c = cands[key]
            ax.axvline(c["threshold"], color=color, linestyle="--", linewidth=1.1)
            ax.plot(
                [c["threshold"]] * 2,
                [c["sensitivity"], c["specificity"]],
                marker,
                color=color,
                markersize=8,
                linestyle="none",
                label=f"{name} = {c['threshold']:.4f} (sens {c['sensitivity']:.4f}, spec {c['specificity']:.4f})",
            )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(*ylim)
        ax.set_xlabel("threshold t on calibrated P(tumor) (probability)")
        ax.set_title(title)
        _style(ax)
    axes[0].set_ylabel("sensitivity / specificity (share, 0–1)")
    fig.suptitle(
        f"Tumor threshold candidates, fold-0 validation ({res['n_tumor']} tumor, {res['n_no_tumor']} no-tumor images)"
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.15, 1, 0.95))
    return _save(fig, "p3_threshold_curve.png")


def amended_record(res: dict) -> dict | None:
    """p3_threshold.json after A15 is not rewritten: only checked, number by number, against what is recomputed now."""
    path = METRICS / "p3_threshold.json"
    old = json.loads(path.read_text())["metrics"] if path.exists() else {}
    if "director_decision" not in old:
        return None
    new = json.loads(json.dumps(json_safe(res)))
    different = [k for k in new if k != "status" and old[k] != new[k]] + (
        [] if old["pre_registered_status"] == new["status"] else ["status"]
    )
    if different:
        raise AssertionError(f"p3_threshold.json: recomputed {different} differ from the amended file; nothing written")
    print("p3_threshold.json: amended by A15; the recomputed candidates are identical, file kept")
    return old


def choose(run_id: str, probs: np.ndarray, y: np.ndarray, order: list[str], temperature: float) -> dict:
    """Candidates, status, p3_threshold.json, the figure and (only if final) models/<run>/threshold.json."""
    res = C.threshold_candidates(probs, y, order, TARGET_SENSITIVITY)
    th_file = MODELS / run_id / C.THRESHOLD_FILE
    if res["status"] == C.STATUS_FINAL:
        th_file.write_text(
            json.dumps(
                {
                    "threshold": res["candidates"]["t_rule"]["threshold"],
                    "temperature": temperature,
                    "target": TARGET_SENSITIVITY,
                }
            )
            + "\n"
        )
    elif th_file.exists() and not json.loads(th_file.read_text()).get("rule", "").startswith("A15"):
        raise RuntimeError(f"{th_file} exists but the status is {res['status']}; it must not be there")
    fig = threshold_figure(res)
    amended = amended_record(res)
    if amended is not None:
        return amended
    out = {
        "model_run_id": run_id,
        "fold": 0,
        "split": "val",
        "temperature": temperature,
        **res,
        "threshold_file": f"models/{run_id}/{C.THRESHOLD_FILE}" if th_file.exists() else None,
    }
    cr._write(
        "p3_threshold.json",
        THR_REP_ID,
        out,
        [f"reports/predictions/{run_id}_val.parquet", fig],
        {
            "report": "threshold",
            "run_id_model": run_id,
            "fold": 0,
            "target_sensitivity": TARGET_SENSITIVITY,
            "min_specificity": C.MIN_SPECIFICITY,
        },
    )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    run_id = ap.parse_args(argv).run_id
    cfg, df = load_fold0_val(run_id)
    order = list(task_spec(cfg).order)
    reproduction = check_reproduces_model(run_id, cfg, df)
    print("reproduces checkpoint:", reproduction)
    t, probs, y = calibrate(run_id, df, order, reproduction)
    cal = json.loads((METRICS / "p3_calibration.json").read_text())["metrics"]
    print(
        f"T = {t:.6f}; NLL {cal['nll_before']:.4f} -> {cal['nll_after']:.4f}; ECE {cal['ece_before']:.4f} -> {cal['ece_after']:.4f} "
        f"(cross-fitted {cal['ece_cross_fitted']:.4f})"
    )
    res = choose(run_id, probs, y, order, t)
    for name, c in res["candidates"].items():
        print(
            f"{name:7s} t={c['threshold']} sens {c['sensitivity']:.4f} spec {c['specificity']:.4f} FN {c['fn']} FP {c['fp']} "
            f"PPV {c['ppv']:.4f} NPV {c['npv']:.4f} macro-F1 {c['macro_f1']:.4f} bal-acc {c['balanced_accuracy']:.4f}"
        )
    print("STATUS:", res["status"], res["status_reasons"])


if __name__ == "__main__":
    main()
