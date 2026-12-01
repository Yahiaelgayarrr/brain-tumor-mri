"""Apply the selection rules to finished fold-0 runs and write the P3 comparison JSONs and the imbalance figure.

``python -m btmri.eval.comparison_report backbone --runs <B0 run> <R50 run>``
``python -m btmri.eval.comparison_report imbalance --runs <none run> <class_weighted_ce run> <weighted_sampler run>``

Nothing is fitted or re-scored: metrics are copied from each run's ``<run_id>_val.json`` (fold-0 val only); parameters, epochs and
VRAM from the training JSON; per-epoch times and sample counts from the history. Independent checks (scikit-learn macro-F1 from the
prediction parquet, git cleanliness, finite history, config differences) are stored with the numbers and fail the script if broken.
"""

from __future__ import annotations

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from btmri.eval.selection import STRATEGIES, TIE_MARGIN, choose_backbone, choose_imbalance  # noqa: E402
from btmri.utils.config import load_run_config  # noqa: E402
from btmri.utils.metrics_io import json_safe, write_metrics_json  # noqa: E402
from btmri.utils.paths import METRICS, MODELS, REPORTS  # noqa: E402

BACKBONE_REP_ID, IMBALANCE_REP_ID = "P3-REP-002", "P3-REP-003"
FIGURE = REPORTS / "figures" / "p3_imbalance_before_after.png"
CLASS_NAMES = {"gl": "glioma (gl)", "me": "meningioma (me)", "pi": "pituitary (pi)", "no": "no tumor (no)"}
COLORS = ("#0072B2", "#E69F00", "#009E73")  # Okabe-Ito, fixed order


def _read(name: str) -> dict:
    return json.loads((METRICS / name).read_text())


def run_summary(run_id: str) -> dict:
    """Everything the comparisons report about one run, plus its checks."""
    fit, ev, hist = (
        _read(f"{run_id}.json"),
        _read(f"{run_id}_val.json"),
        _read(f"{run_id}_history.json")["metrics"]["history"],
    )
    m, e = fit["metrics"], ev["metrics"]
    res, order = e["rules"]["argmax"]["overall"], e["class_order"]
    panel = res["panel"]
    pred = pd.read_parquet(REPORTS / "predictions" / f"{run_id}_val.parquet")
    recomputed = float(f1_score(pred["true_label"], pred["pred_argmax"], labels=order, average="macro"))
    seconds = [h["seconds"] for h in hist]
    seen = {c: [h["samples_seen_per_class"][c] for h in hist] for c in order}
    checks = {
        "parquet_rows": int(len(pred)),
        "macro_f1_recomputed_abs_diff": abs(recomputed - panel["macro_f1"]),
        "fit_val_vs_eval_val_macro_f1_abs_diff": abs(m["val"]["macro_f1"] - panel["macro_f1"]),
        "history_finite": all(math.isfinite(v) for h in hist for v in h.values() if isinstance(v, float)),
        "git_dirty": [fit["git_dirty"], ev["git_dirty"]],
        "git_hash": [fit["git_hash"], ev["git_hash"]],
        "reproduces_saved_val": e.get("reproduces_saved_val"),
        "recipe_out_of_range": m["recipe_out_of_range"],
        "red_flag_val_accuracy_ge_99": bool(panel["accuracy"] >= 0.99),
    }
    if any(checks["git_dirty"]) or not checks["history_finite"] or checks["macro_f1_recomputed_abs_diff"] > 1e-9:
        raise ValueError(f"{run_id} failed a check: {checks}")
    return {
        "run_id": run_id,
        "model": fit["config"]["model"]["name"],
        "imbalance": m["imbalance"]["strategy"],
        "val_json": f"reports/metrics/{run_id}_val.json",
        "train_json": f"reports/metrics/{run_id}.json",
        "n_val": res["n"],
        "n_clusters": res["n_clusters"],
        "class_order": order,
        "macro_f1": panel["macro_f1"],
        "macro_f1_ci95": res["ci95"]["macro_f1"],
        "balanced_accuracy": panel["balanced_accuracy"],
        "balanced_accuracy_ci95": res["ci95"]["balanced_accuracy"],
        "accuracy": panel["accuracy"],
        "recall_per_class": {c: panel["per_class"][c]["recall"] for c in order},
        "tumor_sensitivity": panel["binary_tumor"]["sensitivity"],
        "tumor_sensitivity_ci95": res["ci95"]["tumor_sensitivity"],
        "tumor_specificity": panel["binary_tumor"]["specificity"],
        "tumor_specificity_ci95": res["ci95"]["tumor_specificity"],
        "ece": e["ece"]["uncalibrated"],
        "parameters": m["model"]["parameters"]["total"],
        "seconds_per_epoch_mean": float(np.mean(seconds)),
        "seconds_per_epoch_median": float(np.median(seconds)),
        "peak_vram_gb": m["peak_vram_gb"],
        "best_epoch": m["best_epoch"],
        "early_stop_epoch": m["early_stop_epoch"],
        "epochs_run": m["epochs_run"],
        "train_eval_no_aug_macro_f1": m["train_eval_no_augmentation"]["macro_f1"],
        "train_minus_val_macro_f1": m["train_minus_val_macro_f1"],
        "train_class_counts": m["train_class_counts"],
        "class_weights_from_training_rows": m["class_weights_from_training_rows"],
        "class_weights_applied_to_loss": m["imbalance"]["class_weights_applied_to_loss"],
        "sampler_draw_weight_per_class": m.get("sampler_draw_weight_per_class"),
        "samples_seen_per_class": {
            c: {"mean": float(np.mean(v)), "min": int(min(v)), "max": int(max(v))} for c, v in seen.items()
        },
        "checks": checks,
    }


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out.update(_flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {prefix + k: v})
    return out


def config_diff(run_a: str, run_b: str) -> dict:
    """Keys whose values differ between the two saved run configs."""
    a, b = (_flat(yaml.safe_load((MODELS / r / "config.yaml").read_text())) for r in (run_a, run_b))
    return {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def _only_differ_in(run_a: str, run_b: str, key: str) -> dict:
    diff = config_diff(run_a, run_b)
    if set(diff) != {key, "run_id"}:
        raise ValueError(f"{run_a} and {run_b} must differ only in {key} (and run_id): {diff}")
    return diff


def comparison_config(inputs: dict) -> dict:
    """``config`` of a report JSON: what the report was computed from, not a training recipe.

    ``seed`` is the bootstrap seed of the copied CIs; ``paths.manifest_csv`` is needed for ``data_manifest_hash``.
    """
    base = load_run_config("configs/cls_base.yaml")
    return {"seed": base["seed"], "paths": {"manifest_csv": base["paths"]["manifest_csv"]}, **inputs}


def drop_keys(obj, keys: tuple[str, ...]):
    """Copy of a JSON-like object without any dict entry named in ``keys``."""
    if isinstance(obj, dict):
        return {k: drop_keys(v, keys) for k, v in obj.items() if k not in keys}
    return [drop_keys(v, keys) for v in obj] if isinstance(obj, list) else obj


def _write(
    name: str, rep_id: str, metrics: dict, artifacts: list[str], inputs: dict, added_keys: tuple[str, ...] = ()
) -> None:
    """Write one report JSON. If it already exists, its ``metrics`` must come out identical (regeneration never moves a number).

    ``added_keys``: new descriptive fields that may be absent from the older file; everything else must still be identical.
    """
    cfg = comparison_config(inputs)
    path = METRICS / name
    if path.exists():
        old, new = json.loads(path.read_text())["metrics"], json.loads(json.dumps(json_safe(metrics)))
        if drop_keys(old, added_keys) != drop_keys(new, added_keys):
            raise AssertionError(f"{name}: regenerated metrics differ from the existing file; nothing written")
        print(f"{name}: regenerated metrics identical to the existing file")
    write_metrics_json(
        METRICS / name,
        run_id=rep_id,
        phase=3,
        task="REP",
        cfg=cfg,
        metrics=metrics,
        artifacts=[f"reports/metrics/{name}", *artifacts],
        split="dev fold 0 validation",
    )


def backbone(runs: list[str]) -> dict:
    b0, r50 = (run_summary(r) for r in runs)
    if (b0["model"], r50["model"]) != ("efficientnet_b0", "resnet50"):
        raise ValueError("pass the efficientnet_b0 run first, then the resnet50 run")
    if {b0["imbalance"], r50["imbalance"]} != {"none"}:
        raise ValueError("the backbone comparison is run without imbalance handling")
    diff = _only_differ_in(runs[0], runs[1], "model.name")
    sel = choose_backbone(
        *({"name": s["model"], "macro_f1": s["macro_f1"], "parameters": s["parameters"]} for s in (b0, r50))
    )
    winner = b0 if sel["winner"] == b0["model"] else r50
    out = {
        "fold": 0,
        "decision_rule": "argmax",
        "runs": {s["model"]: s for s in (b0, r50)},
        "config_diff": diff,
        **sel,
        "winner_run_id": winner["run_id"],
    }
    _write(
        "p3_backbone_comparison.json",
        BACKBONE_REP_ID,
        out,
        [b0["val_json"], r50["val_json"]],
        {
            "comparison": "backbone",
            "run_ids": runs,
            "rule": sel["rule"],
            "tie_margin": TIE_MARGIN,
            "decision_rule": "argmax",
            "fold": 0,
        },
    )
    return out


def figure(per: dict[str, dict]) -> None:
    """Images seen per epoch per class (none, weighted sampler) and the weighted-loss effective weight."""
    none, cw, ws = (per[s] for s in STRATEGIES)
    order = none["class_order"]
    eff = [cw["train_class_counts"][c] * cw["class_weights_from_training_rows"][c] for c in order]
    series = [
        ("none: images seen", [none["samples_seen_per_class"][c] for c in order]),
        ("weighted sampler: images seen", [ws["samples_seen_per_class"][c] for c in order]),
        ("class-weighted CE: effective weight = count × class weight", [{"mean": v, "min": v, "max": v} for v in eff]),
    ]
    x, width = np.arange(len(order)), 0.27
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for i, (label, vals) in enumerate(series):
        mean = np.array([v["mean"] for v in vals])
        err = np.array([mean - [v["min"] for v in vals], [v["max"] for v in vals] - mean])
        pos = x + (i - 1) * width
        ax.bar(
            pos,
            mean,
            width,
            color=COLORS[i],
            label=label,
            edgecolor="white",
            linewidth=1.5,
            yerr=err if i < 2 else None,
            capsize=4,
            error_kw={"ecolor": "#222222", "elinewidth": 1.2},
        )
        for p, v, top in zip(pos, mean, [v["max"] for v in vals]):
            ax.text(p, top + 8, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color="#222222")
    ax.set_xticks(x, [CLASS_NAMES[c] for c in order])
    ax.set_xlabel("class")
    ax.set_ylabel("images per epoch (for CE: loss-weighted image count)")
    ax.set_title("Class imbalance handling, fold-0 training set: before and after")
    ax.set_ylim(0, max(max(v["max"] for v in vals) for _, vals in series) * 1.3)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
    ax.grid(axis="y", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=160)
    plt.close(fig)


def imbalance(runs: list[str]) -> dict:
    per = {s["imbalance"]: s for s in (run_summary(r) for r in runs)}
    if tuple(s["imbalance"] for s in per.values()) != STRATEGIES:
        raise ValueError(f"pass the runs in the order {STRATEGIES}")
    winner = _read("p3_backbone_comparison.json")["metrics"]
    if {s["model"] for s in per.values()} != {winner["winner"]} or per["none"]["run_id"] != winner["winner_run_id"]:
        raise ValueError("all three runs must use the winning backbone and 'none' must be the reused backbone run")
    diffs = {s: _only_differ_in(per["none"]["run_id"], per[s]["run_id"], "train.imbalance") for s in STRATEGIES[1:]}
    sel = choose_imbalance(
        {s: {"macro_f1": v["macro_f1"], "tumor_sensitivity": v["tumor_sensitivity"]} for s, v in per.items()}
    )
    for s, v in per.items():
        v["applied_weights"] = {
            "loss_class_weights": v["class_weights_from_training_rows"] if v["class_weights_applied_to_loss"] else None,
            "sampler_draw_weight_per_class": v["sampler_draw_weight_per_class"],
        }
        v["effective_weight_count_x_class_weight"] = (
            {c: v["train_class_counts"][c] * v["class_weights_from_training_rows"][c] for c in v["class_order"]}
            if v["class_weights_applied_to_loss"]
            else None
        )
    ws = per["weighted_sampler"]["samples_seen_per_class"]
    share = sum(v["mean"] for v in ws.values()) / len(ws)
    out = {
        "fold": 0,
        "decision_rule": "argmax",
        "backbone": winner["winner"],
        "strategies": per,
        "config_diffs": diffs,
        "sampler_max_rel_dev_from_balanced": max(abs(v["mean"] - share) / share for v in ws.values()),
        **sel,
        "final_recipe_fold0_run_id": per[sel["choice"]]["run_id"],
    }
    figure(per)
    _write(
        "p3_imbalance_comparison.json",
        IMBALANCE_REP_ID,
        out,
        [v["val_json"] for v in per.values()] + ["reports/figures/p3_imbalance_before_after.png"],
        {
            "comparison": "imbalance",
            "run_ids": runs,
            "backbone": winner["winner"],
            "rule": sel["rule"],
            "tie_margin": TIE_MARGIN,
            "decision_rule": "argmax",
            "fold": 0,
        },
    )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("backbone", "imbalance"))
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args(argv)
    out = backbone(a.runs) if a.stage == "backbone" else imbalance(a.runs)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
