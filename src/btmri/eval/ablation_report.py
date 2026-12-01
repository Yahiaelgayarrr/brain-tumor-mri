"""P3.4 reports: Downscale rule (A12), regularization ablation, learning curves, train-val gap (fold 0 only).

``python -m btmri.eval.ablation_report downscale --recipe <run> --nods <run> --noaug <run>``
``python -m btmri.eval.ablation_report regularization --final <run> --noaug <run>``
``python -m btmri.eval.ablation_report curve --final <run> --size <10% run> <25% run> <50% run>``
``python -m btmri.eval.ablation_report gap --runs <every fold-0 run, any order>``
``python -m btmri.eval.ablation_report tables``

Nothing is fitted or re-scored: numbers are copied from the run JSONs, checks are recomputed independently and fail the script.
Exit code 3 = a pre-registered escalation condition is met (the JSON and figure are still written, so the evidence can be shown).
"""

from __future__ import annotations

import argparse
import json
import math

import albumentations as A
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

from btmri.data.datasets import fold_split  # noqa: E402
from btmri.eval import comparison_report as cr  # noqa: E402
from btmri.eval.selection import FLIP_RATE_ESCALATION, NOAUG_MARGIN, choose_downscale  # noqa: E402
from btmri.train.data import subsample_groups, train_transform  # noqa: E402
from btmri.utils.paths import FIGURES, METRICS, MODELS, PHASE_DOCS  # noqa: E402

REP_IDS = {"downscale": "P3-REP-004", "regularization": "P3-REP-005", "curve": "P3-REP-006", "gap": "P3-REP-007"}
COLORS = ("#0072B2", "#E69F00", "#009E73")  # Okabe-Ito, fixed order
CLASS_NAMES = {"all": "all tumor", "gl": "glioma", "me": "meningioma", "pi": "pituitary"}
BEGIN, END = "<!-- p3-4:begin -->", "<!-- p3-4:end -->"
EXIT_ESCALATE = 3


def _read(name: str) -> dict:
    return json.loads((METRICS / name).read_text())


def _write(name: str, stage: str, metrics: dict, artifacts: list[str], inputs: dict) -> None:
    cr._write(name, REP_IDS[stage], metrics, artifacts, inputs)


def _save(fig, name: str) -> str:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)
    return f"reports/figures/{name}"


def _style(ax) -> None:
    ax.grid(color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _fit(run_id: str) -> dict:
    return _read(f"{run_id}.json")


def _switch_diff(base: str, other: str, expected: set[str]) -> dict:
    """The two saved configs must differ in exactly the expected keys (plus run_id)."""
    diff = cr.config_diff(base, other)
    if set(diff) != expected | {"run_id"}:
        raise ValueError(f"{base} and {other} must differ only in {sorted(expected)}: {diff}")
    return diff


def _switches(run_id: str) -> dict:
    return yaml.safe_load((MODELS / run_id / "config.yaml").read_text())["aug"]


# ------------------------------------------------------------------ Downscale rule + counterfactual
def flip_rates(cf: dict) -> list[tuple[str, float]]:
    """(where, flip rate) for every block of one run's counterfactual that has a defined value."""
    out = []
    for variant, v in cf["variants"].items():
        for subset in ("non_identity", "all"):
            groups = {"overall": v[subset]["overall"]}
            for kind in ("per_class", "per_scale_bin"):
                groups.update({f"{kind}.{k}": b for k, b in v[subset].get(kind, {}).items()})
            for where, block in groups.items():
                point = block.get("flip_rate", {}).get("point")
                if point is not None and not math.isnan(point):
                    out.append((f"{variant}.{subset}.{where}", float(point)))
    return out


def _counterfactual(run_id: str) -> dict:
    cf = _read(f"{run_id}_val.json")["metrics"].get("counterfactual")
    if cf is None or "per_scale_bin" not in cf["variants"]["A1"]["non_identity"]:
        raise ValueError(f"{run_id}: run `btmri.eval --run-id {run_id} --split val --counterfactual` first")
    if cf["rule"] != "argmax":
        raise ValueError(f"{run_id}: the pre-registered counterfactual uses the argmax rule, got {cf['rule']}")
    return cf


def counterfactual_figure(cfs: dict[str, dict]) -> str:
    """cfs: label -> counterfactual block. Rows: flip rate, mean dP(no); columns: A1, A2; non-identity images."""
    cats = list(CLASS_NAMES)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharey="row")
    quantities = (
        ("flip_rate", "flip rate to 'no tumor'\n(share of images first called tumor)"),
        ("delta_p_no", "mean change in P(no tumor)\n(probability, counterfactual − original)"),
    )
    x = np.arange(len(cats))
    for col, variant in enumerate(("A1", "A2")):
        for row, (key, ylabel) in enumerate(quantities):
            ax = axes[row][col]
            for i, (label, cf) in enumerate(cfs.items()):
                sub = cf["variants"][variant]["non_identity"]
                blocks = [sub["overall"]] + [sub["per_class"][c] for c in cats[1:]]
                point = np.array([b[key]["point"] for b in blocks])
                err = np.array([point - [b[key]["lo"] for b in blocks], [b[key]["hi"] for b in blocks] - point])
                ax.errorbar(
                    x + (i - 1) * 0.2,
                    point,
                    yerr=np.clip(err, 0, None),
                    fmt="os^"[i],
                    color=COLORS[i],
                    capsize=4,
                    markersize=7,
                    linestyle="none",
                    label=label,
                )
            n = cfs[next(iter(cfs))]["variants"][variant]["non_identity"]
            counts = [n["overall"]["n"]] + [n["per_class"][c]["n"] for c in cats[1:]]
            ax.set_xticks(x, [f"{CLASS_NAMES[c]}\n(n={k})" for c, k in zip(cats, counts)])
            ax.axhline(0, color="#555555", linewidth=0.8)
            _style(ax)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(
                    f"{variant}: " + ("resolution only (primary)" if variant == "A1" else "resolution + JPEG q90")
                )
            else:
                ax.set_xlabel("true class of the image")
    fig.suptitle("Resolution counterfactual, fold-0 val tumor images (non-identity), 95% cluster-bootstrap CIs")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    return _save(fig, "p3_counterfactual_val.png")


def downscale(recipe: str, nods: str, noaug: str) -> dict:
    """Apply the pre-registered rule; ``recipe`` is the Downscale-on run."""
    diffs = {
        "no_downscale": _switch_diff(recipe, nods, {"aug.downscale"}),
        "no_aug": _switch_diff(recipe, noaug, {"aug.enabled"}),
    }
    if not (
        _switches(recipe) == {"enabled": True, "downscale": True}
        and not _switches(nods)["downscale"]
        and not _switches(noaug)["enabled"]
    ):
        raise ValueError("pass the Downscale-on run, the no-Downscale run and the no-aug run in these roles")
    previous = _read("p3_imbalance_comparison.json")["metrics"]["strategies"]["none"]
    summaries = {
        "downscale_on": cr.run_summary(recipe),
        "no_downscale": cr.run_summary(nods),
        "no_aug": cr.run_summary(noaug),
    }
    if previous["run_id"] != recipe or previous["macro_f1"] != summaries["downscale_on"]["macro_f1"]:
        raise ValueError(f"{recipe}: val numbers differ from the ones the imbalance comparison used")
    cfs = {k: _counterfactual(s["run_id"]) for k, s in summaries.items()}
    sel = choose_downscale(summaries["downscale_on"]["macro_f1"], summaries["no_downscale"]["macro_f1"])
    final = summaries["downscale_on"] if sel["decision"] == "keep" else summaries["no_downscale"]
    worst = {k: max(flip_rates(cf), key=lambda t: t[1]) for k, cf in cfs.items()}
    above = {k: [(w, r) for w, r in flip_rates(cf) if r > FLIP_RATE_ESCALATION] for k, cf in cfs.items()}
    keys = (
        "run_id",
        "val_json",
        "macro_f1",
        "macro_f1_ci95",
        "tumor_sensitivity",
        "tumor_sensitivity_ci95",
        "tumor_specificity",
        "tumor_specificity_ci95",
        "ece",
        "checks",
    )
    out = {
        "fold": 0,
        "decision_rule": "argmax",
        **sel,
        "runs": {k: {**{q: s[q] for q in keys}, "counterfactual": cfs[k]} for k, s in summaries.items()},
        "config_diffs": diffs,
        "final_recipe": {"model": final["model"], "imbalance": final["imbalance"], "aug": _switches(final["run_id"])},
        "final_recipe_fold0_run_id": final["run_id"],
        "flip_rate_escalation": {
            "threshold": FLIP_RATE_ESCALATION,
            "max_per_run": {k: {"where": w, "flip_rate": r} for k, (w, r) in worst.items()},
            "above_threshold": above,
            "escalate": any(above.values()),
        },
    }
    fig = counterfactual_figure(
        {"Downscale on": cfs["downscale_on"], "no Downscale": cfs["no_downscale"], "no augmentation": cfs["no_aug"]}
    )
    _write(
        "p3_downscale_ablation.json",
        "downscale",
        out,
        [*(s["val_json"] for s in summaries.values()), fig],
        {
            "report": "downscale_ablation",
            "run_ids": {k: s["run_id"] for k, s in summaries.items()},
            "rule": sel["rule"],
            "margin": sel["margin"],
            "flip_rate_escalation": FLIP_RATE_ESCALATION,
            "decision_rule": "argmax",
            "fold": 0,
        },
    )
    return out


# ------------------------------------------------------------------ regularization
def effective_downscale(cfg: dict) -> bool:
    """Whether training really applied Downscale: the switch ``aug.downscale`` means nothing when ``aug.enabled`` is false.

    The answer comes from the switches and is asserted against the train transform actually built from the run's config.
    """
    expected = bool(cfg["aug"]["enabled"] and cfg["aug"]["downscale"])
    built = any(isinstance(op, A.Downscale) for op in train_transform(cfg).transforms)
    assert built == expected, f"train transform has Downscale={built}, switches say {expected}: {cfg['aug']}"
    return built


def regularization(final: str, noaug: str) -> dict:
    a, b = cr.run_summary(final), cr.run_summary(noaug)
    expected = {"aug.enabled"} if _switches(final)["downscale"] else {"aug.enabled", "aug.downscale"}
    diff = _switch_diff(final, noaug, expected)

    def row(s: dict) -> dict:
        m = _fit(s["run_id"])["metrics"]
        run_cfg = yaml.safe_load((MODELS / s["run_id"] / "config.yaml").read_text())
        return {
            "run_id": s["run_id"],
            "val_json": s["val_json"],
            "train_json": s["train_json"],
            "aug": _switches(s["run_id"]),
            "effective_downscale": effective_downscale(run_cfg),
            "val_macro_f1": s["macro_f1"],
            "val_macro_f1_ci95": s["macro_f1_ci95"],
            "train_eval_no_aug_macro_f1": s["train_eval_no_aug_macro_f1"],
            "train_minus_val_macro_f1": s["train_minus_val_macro_f1"],
            "best_epoch": s["best_epoch"],
            "early_stop_epoch": s["early_stop_epoch"],
            "epochs_run": s["epochs_run"],
            "val_loss": m["val"]["loss"],
            "train_eval_no_aug_loss": m["train_eval_no_augmentation"]["loss"],
            "checks": s["checks"],
        }

    cfg = _fit(final)["config"]
    delta = b["macro_f1"] - a["macro_f1"]
    out = {
        "fold": 0,
        "decision_rule": "argmax",
        "final_recipe": row(a),
        "no_aug": row(b),
        "no_aug_minus_final_macro_f1": delta,
        "regularization_in_both": {
            "weight_decay_l2": cfg["train"]["weight_decay"],
            "dropout": cfg["model"]["dropout"],
            "label_smoothing": cfg["train"]["label_smoothing"],
            "early_stopping_patience": cfg["train"]["patience"],
        },
        "val_loss_definition": "unweighted cross-entropy with the training label smoothing, at the best epoch",
        "config_diff": diff,
        "selection": "none is made from this ablation",
        "escalation": {
            "condition": "no-aug beats the final recipe by > 0.010 val macro-F1",
            "margin": NOAUG_MARGIN,
            "escalate": bool(delta > NOAUG_MARGIN + 1e-12),
        },
    }
    cr._write(
        "p3_regularization_ablation.json",
        REP_IDS["regularization"],
        out,
        [a["val_json"], b["val_json"]],
        {
            "report": "regularization_ablation",
            "run_ids": {"final_recipe": final, "no_aug": noaug},
            "margin": NOAUG_MARGIN,
            "decision_rule": "argmax",
            "fold": 0,
        },
        added_keys=("effective_downscale",),
    )
    return out


# ------------------------------------------------------------------ learning curves
def _check_subset(run_id: str, full, order: list[str]) -> dict:
    """Rebuild the run's training subset from its saved config: inside fold-0 train, whole groups, same class counts."""
    fit = _fit(run_id)
    cfg, m = fit["config"], fit["metrics"]
    sub = subsample_groups(full, float(cfg["train"]["train_fraction"]), "class_code", int(cfg["seed"]))
    counts = {c: int((sub["class_code"] == c).sum()) for c in order}
    checks = {
        "subset_of_fold0_train": bool(set(sub["basename"]) <= set(full["basename"])),
        "no_group_split": bool(full["split_group"].isin(set(sub["split_group"])).sum() == len(sub)),
        "every_class_present": all(counts.values()),
        "n_matches_run": len(sub) == m["n_train"],
        "class_counts_match_run": counts == m["train_class_counts"],
    }
    if not all(checks.values()):
        raise ValueError(f"{run_id}: subset check failed: {checks}")
    return {**checks, "n_groups": int(sub["split_group"].nunique())}


def size_figure(points: list[dict]) -> str:
    n = [p["n_train"] for p in points]
    val = [p["val_macro_f1"] for p in points]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.fill_between(
        n,
        [p["val_macro_f1_ci95"]["lo"] for p in points],
        [p["val_macro_f1_ci95"]["hi"] for p in points],
        color=COLORS[0],
        alpha=0.18,
        label="validation 95% CI (cluster bootstrap)",
    )
    ax.plot(
        n,
        [p["train_eval_no_aug_macro_f1"] for p in points],
        "s--",
        color=COLORS[1],
        label="train subset (eval mode, no augmentation)",
    )
    ax.plot(n, val, "o-", color=COLORS[0], label="fold-0 validation")
    for p in points:
        ax.annotate(
            f"{p['val_macro_f1']:.3f}",
            (p["n_train"], p["val_macro_f1"]),
            textcoords="offset points",
            xytext=(6, -13),
            fontsize=9,
        )
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{p['n_train']}\n({p['fraction']:.0%})" for p in points])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("training images (count, log scale; share of fold-0 train)")
    ax.set_ylabel("macro-F1 (0–1)")
    ax.set_title("Training-size learning curve, final recipe, fold 0")
    ax.legend(loc="lower right", frameon=False)
    _style(ax)
    fig.tight_layout()
    return _save(fig, "p3_learning_curve_size.png")


def epoch_figure(run_id: str) -> str:
    hist = _read(f"{run_id}_history.json")["metrics"]["history"]
    m = _fit(run_id)["metrics"]
    ep = [h["epoch"] for h in hist]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = (
        (
            "train_loss",
            "val_loss",
            "loss (cross-entropy with label smoothing, nats)",
            "Loss",
            "train (augmented batches)",
        ),
        ("train_macro_f1", "val_macro_f1", "macro-F1 (0–1)", "Macro-F1", "train (measured on augmented batches)"),
    )
    for ax, (tk, vk, ylabel, title, train_label) in zip(axes, panels):
        ax.plot(ep, [h[tk] for h in hist], "s--", color=COLORS[1], markersize=4, label=train_label)
        ax.plot(ep, [h[vk] for h in hist], "o-", color=COLORS[0], markersize=4, label="validation")
        ax.axvline(m["best_epoch"], color=COLORS[2], linewidth=1.6, label=f"best epoch ({m['best_epoch']})")
        if m["early_stop_epoch"] is not None:
            ax.axvline(
                m["early_stop_epoch"],
                color="#555555",
                linewidth=1.4,
                linestyle=":",
                label=f"early stop ({m['early_stop_epoch']})",
            )
        ax.set_xlabel("epoch (count)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=9)
        _style(ax)
    fig.suptitle(f"Epoch learning curves, final recipe ({run_id}, fold 0)")
    fig.tight_layout()
    return _save(fig, "p3_learning_curve_epochs.png")


def curve(final: str, size_runs: list[str]) -> dict:
    full = fold_split(0)[0]
    points, diffs = [], {}
    for run_id in [*size_runs, final]:
        s, m = cr.run_summary(run_id), _fit(run_id)["metrics"]
        if run_id != final:
            diffs[run_id] = _switch_diff(final, run_id, {"train.train_fraction"})
        points.append(
            {
                "fraction": m["train_fraction_requested"],
                "fraction_actual": m["train_fraction_actual"],
                "run_id": run_id,
                "val_json": s["val_json"],
                "n_train": m["n_train"],
                "train_class_counts": m["train_class_counts"],
                "steps_per_epoch": m["steps_per_epoch"],
                "val_macro_f1": s["macro_f1"],
                "val_macro_f1_ci95": s["macro_f1_ci95"],
                "train_eval_no_aug_macro_f1": s["train_eval_no_aug_macro_f1"],
                "train_minus_val_macro_f1": s["train_minus_val_macro_f1"],
                "best_epoch": s["best_epoch"],
                "early_stop_epoch": s["early_stop_epoch"],
                "epochs_run": s["epochs_run"],
                "subset_checks": _check_subset(run_id, full, s["class_order"]),
                "checks": s["checks"],
            }
        )
    if [p["fraction"] for p in points] != [0.10, 0.25, 0.50, 1.0]:
        raise ValueError(
            f"expected the fractions 0.10, 0.25, 0.50 and the final run, got {[p['fraction'] for p in points]}"
        )
    figs = [size_figure(points), epoch_figure(final)]
    out = {
        "fold": 0,
        "decision_rule": "argmax",
        "final_recipe_fold0_run_id": final,
        "points": points,
        "config_diffs": diffs,
        "subset_method": "btmri.train.data.subsample_groups: stratified by class, whole split_groups, nested, seed 42",
        "note": "same epoch limit and patience at every size, so smaller subsets take fewer optimizer steps per epoch",
    }
    _write(
        "p3_learning_curve.json",
        "curve",
        out,
        [*(p["val_json"] for p in points), f"reports/metrics/{final}_history.json", *figs],
        {
            "report": "learning_curve",
            "run_ids": [p["run_id"] for p in points],
            "fractions": [p["fraction"] for p in points],
            "decision_rule": "argmax",
            "fold": 0,
        },
    )
    return out


# ------------------------------------------------------------------ train-val gap
def _group_and_label(run_id: str, ladder: dict[str, dict]) -> tuple[int, str, str]:
    """(sort key, group, label) from the run's own config."""
    fit = _fit(run_id)
    cfg = fit["config"]
    if run_id in ladder:
        rung = ladder[run_id]["rung"]
        label = f"{rung}: {ladder[run_id]['model']}" + ("" if ladder[run_id]["ladder_row"] else " (variant)")
        return list(ladder).index(run_id), "ladder", label
    name, tc, aug = cfg["model"]["name"], cfg["train"], cfg["aug"]
    if float(tc["train_fraction"]) < 1.0:
        return (
            400 + int(100 * float(tc["train_fraction"])),
            "training size",
            f"{name}, {float(tc['train_fraction']):.0%} of train",
        )
    if not aug["enabled"]:
        return 300, "ablation", f"{name}, no augmentation"
    if not aug["downscale"]:
        return 301, "ablation", f"{name}, no Downscale"
    if tc["imbalance"] != "none":
        return 200 + int(tc["imbalance"] == "weighted_sampler"), "imbalance", f"{name}, {tc['imbalance']}"
    return 100 + int(name == "resnet50"), "backbone", f"{name}, base recipe"


def gap_figure(rows: list[dict]) -> str:
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(rows) + 2))
    train, val = [r["train_eval_no_aug_macro_f1"] for r in rows], [r["val_macro_f1"] for r in rows]
    ax.hlines(y, val, train, color="#999999", linewidth=1.6)
    ax.plot(train, y, "s", color=COLORS[1], label="train (eval mode, no augmentation)")
    ax.plot(val, y, "o", color=COLORS[0], label="fold-0 validation")
    for i, r in enumerate(rows):
        ax.text(1.04, i, f"{r['gap']:+.3f}", va="center", fontsize=9)
    ax.text(1.04, -1, "gap", va="center", fontsize=9, fontweight="bold")
    for i in range(1, len(rows)):
        if rows[i]["group"] != rows[i - 1]["group"]:
            ax.axhline(i - 0.5, color="#bbbbbb", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, [f"{r['label']}  [{r['run_id']}]" for r in rows], fontsize=9)
    ax.set_ylim(len(rows) - 0.4, -1.5)
    ax.set_xlim(0, 1.13)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel("macro-F1 (0–1)")
    ax.set_ylabel("model / run (fold 0)")
    ax.set_title("Train–validation gap of every fold-0 run (gap = train − validation)")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    return _save(fig, "p3_train_val_gap.png")


def gap(runs: list[str]) -> dict:
    ladder = {e["run_id"]: e for e in _read("p3_baselines.json")["metrics"]["ladder"]}
    rows = []
    for run_id in runs:
        fit, ev = _fit(run_id), _read(f"{run_id}_val.json")
        m = fit["metrics"]
        train = (m["train"] if "train" in m else m["train_eval_no_augmentation"])["macro_f1"]
        res = ev["metrics"]["rules"]["argmax"]["overall"]
        val = res["panel"]["macro_f1"]
        if fit["git_dirty"] or ev["git_dirty"]:
            raise ValueError(f"{run_id}: produced from a dirty tree")
        if abs((train - val) - m["train_minus_val_macro_f1"]) > 1e-9:
            raise ValueError(f"{run_id}: val macro-F1 of the evaluation differs from the training run")
        key, group, label = _group_and_label(run_id, ladder)
        rows.append(
            {
                "sort": key,
                "group": group,
                "label": label,
                "run_id": run_id,
                "n_train": m["n_train"],
                "train_eval_no_aug_macro_f1": train,
                "val_macro_f1": val,
                "val_macro_f1_ci95": res["ci95"]["macro_f1"],
                "gap": train - val,
                "val_accuracy": res["panel"]["accuracy"],
                "red_flag_val_accuracy_ge_99": bool(res["panel"]["accuracy"] >= 0.99),
                "train_json": f"reports/metrics/{run_id}.json",
                "val_json": f"reports/metrics/{run_id}_val.json",
            }
        )
    if not set(ladder) <= set(runs):
        raise ValueError(f"missing ladder runs: {sorted(set(ladder) - set(runs))}")
    rows.sort(key=lambda r: r.pop("sort"))
    fig = gap_figure(rows)
    out = {
        "fold": 0,
        "decision_rule": "argmax",
        "rows": rows,
        "n_runs": len(rows),
        "excluded": "1-epoch smoke runs (code-path checks, not models) and the plane smoke run",
    }
    _write(
        "p3_train_val_gap.json",
        "gap",
        out,
        [*(r["val_json"] for r in rows), fig],
        {"report": "train_val_gap", "run_ids": [r["run_id"] for r in rows], "decision_rule": "argmax", "fold": 0},
    )
    return out


# ------------------------------------------------------------------ markdown tables for the phase log
def _ci(point: float, ci: dict) -> str:
    return f"{point:.4f} [{ci['lo']:.4f}, {ci['hi']:.4f}]"


def _q(block: dict, key: str) -> str:
    if not block.get("n") or block[key]["point"] is None:
        return "—"
    return _ci(block[key]["point"], block[key])


def markdown() -> str:
    d = _read("p3_downscale_ablation.json")["metrics"]
    r = _read("p3_regularization_ablation.json")["metrics"]
    names = {"downscale_on": "Downscale on", "no_downscale": "no Downscale", "no_aug": "no augmentation"}
    runs = d["runs"]
    out = [
        "### Ablation runs — `reports/metrics/p3_downscale_ablation.json`",
        "| quantity | " + " | ".join(names.values()) + " |",
        "|---|---|---|---|",
        "| run ID | " + " | ".join(runs[k]["run_id"] for k in names) + " |",
        "| val macro-F1 [95% CI] | "
        + " | ".join(_ci(runs[k]["macro_f1"], runs[k]["macro_f1_ci95"]) for k in names)
        + " |",
        "| tumor sensitivity [95% CI] | "
        + " | ".join(_ci(runs[k]["tumor_sensitivity"], runs[k]["tumor_sensitivity_ci95"]) for k in names)
        + " |",
        "| tumor specificity [95% CI] | "
        + " | ".join(_ci(runs[k]["tumor_specificity"], runs[k]["tumor_specificity_ci95"]) for k in names)
        + " |",
        "| ECE (uncalibrated) | " + " | ".join(f"{runs[k]['ece']:.4f}" for k in names) + " |",
        "",
        f"**Rule:** {d['rule']}",
        f"**Triggered:** cost = {runs['no_downscale']['macro_f1']:.4f} − {runs['downscale_on']['macro_f1']:.4f} = {d['cost']:+.4f}; "
        f"{d['branch']}. **Decision: {d['decision']} Downscale.** Final-recipe fold-0 run: **{d['final_recipe_fold0_run_id']}** "
        f"({d['final_recipe']['model']}, imbalance {d['final_recipe']['imbalance']}, aug {d['final_recipe']['aug']}).",
        "",
        "### Resolution counterfactual, fold-0 val tumor images (argmax) — same JSON, `metrics.runs.*.counterfactual`",
        "| run | variant | images | n | flip rate [95% CI] | ΔP(no) [95% CI] |",
        "|---|---|---|---|---|---|",
    ]
    for k, label in names.items():
        for variant, v in runs[k]["counterfactual"]["variants"].items():
            for subset in ("non_identity", "all"):
                b = v[subset]["overall"]
                out.append(
                    f"| {label} | {variant} | {subset} | {b['n']} | {_q(b, 'flip_rate')} | {_q(b, 'delta_p_no')} |"
                )
    for kind, title in (("per_class", "Per class"), ("per_scale_bin", "Per original-scale bin")):
        out += [
            "",
            f"**{title}** (non-identity images; flip rate / ΔP(no), n)",
            "| run | variant | group | n | flip rate [95% CI] | ΔP(no) [95% CI] |",
            "|---|---|---|---|---|---|",
        ]
        for k, label in names.items():
            for variant, v in runs[k]["counterfactual"]["variants"].items():
                for g, b in v["non_identity"][kind].items():
                    out.append(
                        f"| {label} | {variant} | {g} | {b['n']} | {_q(b, 'flip_rate')} | {_q(b, 'delta_p_no')} |"
                    )
    e = d["flip_rate_escalation"]
    worst = max(e["max_per_run"].values(), key=lambda t: t["flip_rate"])
    out += [
        "",
        f"Largest flip rate of any run / variant / subgroup: {worst['flip_rate']:.4f} ({worst['where']}); escalation threshold "
        f"{e['threshold']:.2f}; escalate: {e['escalate']}.",
        "",
        "### Regularization ablation — `reports/metrics/p3_regularization_ablation.json`",
        "| quantity | final recipe | no augmentation |",
        "|---|---|---|",
    ]
    a, b = r["final_recipe"], r["no_aug"]
    for label, fmt in (
        ("run ID", lambda s: s["run_id"]),
        ("val macro-F1 [95% CI]", lambda s: _ci(s["val_macro_f1"], s["val_macro_f1_ci95"])),
        ("train macro-F1 (eval mode, no aug)", lambda s: f"{s['train_eval_no_aug_macro_f1']:.4f}"),
        ("train − val", lambda s: f"{s['train_minus_val_macro_f1']:.4f}"),
        ("val loss (best epoch)", lambda s: f"{s['val_loss']:.4f}"),
        ("best / early-stop epoch", lambda s: f"{s['best_epoch']} / {s['early_stop_epoch']}"),
    ):
        out.append(f"| {label} | {fmt(a)} | {fmt(b)} |")
    out.append(
        f"\nno-aug − final = {r['no_aug_minus_final_macro_f1']:+.4f} (escalate if > {r['escalation']['margin']:.3f}: "
        f"{r['escalation']['escalate']}). No selection is made from this ablation."
    )
    if (METRICS / "p3_learning_curve.json").exists():
        c = _read("p3_learning_curve.json")["metrics"]
        out += [
            "",
            "### Training-size curve — `reports/metrics/p3_learning_curve.json`",
            "| fraction | run ID | n_train | gl / me / pi / no | steps/epoch | val macro-F1 [95% CI] | train macro-F1 | gap | best / stop epoch |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for p in c["points"]:
            counts = " / ".join(str(p["train_class_counts"][k]) for k in ("gl", "me", "pi", "no"))
            out.append(
                f"| {p['fraction']:.2f} | {p['run_id']} | {p['n_train']} | {counts} | {p['steps_per_epoch']} | "
                f"{_ci(p['val_macro_f1'], p['val_macro_f1_ci95'])} | {p['train_eval_no_aug_macro_f1']:.4f} | "
                f"{p['train_minus_val_macro_f1']:.4f} | {p['best_epoch']} / {p['early_stop_epoch']} |"
            )
    if (METRICS / "p3_train_val_gap.json").exists():
        g = _read("p3_train_val_gap.json")["metrics"]
        out += [
            "",
            "### Train–validation gap, all fold-0 runs — `reports/metrics/p3_train_val_gap.json`",
            "| group | model | run ID | n_train | train macro-F1 | val macro-F1 | gap |",
            "|---|---|---|---|---|---|---|",
        ]
        out += [
            f"| {x['group']} | {x['label']} | {x['run_id']} | {x['n_train']} | {x['train_eval_no_aug_macro_f1']:.4f} | "
            f"{x['val_macro_f1']:.4f} | {x['gap']:+.4f} |"
            for x in g["rows"]
        ]
    return "\n".join(out)


def tables() -> None:
    log = PHASE_DOCS / "PHASE_3_LOG.md"
    text = log.read_text()
    block = f"{BEGIN}\n{markdown()}\n{END}"
    if BEGIN in text:
        text = text[: text.index(BEGIN)] + block + text[text.index(END) + len(END) :]
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    log.write_text(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("downscale")
    for name in ("--recipe", "--nods", "--noaug"):
        p.add_argument(name, required=True)
    p = sub.add_parser("regularization")
    p.add_argument("--final", required=True)
    p.add_argument("--noaug", required=True)
    p = sub.add_parser("curve")
    p.add_argument("--final", required=True)
    p.add_argument("--size", nargs=3, required=True)
    sub.add_parser("gap").add_argument("--runs", nargs="+", required=True)
    sub.add_parser("tables")
    a = ap.parse_args(argv)
    escalate = False
    if a.stage == "downscale":
        out = downscale(a.recipe, a.nods, a.noaug)
        escalate = out["flip_rate_escalation"]["escalate"]
        print(
            json.dumps(
                {k: out[k] for k in ("cost", "decision", "final_recipe_fold0_run_id", "flip_rate_escalation")}, indent=1
            )
        )
    elif a.stage == "regularization":
        out = regularization(a.final, a.noaug)
        escalate = out["escalation"]["escalate"]
        print(json.dumps({k: out[k] for k in ("no_aug_minus_final_macro_f1", "escalation")}, indent=1))
    elif a.stage == "curve":
        for pt in curve(a.final, a.size)["points"]:
            print(pt["fraction"], pt["run_id"], pt["n_train"], pt["train_class_counts"], round(pt["val_macro_f1"], 4))
    elif a.stage == "gap":
        for r in gap(a.runs)["rows"]:
            print(r["group"], r["run_id"], r["label"], round(r["gap"], 4))
    else:
        tables()
    return EXIT_ESCALATE if escalate else 0


if __name__ == "__main__":
    raise SystemExit(main())
