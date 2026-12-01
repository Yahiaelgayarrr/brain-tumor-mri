"""P4.3 steps 4–6: epoch curves, train–val gap figure, seed-variance summary. Reads saved JSONs only; no model, no test set.

``python -m btmri.eval.seg_p43_report --stage {curves,gap,seeds} [--docs-out <file>]``

* ``curves``: ``p4_learning_curve_epochs.png`` and the Dice+BCE early-stop diagnostic ``p4_epoch_curves.json`` (descriptive);
* ``gap``: ``p4_train_val_gap.png`` from ``p4_train_val_gap.json`` (written by ``btmri.eval.seg_gap``);
* ``seeds``: ``p4_seed_variance.json`` and the P4.3 rows of ``docs/03_EXPERIMENTS.md``. Reported only: selection stays seed 42.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from btmri.eval import seg_p42_report as p42
from btmri.train.seg_p43 import PLAN, WALL_CLOCK, config_differences, saved_config
from btmri.utils.config import load_seg_config
from btmri.utils.metrics_io import write_metrics_json
from btmri.utils.paths import DOCS, METRICS, MODELS, REPORTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C_TRAIN, C_VAL = "#0072B2", "#D55E00"  # Okabe-Ito blue / vermillion
CURVE_RUNS = ("P4-SEG-003", "P4-SEG-004", "P4-SEG-005")
RUN_LABEL = {"P4-SEG-003": "BCE, tumor-only", "P4-SEG-004": "Dice+BCE, tumor-only", "P4-SEG-005": "BCE, + empty masks"}
EQUAL_EPOCHS = (5, 10, 11, 15, 19)
CONFIG_ORIGINALS = ("P4-SEG-003", "P4-SEG-004", "P4-SEG-005")
SEEDS = (42, 0, 1)
SELECTED = "P4-SEG-005"


def _load(name: str) -> dict:
    return json.loads((METRICS / name).read_text())


def _history(run_id: str) -> tuple[list[dict], dict]:
    m = _load(f"{run_id}.json")["metrics"]
    return m["history"], m


# ------------------------------------------------------------------ step 4: curves and diagnostic
def slope_per_epoch(history: list[dict], key: str, first: int, last: int) -> float:
    """Least-squares slope of ``key`` over epochs first..last (inclusive): a one-number description of the direction."""
    rows = [h for h in history if first <= h["epoch"] <= last]
    return float(np.polyfit([h["epoch"] for h in rows], [h[key] for h in rows], 1)[0])


def early_stop_diagnostic(h_bce: list[dict], h_dice: list[dict], best_epoch: int, stop_epoch: int) -> dict:
    """What the Dice+BCE run's val Dice was doing when patience ran out, beside the BCE run at the same epochs. Descriptive only."""
    by_b, by_d = {h["epoch"]: h for h in h_bce}, {h["epoch"]: h for h in h_dice}
    after = [by_d[e]["val_dice"] for e in range(best_epoch + 1, stop_epoch + 1)]
    window = [by_d[e]["val_dice"] for e in range(best_epoch, stop_epoch + 1)]
    half = len(after) // 2
    return {
        "equal_epochs": {
            str(e): {
                "bce_003": by_b[e]["val_dice"],
                "dice_bce_004": by_d[e]["val_dice"],
                "difference_bce_minus_dice_bce": by_b[e]["val_dice"] - by_d[e]["val_dice"],
            }
            for e in EQUAL_EPOCHS
        },
        "dice_bce_val_dice_by_epoch": {str(e): by_d[e]["val_dice"] for e in range(best_epoch, stop_epoch + 1)},
        "best_epoch": best_epoch,
        "stop_epoch": stop_epoch,
        "val_dice_slope_per_epoch_best_to_stop": slope_per_epoch(h_dice, "val_dice", best_epoch, stop_epoch),
        "val_dice_slope_per_epoch_after_best": slope_per_epoch(h_dice, "val_dice", best_epoch + 1, stop_epoch),
        "mean_val_dice_first_half_after_best": float(np.mean(after[:half])),
        "mean_val_dice_second_half_after_best": float(np.mean(after[half:])),
        "median_val_dice_best_to_stop": float(np.median(window)),
        "max_val_dice_after_best": max(after),
        "best_val_dice": by_d[best_epoch]["val_dice"],
        "train_dice_at_best": by_d[best_epoch]["train_dice"],
        "train_dice_at_stop": by_d[stop_epoch]["train_dice"],
        "train_dice_slope_per_epoch_best_to_stop": slope_per_epoch(h_dice, "train_dice", best_epoch, stop_epoch),
        "train_loss_at_best": by_d[best_epoch]["train_loss"],
        "train_loss_at_stop": by_d[stop_epoch]["train_loss"],
        "lr_at_stop_over_peak_lr": by_d[stop_epoch]["lr"] / max(h["lr"] for h in h_dice),
    }


def plot_curves(path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for col, run in enumerate(CURVE_RUNS):
        h, m = _history(run)
        e = [r["epoch"] for r in h]
        for ax, keys, ylabel in (
            (
                axes[0, col],
                ("train_loss", "val_loss"),
                f"{'Dice+BCE' if m['loss']['name'] == 'dice_bce' else 'BCE'} loss (log scale)",
            ),
            (axes[1, col], ("train_dice", "val_dice"), "mean Dice, tumor images (0–1)"),
        ):
            for key, color, name in zip(keys, (C_TRAIN, C_VAL), ("train (augmented batches)", "val")):
                ax.plot(e, [r[key] for r in h], color=color, lw=1.8, label=name)
            ax.axvline(m["best_epoch"], color="black", lw=1, ls="--", label=f"best epoch {m['best_epoch']}")
            ax.axvline(m["stop_epoch"], color="#777777", lw=1.4, ls=":", label=f"stop epoch {m['stop_epoch']}")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
        axes[0, col].set_yscale("log")
        axes[0, col].set_title(f"{run}: {RUN_LABEL[run]}")
        axes[0, col].legend(fontsize=8, loc="upper right")
        axes[1, col].set_ylim(0.2, 1.0)
        axes[1, col].legend(fontsize=8, loc="lower right")
        axes[1, col].set_xlabel("epoch")
    fig.suptitle(
        "U-Net epoch curves, fold 0 (each loss panel has its own scale; BCE and Dice+BCE values are not comparable)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def stage_curves() -> None:
    plot_curves(REPORTS / "figures" / "p4_learning_curve_epochs.png")
    h3, _ = _history("P4-SEG-003")
    h4, m4 = _history("P4-SEG-004")
    metrics = {
        "purpose": "descriptive only; no rule or selection uses these numbers",
        "runs": {
            r: {k: _load(f"{r}.json")["metrics"][k] for k in ("best_epoch", "stop_epoch", "early_stop_epoch")}
            for r in CURVE_RUNS
        },
        "dice_bce_early_stop_diagnostic": early_stop_diagnostic(h3, h4, m4["best_epoch"], m4["stop_epoch"]),
    }
    write_metrics_json(
        METRICS / "p4_epoch_curves.json",
        run_id="P4-REP-006",
        phase=4,
        task="REP",
        cfg=load_seg_config("configs/seg_base.yaml"),
        metrics=metrics,
        split="dev fold 0 (training histories)",
        artifacts=[
            "reports/metrics/p4_epoch_curves.json",
            "reports/figures/p4_learning_curve_epochs.png",
            *[f"reports/metrics/{r}.json" for r in CURVE_RUNS],
        ],
    )
    print(json.dumps(metrics, indent=1))


# ------------------------------------------------------------------ step 5: gap figure
def stage_gap() -> None:
    runs = _load("p4_train_val_gap.json")["metrics"]["runs"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw={"width_ratios": [2.3, 1]})
    x, w = np.arange(len(CURVE_RUNS)), 0.36
    for off, side, color, label in (
        (-w / 2, "train", C_TRAIN, "train images (no augmentation)"),
        (w / 2, "val", C_VAL, "validation images"),
    ):
        vals = [runs[r][side]["mean_dice"] for r in CURVE_RUNS]
        bars = a.bar(x + off, vals, w - 0.02, color=color, label=label)
        a.bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
    for i, r in enumerate(CURVE_RUNS):
        a.text(
            i,
            max(runs[r]["train"]["mean_dice"], runs[r]["val"]["mean_dice"]) + 0.07,
            f"gap {runs[r]['gap_mean_dice']:+.3f}",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    a.set_xticks(x, [f"{r}\n{RUN_LABEL[r]}" for r in CURVE_RUNS], fontsize=9)
    a.set_ylim(0, 1.15)
    a.set_ylabel("mean Dice, tumor images (0–1)")
    n = runs[SELECTED]
    a.set_title(f"Tumor Dice (train n={n['train']['n_tumor']}, val n={n['val']['n_tumor']})")
    a.legend(loc="lower center", fontsize=9, framealpha=1)

    vals = [100 * n["train"]["fp_rate"], 100 * n["val"]["fp_rate"]]
    bars = b.bar([0, 1], vals, 0.6, color=[C_TRAIN, C_VAL])
    b.bar_label(
        bars,
        labels=[f"{n[s]['n_fp']}/{n[s]['n_no_tumor']}\n{v:.2f}%" for s, v in zip(("train", "val"), vals)],
        fontsize=9,
        padding=2,
    )
    b.set_xticks([0, 1], ["train\n(seen in training)", "validation\n(unseen)"])
    b.set_ylim(0, max(vals) * 1.45 + 0.5)
    b.set_ylabel("false-positive rate (% of no-tumor images)")
    b.set_title(f"{SELECTED}: false masks\non no-tumor images")
    for ax in (a, b):
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("Train–validation gap, U-Net best checkpoints, fold 0, threshold 0.5, min_area 0")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "p4_train_val_gap.png", dpi=160)
    plt.close(fig)
    print("-> reports/figures/p4_train_val_gap.png")


# ------------------------------------------------------------------ step 6: seed variance
def seed_runs(original: str) -> dict[int, str]:
    """{seed: run id} of one configuration: the seed-42 original and its two repeats."""
    return {42: original, **{p.seed: p.run_id for p in PLAN if p.original == original}}


def run_numbers(run_id: str) -> dict:
    panel = p42.run_panel(run_id)
    train = _load(f"{run_id}.json")
    return {
        "run_id": run_id,
        "seed": train["seed"],
        "val_mean_dice": panel["val_tumor"]["dice"]["mean"],
        "n_tumor": panel["val_tumor"]["n"],
        "n_fp": panel["no_tumor"]["n_fp"],
        "n_no_tumor": panel["no_tumor"]["n"],
        "fp_rate": panel["no_tumor"]["fp_rate"],
        "best_epoch": panel["best_epoch"],
        "stop_epoch": panel["stop_epoch"],
        "early_stopped": panel["early_stopped"],
        "history_finite": panel["history_finite"],
        "red_flag_val_dice_ge_95": panel["red_flag_val_dice_ge_95"],
        "data_manifest_hash": train["data_manifest_hash"],
    }


def mean_std(values: list[float]) -> dict:
    """Mean and SAMPLE standard deviation (ddof 1); with 3 values it is a rough indication, not a precise estimate."""
    v = np.asarray(values, float)
    return {
        "mean": float(v.mean()),
        "std_ddof1": float(v.std(ddof=1)),
        "min": float(v.min()),
        "max": float(v.max()),
        "n": int(len(v)),
    }


def comparisons(dice: dict[str, dict[int, float]]) -> dict:
    """Both pre-registered rules applied separately at each seed. ``dice[original][seed]`` = val mean Dice.

    The empty-mask arm was trained with BCE at every seed, so the training-set comparison is always BCE (003 family) minus
    BCE + empty masks (005 family); ``loss_rule_picks_bce_at_every_seed`` says whether that conditioning holds.
    """
    bce, dbce, empty = (dice[r] for r in CONFIG_ORIGINALS)
    out = {}
    for name, a, b, rule, text in (
        ("bce_minus_dice_bce", bce, dbce, p42.loss_rule, p42.LOSS_RULE_TEXT),
        ("arm_a_minus_include_empty", bce, empty, p42.trainset_rule, p42.TRAINSET_RULE_TEXT),
    ):
        per_seed = {str(s): {"difference": a[s] - b[s], "rule_outcome": rule(a[s], b[s])} for s in SEEDS}
        diffs = [per_seed[str(s)]["difference"] for s in SEEDS]
        outcomes = {v["rule_outcome"] for v in per_seed.values()}
        out[name] = {
            "rule": text,
            "per_seed": per_seed,
            "difference_summary": mean_std(diffs),
            "same_outcome_at_every_seed": len(outcomes) == 1,
            "seed_42_outcome": per_seed["42"]["rule_outcome"],
            "sign_changes_across_seeds": bool(min(diffs) < 0 < max(diffs)),
        }
    out["loss_rule_picks_bce_at_every_seed"] = all(
        v["rule_outcome"] == "bce" for v in out["bce_minus_dice_bce"]["per_seed"].values()
    )
    return out


def build_seed_variance() -> dict:
    configs, dice = {}, {}
    for original in CONFIG_ORIGINALS:
        ids = seed_runs(original)
        runs = {s: run_numbers(ids[s]) for s in SEEDS}
        for s, r in runs.items():
            if r["seed"] != s:
                raise RuntimeError(f"{r['run_id']} records seed {r['seed']}, expected {s}")
        dice[original] = {s: runs[s]["val_mean_dice"] for s in SEEDS}
        configs[original] = {
            "label": RUN_LABEL[original],
            "runs_by_seed": {str(s): runs[s] for s in SEEDS},
            "val_mean_dice": mean_std([runs[s]["val_mean_dice"] for s in SEEDS]),
            "n_fp": mean_std([runs[s]["n_fp"] for s in SEEDS]),
            "best_epoch": mean_std([runs[s]["best_epoch"] for s in SEEDS]),
        }
    diffs = {p.run_id: sorted(config_differences(saved_config(p.run_id), saved_config(p.original))) for p in PLAN}
    hashes = {r["data_manifest_hash"] for c in configs.values() for r in c["runs_by_seed"].values()}
    return {
        "statement": "Reported only. Selection stays the seed-42 run P4-SEG-005, as pre-registered; no rule is re-decided here.",
        "selected_p4_model": SELECTED,
        "seeds": list(SEEDS),
        "split": "dev fold 0 validation, threshold 0.5, min_area 0",
        "configs": configs,
        "comparisons": comparisons(dice),
        "dice_bce_seed_runs_best_stop_epochs": {
            r["run_id"]: {"best_epoch": r["best_epoch"], "stop_epoch": r["stop_epoch"]}
            for r in configs["P4-SEG-004"]["runs_by_seed"].values()
        },
        "checks": {
            "config_keys_that_differ_from_original": diffs,
            "only_seed_and_run_id_differ": all(d == ["run_id", "seed"] for d in diffs.values()),
            "same_data_manifest_hash": len(hashes) == 1,
            "all_histories_finite": all(
                r["history_finite"] for c in configs.values() for r in c["runs_by_seed"].values()
            ),
            "any_red_flag_val_dice_ge_95": any(
                r["red_flag_val_dice_ge_95"] for c in configs.values() for r in c["runs_by_seed"].values()
            ),
        },
    }


def experiment_rows() -> list[str]:
    rows = []
    for p in PLAN:
        panel = p42.run_panel(p.run_id)
        loss = f"dice_bce w {panel['bce_weight']}" if panel["loss"] == "dice_bce" else "bce"
        wall = MODELS / p.run_id / WALL_CLOCK
        date = (json.loads(wall.read_text())["end"] if wall.is_file() else _load(f"{p.run_id}.json")["timestamp"])[:10]
        rows.append(
            f"| {p.run_id} | {date} | U-Net resnet34 (ImageNet) | fold 0, train {panel['train_set']}, loss {loss}, batch 16, lr 3e-4, "
            f"≤ 60 epochs, patience 8, **seed {p.seed}**, deterministic off; best/stop epoch {panel['best_epoch']}/{panel['stop_epoch']} | "
            f"mean Dice {p42._ci(panel['val_mean_dice_ci95'])} (tumor, n={panel['val_tumor']['n']}); no-tumor FP "
            f"{panel['no_tumor']['n_fp']}/{panel['no_tumor']['n']}; min_area 0 | — | — | `reports/metrics/{p.run_id}.json`, "
            f"`reports/metrics/{p.run_id}_val_seg.json` | seed-variance repeat of {p.original} (reported only, not a candidate) |"
        )
    return rows


def update_experiments(path: Path, rows: list[str]) -> None:
    """Replace (or add) the P4.3 rows right after the P4-SEG-006 row; running twice gives the same file."""
    prefixes = tuple(f"| {p.run_id} |" for p in PLAN)
    lines = [ln for ln in path.read_text().split("\n") if not ln.startswith(prefixes)]
    at = next(i for i, ln in enumerate(lines) if ln.startswith("| P4-SEG-006 |"))
    path.write_text("\n".join(lines[: at + 1] + rows + lines[at + 1 :]))


def seed_tables(m: dict) -> str:
    out = ["| config | seed 42 | seed 0 | seed 1 | mean ± std (ddof 1) |", "|" + "---|" * 5]
    for original, c in m["configs"].items():
        cells = [
            f"{r['val_mean_dice']:.4f}, FP {r['n_fp']}/{r['n_no_tumor']}, ep {r['best_epoch']}/{r['stop_epoch']} ({r['run_id'][-3:]})"
            for r in (c["runs_by_seed"][str(s)] for s in SEEDS)
        ]
        out.append(
            f"| {c['label']} | "
            + " | ".join(cells)
            + f" | Dice {c['val_mean_dice']['mean']:.4f} ± {c['val_mean_dice']['std_ddof1']:.4f}; "
            f"FP {c['n_fp']['mean']:.1f} ± {c['n_fp']['std_ddof1']:.1f} |"
        )
    out += [
        "",
        "| comparison | seed 42 | seed 0 | seed 1 | mean ± std | same outcome at every seed |",
        "|" + "---|" * 6,
    ]
    for key in ("bce_minus_dice_bce", "arm_a_minus_include_empty"):
        c = m["comparisons"][key]
        cells = [f"{c['per_seed'][str(s)]['difference']:+.4f} → {c['per_seed'][str(s)]['rule_outcome']}" for s in SEEDS]
        s = c["difference_summary"]
        out.append(
            f"| {key} | " + " | ".join(cells) + f" | {s['mean']:+.4f} ± {s['std_ddof1']:.4f} | "
            f"{'yes' if c['same_outcome_at_every_seed'] else 'NO'} |"
        )
    return "\n".join(out) + "\n"


def stage_seeds(docs_out: str | None) -> None:
    metrics = build_seed_variance()
    if not metrics["checks"]["only_seed_and_run_id_differ"]:
        raise RuntimeError(
            f"a seed run changed more than the seed: {metrics['checks']['config_keys_that_differ_from_original']}"
        )
    sources = [
        f"reports/metrics/{r}{s}.json"
        for o in CONFIG_ORIGINALS
        for r in seed_runs(o).values()
        for s in ("", "_val_seg")
    ]
    write_metrics_json(
        METRICS / "p4_seed_variance.json",
        run_id="P4-REP-007",
        phase=4,
        task="REP",
        cfg=load_seg_config("configs/seg_base.yaml"),
        metrics=metrics,
        split="dev fold 0 validation",
        artifacts=["reports/metrics/p4_seed_variance.json", *sources],
    )
    update_experiments(DOCS / "03_EXPERIMENTS.md", experiment_rows())
    tables = seed_tables(metrics)
    if docs_out:
        Path(docs_out).write_text(tables)
    print(tables)
    print("checks:", json.dumps(metrics["checks"], indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("curves", "gap", "seeds"))
    ap.add_argument("--docs-out", default=None, help="seeds stage: also write the markdown tables to this file")
    a = ap.parse_args(argv)
    {"curves": stage_curves, "gap": stage_gap, "seeds": lambda: stage_seeds(a.docs_out)}[a.stage]()


if __name__ == "__main__":
    main()
