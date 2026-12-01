"""P3.6 figures from the summary JSONs and the saved predictions (no model, no image).  ``python -m btmri.eval.final_figures``

Colours are Okabe-Ito (colour-blind safe) with a second cue (line style or marker) wherever series share an axis.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from btmri.eval import final_report as F  # noqa: E402
from btmri.utils.paths import FIGURES  # noqa: E402

BLUE, ORANGE, GREEN, PINK, INK = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#333333"
CLASS_STYLE = {"gl": (BLUE, "-"), "me": (ORANGE, "--"), "pi": (GREEN, "-."), "no": (PINK, ":")}
SET_STYLE = {
    "internal_test": (BLUE, "-", "o"),
    "official": (ORANGE, "--", "s"),
    "clean_t1": (GREEN, "-.", "^"),
    "clean_t2": (PINK, ":", "D"),
}
PLANE_NAMES = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
SHORT_SET = {
    "internal_test": "internal-test\n(headline)",
    "official": "official\n(leakage-affected)",
    "clean_t1": "clean-t1",
    "clean_t2": "clean-t2",
}
DPI = 160


def _style(ax) -> None:
    ax.grid(color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, out: Path, name: str) -> str:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=DPI)
    plt.close(fig)
    print("->", name)
    return f"reports/figures/{name}"


def _set_title(split: str, off_label: str) -> str:
    return f"official ({off_label})" if split == "official" else F.SET_NAME[split]


def _matrix(ax, values: np.ndarray, annot: list[list[str]], ticks: list[str], vmax: float):
    im = ax.imshow(values, cmap="Blues", vmin=0, vmax=vmax)
    for i in range(len(ticks)):
        for j in range(len(ticks)):
            ax.text(
                j,
                i,
                annot[i][j],
                ha="center",
                va="center",
                fontsize=9.5,
                color="white" if values[i, j] > vmax / 2 else "#222222",
            )
    ax.set_xticks(range(len(ticks)), ticks, rotation=20, ha="right")
    ax.set_yticks(range(len(ticks)), ticks)
    ax.set_xlabel("predicted class (label)")
    return im


def cm_figure(split: str, summary: dict, off_label: str, out: Path) -> str:
    """Primary rule: counts and row-normalized."""
    order = summary["class_order"]
    panel = summary["rules"]["threshold"]["overall"]["panel"]
    counts = np.array(panel["confusion_matrix"], float)
    share = np.array(panel["confusion_matrix_row_normalized"], float)
    ticks = [F.CLASS_NAMES[c] for c in order]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, values, fmt, vmax, title, unit in (
        (axes[0], counts, "{:.0f}", counts.max(), "counts", "images (count)"),
        (axes[1], share, "{:.3f}", 1.0, "row-normalized", "share of the true class (0–1)"),
    ):
        im = _matrix(ax, values, [[fmt.format(v) for v in row] for row in values], ticks, vmax)
        ax.set_ylabel("true class (label)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label=unit, shrink=0.8)
    fig.suptitle(
        f"Tumor classifier, {_set_title(split, off_label)}\nprimary rule (A15, t = 0.5), n = {summary['n']}, "
        f"accuracy {panel['accuracy']:.4f}, macro-F1 {panel['macro_f1']:.4f}",
        fontsize=11,
    )
    fig.tight_layout()
    return _save(fig, out, f"p3_cm_{split}.png")


def roc_figure(paths: F.Paths, split: str, summary: dict, off_label: str, out: Path) -> str:
    order = summary["class_order"]
    df = F.predictions(paths, F.CLS_RUN, split)
    panel = summary["rules"]["threshold"]["overall"]["panel"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for i, c in enumerate(order):
        fpr, tpr, _ = roc_curve(df["true_idx"] == i, df[f"prob_{c}"])
        color, style = CLASS_STYLE[c]
        axes[0].plot(
            fpr,
            tpr,
            style,
            color=color,
            linewidth=2,
            label=f"{F.CLASS_NAMES[c]} vs rest (AUC {panel['per_class'][c]['roc_auc_ovr']:.4f})",
        )
    no = order.index("no")
    fpr, tpr, _ = roc_curve(df["true_idx"] != no, 1.0 - df[f"prob_{order[no]}"])
    axes[1].plot(
        fpr, tpr, "-", color=BLUE, linewidth=2, label=f"tumor vs no tumor (AUC {panel['binary_tumor']['roc_auc']:.4f})"
    )
    for rule, color, marker, size in (("threshold", INK, "o", 9), ("argmax", ORANGE, "x", 9)):
        b = summary["rules"][rule]["overall"]["panel"]["binary_tumor"]
        axes[1].plot(
            1 - b["specificity"],
            b["sensitivity"],
            marker,
            color=color,
            markersize=size,
            linestyle="none",
            markeredgewidth=2,
            markerfacecolor="none",
            label=f"{F.RULE_SHORT[rule]}: sens {b['sensitivity']:.4f}, spec {b['specificity']:.4f}",
        )
    for ax, title in (
        (axes[0], "per class, one-vs-rest (zoomed)"),
        (axes[1], "binary: tumor, score = calibrated P(tumor) (zoomed)"),
    ):
        ax.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1, label="chance")
        ax.set_xlim(-0.005, 0.2)
        ax.set_ylim(0.8, 1.005)
        ax.set_xlabel("false-positive rate (share, 0–1)")
        ax.set_ylabel("true-positive rate (share, 0–1)")
        ax.set_title(title, fontsize=10.5)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)
        _style(ax)
    fig.suptitle(f"ROC curves, {_set_title(split, off_label)}, n = {summary['n']}", fontsize=11)
    fig.tight_layout()
    return _save(fig, out, f"p3_roc_{split}.png")


def pr_figure(paths: F.Paths, summaries: dict, off_label: str, out: Path) -> str:
    """Binary precision-recall, four sets: full range and the top corner where the curves live."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6))
    for split, summary in summaries.items():
        order = summary["class_order"]
        df = F.predictions(paths, F.CLS_RUN, split)
        no = order.index("no")
        y = df["true_idx"] != no
        precision, recall, _ = precision_recall_curve(y, 1.0 - df[f"prob_{order[no]}"])
        b = summary["rules"]["threshold"]["overall"]["panel"]["binary_tumor"]
        color, style, _marker = SET_STYLE[split]
        label = f"{_set_title(split, off_label)}: PR-AUC {b['pr_auc']:.4f}, tumor share {y.mean():.3f}"
        for ax in axes:
            ax.step(recall, precision, where="post", linestyle=style, color=color, linewidth=2, label=label)
    for ax, xlim, ylim, title in (
        (axes[0], (0, 1.01), (0, 1.02), "full range"),
        (axes[1], (0.9, 1.002), (0.9, 1.002), "zoom"),
    ):
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("recall = tumor sensitivity (share, 0–1)")
        ax.set_ylabel("precision (share, 0–1)")
        ax.set_title(title)
        _style(ax)
    fig.suptitle(
        "Binary precision-recall, tumor vs no tumor (precision depends on the tumor share, which differs by set)",
        fontsize=11,
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=1, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    return _save(fig, out, "p3_pr_binary.png")


def plane_figure(plane: dict, off_label: str, out: Path) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.6))
    for ax, split in zip(axes.ravel(), F.SETS):
        sec = plane["sections"][split]
        order = sec["class_order"]
        counts = np.array(sec["overall"]["confusion_matrix"], float)
        share = np.array(sec["overall"]["confusion_matrix_row_normalized"], float)
        annot = [[f"{counts[i, j]:.0f}\n{share[i, j]:.3f}" for j in range(len(order))] for i in range(len(order))]
        im = _matrix(ax, share, annot, [PLANE_NAMES[c] for c in order], 1.0)
        ax.set_ylabel("true plane (filename code)")
        ax.set_xlabel("predicted plane")
        title = "official (leakage-affected)" if split == "official" else F.SET_NAME[split]
        ax.set_title(f"{title}\nn = {sec['n']}, accuracy {sec['overall']['accuracy']:.4f}", fontsize=10.5)
        fig.colorbar(im, ax=ax, label="share of the true plane (0–1)", shrink=0.8)
    fig.suptitle(
        f"Plane classifier: count (top) and share of the true plane (bottom) per cell\nofficial = {off_label}",
        fontsize=11,
    )
    fig.tight_layout()
    return _save(fig, out, "p3_plane_cm.png")


def gap_figure(summaries: dict, off_label: str, out: Path) -> str:
    """Primary rule on the four sets with CIs; dots rather than bars because the axis does not start at zero."""
    panels = (
        ("macro_f1", "macro-F1 (4-class)"),
        ("balanced_accuracy", "balanced accuracy"),
        ("tumor_sensitivity", "tumor sensitivity"),
        ("tumor_specificity", "tumor specificity"),
    )
    recs = {(s, k): summaries[s]["rules"]["threshold"]["overall"]["ci95"][k] for s in F.SETS for k, _ in panels}
    lo = min(r["lo"] for r in recs.values())
    ylim = (max(0.0, np.floor(lo * 50) / 50 - 0.01), 1.012)
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.4), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        for x, split in enumerate(F.SETS):
            r = recs[(split, key)]
            color, _style_, marker = SET_STYLE[split]
            ax.errorbar(
                x,
                r["point"],
                yerr=[[r["point"] - r["lo"]], [r["hi"] - r["point"]]],
                fmt=marker,
                color=color,
                markersize=9,
                capsize=5,
                linewidth=2,
                label=_set_title(split, off_label),
            )
            ax.annotate(
                f"{r['point']:.3f}", (x, r["point"]), textcoords="offset points", xytext=(9, -3), fontsize=9, color=INK
            )
        ax.set_xticks(range(len(F.SETS)), [SHORT_SET[s] for s in F.SETS], rotation=35, ha="right", fontsize=9)
        ax.set_xlim(-0.5, len(F.SETS) - 0.2)
        ax.set_title(title)
        _style(ax)
    axes[0].set_ylim(*ylim)
    axes[0].set_ylabel("score (share, 0–1; axis does not start at 0)")
    fig.suptitle(
        "Official vs internal-test and clean sets, primary rule (A15, t = 0.5), 95% cluster-bootstrap CIs",
        fontsize=11.5,
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    return _save(fig, out, "p3_official_vs_internal.png")


def counterfactual_figure(short: dict, out: Path) -> str:
    """Flip rate and ΔP(no) of the non-identity internal-test tumor images, per class and per scale bin, A1 and A2."""
    rules = short["counterfactual"]["rules"]
    base = rules["threshold"]["variants"]["A1"]["non_identity"]
    groups = [("all tumor", ("overall", None))] + [(F.CLASS_NAMES[c], ("per_class", c)) for c in base["per_class"]]
    groups += [(f"bin {b}", ("per_scale_bin", b)) for b in base.get("per_scale_bin", {})]

    def block(rule: str, variant: str, where: tuple) -> dict:
        d = rules[rule]["variants"][variant]["non_identity"][where[0]]
        return d if where[1] is None else d[where[1]]

    x = np.arange(len(groups))
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.6), sharex=True)
    series = (("A1", BLUE, "o", -0.14, "A1: downscale"), ("A2", ORANGE, "s", 0.14, "A2: downscale + JPEG q90"))
    for ax, key, title, ylabel in (
        (
            axes[0],
            "flip_rate",
            "flip rate: called tumor before, no tumor after (primary rule)",
            "flip rate (share, 0–1)",
        ),
        (axes[1], "delta_p_no", "mean change of calibrated P(no tumor)", "ΔP(no tumor) (probability)"),
    ):
        top = 0.0
        for variant, color, marker, dx, label in series:
            for i, (_, where) in enumerate(groups):
                b = block("threshold", variant, where)
                r = b[key]
                if r["point"] is None:
                    continue
                err = [[max(r["point"] - r["lo"], 0)], [max(r["hi"] - r["point"], 0)]]
                ax.errorbar(
                    i + dx,
                    r["point"],
                    yerr=err,
                    fmt=marker,
                    color=color,
                    markersize=7,
                    capsize=4,
                    linewidth=1.8,
                    label=label if i == 0 else None,
                )
                top = max(top, r["hi"])
        ax.axhline(0, color="#999999", linewidth=1)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel(ylabel)
        limit = max(top * 1.25, 0.02)
        ax.set_ylim(-0.08 * limit, limit) if key == "flip_rate" else ax.set_ylim(
            top=limit
        )  # a flip rate is never negative
        _style(ax)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    labels = [
        f"{name}\n(n={block('threshold', 'A1', where)['n']}{', sparse' if block('threshold', 'A1', where).get('sparse') else ''})"
        for name, where in groups
    ]
    axes[1].set_xticks(x, labels, fontsize=9)
    axes[1].set_xlabel(
        "group of internal-test tumor images (scale bin = dev quartile of the original crop side, Q1 smallest)"
    )
    v = rules["threshold"]["variants"]["A1"]
    fig.suptitle(
        f"Resolution counterfactual to {short['counterfactual']['target_side_px']} px on internal-test tumor images "
        f"(non-identity; {v['n_identity']} of {v['n_tumor']} identity), 95% cluster-bootstrap CIs; red-flag limit for flip rate "
        f"{short['red_flag']['flip_rate_limit']:.2f}",
        fontsize=10.5,
    )
    fig.tight_layout()
    return _save(fig, out, "p3_counterfactual.png")


def make_figures(paths: F.Paths = F.Paths(), out: Path = FIGURES) -> list[str]:
    summaries = {s: F.read(paths, f"p3_eval_{s}.json")["metrics"] for s in F.SETS}
    off_label = summaries["official"]["row_label"]
    done = [cm_figure(s, m, off_label, out) for s, m in summaries.items()]
    done += [roc_figure(paths, s, m, off_label, out) for s, m in summaries.items()]
    done.append(pr_figure(paths, summaries, off_label, out))
    done.append(plane_figure(F.read(paths, "p3_plane_eval.json")["metrics"], off_label, out))
    done.append(gap_figure(summaries, off_label, out))
    done.append(counterfactual_figure(F.read(paths, "p3_shortcut_checks.json")["metrics"], out))
    return done


def main() -> None:
    make_figures()


if __name__ == "__main__":
    main()
