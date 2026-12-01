"""P5 Grad-CAM figures, drawn from the saved maps and the scoring JSON files only (no model; run after evaluate and notumor).

``python -m btmri.xai.figures --config configs/xai.yaml``

* ``p5_gradcam_overlays.png``      what the primary maps look like: random correct and misclassified tumor images per class;
* ``p5_gradcam_vs_baselines.png``  Grad-CAM next to the three guesses that never look at the model;
* ``p5_notumor_attention.png``     where the weight goes on no-tumor images, and 12 random examples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

from btmri.utils.metrics_io import load_config, repo_path
from btmri.utils.paths import FIGURES, METRICS
from btmri.xai import evaluate as ev
from btmri.xai import notumor as nt
from btmri.xai.gradcam import upsample

CLASS_NAMES = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no tumor"}
# Okabe-Ito colours (colour-blind safe); each entity keeps its colour across figures
CAM_COLOR, CENTRE_COLOR, GAUSS_COLOR, UNIFORM_COLOR, MARK = "#0072B2", "#E69F00", "#009E73", "#999999", "#D55E00"
REGION_COLORS = {"head_interior": "#0072B2", "head_edge_ring": "#E69F00", "zeroed_background": "#999999"}


def pick(names: list[str], n: int, rng: np.random.Generator) -> list[str]:
    """Up to ``n`` of the sorted names, seeded; all of them (sorted) when there are not more than ``n``."""
    pool = sorted(names)
    return pool if len(pool) <= n else sorted(str(b) for b in rng.choice(pool, size=n, replace=False))


def _number(basename: str) -> str:
    return basename.split("_")[2]


def _tile(ax, image: np.ndarray, up: np.ndarray, alpha: float, cmap: str) -> None:
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.imshow(up, cmap=cmap, vmin=0, vmax=1, alpha=alpha)
    ax.set_xticks([])
    ax.set_yticks([])


def overlays(cfg: dict, inputs: dict, path: Path) -> dict:
    """One row per true class: random correct images, then misclassified ones; primary maps, mask, maximum and 15 px circle."""
    fc, tol = cfg["evaluation"]["figure"], float(cfg["evaluation"]["tolerance_px"])
    n_ok, n_bad = int(fc["correct_per_class"]), int(fc["misclassified_per_class"])
    meta, npz = inputs["meta"], inputs["npz"]
    names = [str(b) for b in meta["basename"]]
    index = {b: i for i, b in enumerate(names)}
    rng = np.random.default_rng(int(cfg["seed"]))
    chosen, totals = {}, {}
    for code in ("gl", "me", "pi"):
        mine = np.flatnonzero(npz["class_true"] == code)
        ok = [names[i] for i in mine if npz["class_target"][i] == code]
        bad = [names[i] for i in mine if npz["class_target"][i] != code]
        chosen[code] = {"correct": pick(ok, n_ok, rng), "misclassified": pick(bad, n_bad, rng)}
        totals[code] = len(bad)

    fig = plt.figure(figsize=(2.9 * (n_ok + n_bad) + 0.9, 10.8))
    grid = fig.add_gridspec(
        3,
        n_ok + n_bad + 1,
        width_ratios=[1] * n_ok + [0.12] + [1] * n_bad,
        left=0.03,
        right=0.93,
        top=0.88,
        bottom=0.07,
        wspace=0.04,
        hspace=0.24,
    )
    for row, code in enumerate(("gl", "me", "pi")):
        tiles = [(k, b) for k, b in enumerate(chosen[code]["correct"])]
        tiles += [(n_ok + 1 + k, b) for k, b in enumerate(chosen[code]["misclassified"])]
        for col, name in tiles:
            i = index[name]
            ax = fig.add_subplot(grid[row, col])
            up = upsample(npz[ev.ROWS[ev.PRIMARY]][i : i + 1])[0]
            _tile(ax, ev.read_grey(meta.at[i, "processed_z_path"]), up, float(fc["alpha"]), fc["cmap"])
            ax.contour(
                ev.read_grey(meta.at[i, "mask_path"]) > ev.MASK_THRESHOLD, levels=[0.5], colors="white", linewidths=1.4
            )
            if up.any():
                y, x = np.unravel_index(int(up.argmax()), up.shape)
                halo = [pe.withStroke(linewidth=3.5, foreground="black")]
                ax.plot(x, y, marker="+", markersize=13, markeredgewidth=2, color=MARK, path_effects=halo)
                ax.add_patch(Circle((x, y), tol, fill=False, edgecolor=MARK, linewidth=1.5, path_effects=halo))
            zero = "" if up.any() else " (all-zero map)"
            ax.set_title(
                f"#{_number(name)}: target {CLASS_NAMES[str(npz['class_target'][i])]}\n"
                f"P(tumor) {float(npz['p_tumor'][i]):.3f}{zero}",
                fontsize=9.5,
            )
            if col == 0:
                ax.set_ylabel(f"true {CLASS_NAMES[code]}", fontsize=12)
    shown = ", ".join(f"{CLASS_NAMES[c]} {len(chosen[c]['misclassified'])} of {totals[c]}" for c in totals)
    fig.text(0.23, 0.935, f"correct ({n_ok} random per class, seed {cfg['seed']})", ha="center", fontsize=13)
    fig.text(0.70, 0.935, f"misclassified (shown: {shown})", ha="center", fontsize=13)
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=fc["cmap"]), cax=fig.add_axes([0.945, 0.2, 0.01, 0.55])
    )
    bar.set_label("Grad-CAM value (unitless, per-image 0 to 1)")
    handles = [
        Line2D([], [], color="white", linewidth=2, label="expert tumor mask outline"),
        Line2D(
            [],
            [],
            color=MARK,
            marker="+",
            linestyle="none",
            markersize=11,
            markeredgewidth=2,
            label="first map maximum",
        ),
        Line2D(
            [],
            [],
            color=MARK,
            marker="o",
            markerfacecolor="none",
            linestyle="none",
            markersize=11,
            label=f"{tol:g} px circle",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=11,
        facecolor="#555555",
        labelcolor="white",
        edgecolor="none",
    )
    fig.suptitle(
        "Grad-CAM on internal-test tumor images, layer4 (8x8 map), bf16, P3-CLS-006; target = A15 decision "
        "(images 256x256 px)",
        fontsize=14,
        y=0.985,
    )
    fig.savefig(path, dpi=int(fc["dpi"]))
    plt.close(fig)
    return chosen


def vs_baselines(cfg: dict, metrics: dict, path: Path) -> None:
    """Rows = the three metrics, columns = correct and misclassified; bars per class with 95% cluster-bootstrap intervals."""
    row = metrics["rows"][ev.PRIMARY]
    gauss = ev.gaussian_name(float(cfg["evaluation"]["gaussian_sigma_r"][0]))
    groups = ["gl", "me", "pi", "all"]
    panels = [
        ("pointing_strict", "pointing game, strict (hit rate)"),
        ("pointing_15px", "pointing game, 15 px (hit rate)"),
        ("energy", "energy inside the mask (share)"),
    ]
    series = {
        "cam": ("Grad-CAM", CAM_COLOR),
        ev.CENTRE: ("brain-centre point (= Gaussian peak)", CENTRE_COLOR),
        gauss: ("centred Gaussian, sigma 0.5 r_eq (energy)", GAUSS_COLOR),
        ev.UNIFORM: ("uniform over the brain", UNIFORM_COLOR),
    }
    fig, axes = plt.subplots(3, 2, figsize=(15, 12.5), sharey="row", layout="constrained")
    for j, state in enumerate(("correct", "misclassified")):
        blocks = [row["per_class_correctness"][c][state] for c in groups[:3]] + [row[state]]
        for i, (metric, label) in enumerate(panels):
            ax = axes[i, j]
            keys = ["cam", gauss, ev.UNIFORM] if metric == "energy" else ["cam", ev.CENTRE, ev.UNIFORM]
            width = 0.26
            for g, block in enumerate(blocks):
                if not block["n"]:
                    continue
                for k, key in enumerate(keys):
                    rec = block["cam"][metric] if key == "cam" else block["baselines"][key][metric]
                    x = g + (k - 1) * width
                    ax.bar(x, rec["point"], width - 0.02, color=series[key][1])
                    ax.errorbar(
                        x,
                        rec["point"],
                        yerr=[[max(rec["point"] - rec["lo"], 0)], [max(rec["hi"] - rec["point"], 0)]],
                        color="black",
                        capsize=3,
                        linewidth=1,
                    )
                    if key == "cam":
                        ax.text(x, rec["hi"], f"{rec['point']:.2f}", ha="center", va="bottom", fontsize=9)
            names = [CLASS_NAMES[c] for c in groups[:3]] + ["all tumor"]
            ax.set_xticks(range(4), [f"{name}\nn = {b['n']}" for name, b in zip(names, blocks)])
            ax.grid(axis="y", alpha=0.3)
            ax.set_axisbelow(True)
            ax.set_title(
                f"{label}: {state}" + (" (small groups: wide intervals)" if state == "misclassified" else ""),
                fontsize=11,
            )
            if j == 0:
                ax.set_ylabel(label)
            if i == 2:
                ax.set_xlabel("true class")
    for i in range(3):
        top = max(axes[i, j].get_ylim()[1] for j in (0, 1))
        axes[i, 0].set_ylim(0, top * 1.08)
    handles = [Patch(color=color, label=name) for name, color in series.values()]
    handles.append(Line2D([], [], color="black", label="95% cluster-bootstrap CI"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=11)
    fig.suptitle(
        "Grad-CAM (layer4, bf16) vs trivial baselines on the same internal-test tumor images. A point has no energy; "
        "the Gaussian's pointing equals the centre point's.",
        fontsize=12.5,
    )
    fig.savefig(path, dpi=int(cfg["evaluation"]["figure"]["dpi"]))
    plt.close(fig)


def notumor_figure(cfg: dict, inputs: dict, metrics: dict, path: Path) -> list[str]:
    """(A) region shares, energy next to area; (B) random no-tumor maps with the head outline and the ring's inner edge."""
    fc = cfg["evaluation"]["figure"]
    fraction = float(metrics["primary_ring_fraction"])
    block = metrics["rows"][metrics["primary_row"]]["ring"][f"{fraction:.2f}"]
    fig = plt.figure(figsize=(16, 13.5))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.08])

    ax = top.subplots()
    top.subplots_adjust(left=0.06, right=0.78, top=0.86, bottom=0.13)
    groups = [
        ("no tumor, all", block["no_tumor"]),
        ("tumor, all", block["tumor"]),
        *[(f"no tumor, {p}", block["no_tumor_per_plane"][p]) for p in ("axial", "coronal", "sagittal")],
    ]
    positions = [0, 1, 2.35, 3.35, 4.35]
    width = 0.34
    for x, (_, g) in zip(positions, groups):
        for offset, kind, hatch in ((-0.19, "energy_share", None), (0.19, "area_share", "///")):
            base = 0.0
            for region in nt.REGIONS:
                value = g[kind][region]["point"]
                ax.bar(
                    x + offset,
                    value,
                    width,
                    bottom=base,
                    color=REGION_COLORS[region],
                    hatch=hatch,
                    edgecolor="white",
                    linewidth=1.2,
                )
                base += value
            out = g[kind][nt.OUTSIDE]
            ax.text(
                x + offset,
                1.015,
                f"{'CAM' if hatch is None else 'area'}\n{out['point']:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
            )
    ax.set_xticks(positions, [f"{name}\nn = {g['n']}" for name, g in groups])
    ax.set_ylim(0, 1.13)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("share of the total (0 to 1)")
    ax.set_xlabel("group of internal-test images")
    ax.set_title(
        f"A. Region shares: Grad-CAM energy (solid) next to region area (hatched), ring = {fraction:g} x r_eq. "
        "Numbers: ring + background share.",
        fontsize=11,
        pad=8,
    )
    handles = [Patch(color=REGION_COLORS[r], label=nt.REGION_NAMES[r]) for r in nt.REGIONS]
    handles += [
        Patch(facecolor="white", edgecolor="black", label="solid: CAM energy"),
        Patch(facecolor="white", edgecolor="black", hatch="///", label="hatched: area (uniform map)"),
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=10.5)

    meta, npz = inputs["meta"], inputs["npz"]
    names = [str(b) for b in meta["basename"]]
    rng = np.random.default_rng(int(cfg["seed"]))
    pool = sorted(b for b, c in zip(names, meta["class_code"]) if c == "no")
    chosen = [str(b) for b in rng.choice(pool, size=int(fc["notumor_tiles"]), replace=False)]
    axes = bottom.subplots(2, len(chosen) // 2)
    bottom.subplots_adjust(left=0.01, right=0.92, top=0.86, bottom=0.07, wspace=0.03, hspace=0.18)
    for ax, name in zip(axes.ravel(), chosen):
        i = names.index(name)
        image = ev.read_grey(meta.at[i, "processed_z_path"])
        head = ev.head_geometry(image)
        up = upsample(npz[ev.ROWS[ev.PRIMARY]][i : i + 1])[0]
        _tile(ax, image, up, float(fc["alpha"]), fc["cmap"])
        parts = nt.regions(head["brain"], fraction * head["r_eq"])
        ax.contour(head["brain"], levels=[0.5], colors="white", linewidths=1.3)
        ax.contour(parts["head_interior"], levels=[0.5], colors="white", linewidths=0.9, linestyles="dotted")
        plane = ev.PLANE_NAMES[meta.at[i, "plane_code"]]
        share = nt.region_shares(up, parts)[f"energy__{nt.OUTSIDE}"]
        ax.set_title(
            f"#{_number(name)} {plane}\nP(tumor) {float(npz['p_tumor'][i]):.3f}, ring+bg {share:.2f}", fontsize=9.5
        )
    bottom.suptitle(
        f"B. {len(chosen)} random internal-test no-tumor images (seed {cfg['seed']}); target = A15 decision",
        fontsize=11,
        y=0.97,
    )
    bar = bottom.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=fc["cmap"]), cax=bottom.add_axes([0.94, 0.17, 0.01, 0.6])
    )
    bar.set_label("Grad-CAM value (0 to 1)")
    lines = [
        Line2D([], [], color="white", linewidth=1.5, label="head mask outline"),
        Line2D([], [], color="white", linewidth=1.2, linestyle="dotted", label="inner edge of the ring"),
    ]
    bottom.legend(
        handles=lines,
        loc="lower center",
        ncol=2,
        fontsize=10.5,
        facecolor="#555555",
        labelcolor="white",
        edgecolor="none",
    )
    fig.suptitle(
        "Where Grad-CAM (layer4, bf16) puts its weight on internal-test images. The head mask includes P2's unzeroed "
        "10 px margin and the scalp/skull.",
        fontsize=13,
        y=0.995,
    )
    fig.savefig(path, dpi=int(fc["dpi"]))
    plt.close(fig)
    return chosen


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/xai.yaml")
    cfg = load_config(repo_path(ap.parse_args(argv).config))
    scores = json.loads((METRICS / "p5_gradcam_eval.json").read_text())["metrics"]
    attention = json.loads((METRICS / "p5_notumor_attention.json").read_text())["metrics"]
    FIGURES.mkdir(parents=True, exist_ok=True)
    with ev.no_model():
        inputs = ev.load_inputs(cfg, "internal_test")
        print("overlay tiles", overlays(cfg, inputs, FIGURES / "p5_gradcam_overlays.png"))
        vs_baselines(cfg, scores, FIGURES / "p5_gradcam_vs_baselines.png")
        print("no-tumor tiles", notumor_figure(cfg, inputs, attention, FIGURES / "p5_notumor_attention.png"))


if __name__ == "__main__":
    main()
