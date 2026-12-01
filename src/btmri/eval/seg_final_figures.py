"""P4.4 figures from the saved ``--final`` outputs (no model is run, nothing is chosen from what is seen).

``python -m btmri.eval.seg_final_figures``

* ``p4_qualitative.png``: best / median / worst Dice per tumor class on internal-test (picked by rank, not by eye);
* ``p4_dice_by_class_plane.png``: per-image Dice distributions by class x plane;
* ``p4_notumor_fp.png``: false-mask rate on no-tumor images for the four sets, and the internal-test false masks themselves.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

from btmri.data.datasets import MASK_THRESHOLD
from btmri.eval.seg_final import SETS, Paths, masks_path, predictions, rel
from btmri.eval.seg_metrics import TUMOR_CLASSES, remove_small_components
from btmri.eval.seg_predict import load_masks
from btmri.utils.metrics_io import repo_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SPLIT = "internal_test"
CLASS_NAMES = {"gl": "glioma", "me": "meningioma", "pi": "pituitary"}
PLANE_NAMES = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
PLANE_COLORS = {"ax": "#0072B2", "co": "#E69F00", "sa": "#009E73"}  # Okabe-Ito
GT_COLOR, PRED_COLOR = "#56B4E9", "#E69F00"
RANKS = ("best", "median", "worst")
SET_NAMES = {
    "internal_test": "internal-test\n(headline)",
    "official": "official\n(leakage-affected)",
    "clean_t1": "clean-t1",
    "clean_t2": "clean-t2",
}
MAX_FP_EXAMPLES = 4
DPI = 170


def pick_by_rank(df: pd.DataFrame, classes: tuple[str, ...] = TUMOR_CLASSES) -> dict[str, dict[str, str]]:
    """{class: {best, median, worst: image_id}} by primary (post-processed) Dice; ties broken by image id; median = lower middle."""
    out = {}
    for c in classes:
        s = df[df["is_tumor"] & (df["class_code"] == c)].sort_values(["pp_dice", "image_id"], kind="mergesort")
        if len(s):
            out[c] = {
                "best": s["image_id"].iloc[-1],
                "median": s["image_id"].iloc[(len(s) - 1) // 2],
                "worst": s["image_id"].iloc[0],
            }
    return out


def _images(names: list[str]) -> dict[str, tuple[np.ndarray, str | None]]:
    meta = pd.read_parquet(
        repo_path("data/processed/metadata.parquet"), columns=["basename", "processed_z_path", "mask_path"]
    )
    meta = meta[meta["basename"].isin(set(names))].set_index("basename")
    out = {}
    for n in names:
        img = cv2.imread(str(repo_path(meta.at[n, "processed_z_path"])), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(meta.at[n, "processed_z_path"])
        out[n] = (img, meta.at[n, "mask_path"])
    return out


def _gt(mask_path: str) -> np.ndarray:
    return cv2.imread(str(repo_path(mask_path)), cv2.IMREAD_GRAYSCALE) > MASK_THRESHOLD


def _outline(ax, mask: np.ndarray, color: str, style: str) -> None:
    if mask.any():
        ax.contour(
            np.pad(mask.astype(float), 1),
            levels=[0.5],
            colors=[color],
            linewidths=1.6,
            linestyles=style,
            extent=(-1.5, mask.shape[1] + 0.5, mask.shape[0] + 0.5, -1.5),
            origin="upper",
        )


def _short(name: str) -> str:
    return name.replace("brisc2025_", "").replace(".jpg", "")


def _save(fig, paths: Paths, name: str) -> str:
    paths.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.figures / name, dpi=DPI)
    plt.close(fig)
    return rel(paths.figures / name)


def qualitative(paths: Paths, df: pd.DataFrame) -> str:
    picks = pick_by_rank(df)
    min_area = int(df["min_area"].iloc[0])
    names = [picks[c][r] for c in picks for r in RANKS]
    images, masks = _images(names), load_masks(masks_path(paths, SPLIT))
    dice = df.set_index("image_id")
    fig, axes = plt.subplots(
        len(picks), len(RANKS), figsize=(11, 3.8 * len(picks) + 0.9), squeeze=False, layout="constrained"
    )
    for i, c in enumerate(picks):
        for j, r in enumerate(RANKS):
            name, ax = picks[c][r], axes[i][j]
            img, mask_path = images[name]
            pred = remove_small_components(masks[name], min_area)
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            _outline(ax, _gt(mask_path), GT_COLOR, "solid")
            _outline(ax, pred, PRED_COLOR, "dashed")
            none = "" if pred.any() else ", no mask predicted"
            ax.set_title(
                f"{CLASS_NAMES[c]}, {r}: Dice {dice.at[name, 'pp_dice']:.3f}{none}\n{_short(name)}", fontsize=9
            )
            ax.set_xlabel("x (px)", fontsize=8)
            ax.set_ylabel("y (px)", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.legend(
        handles=[
            Line2D([], [], color=GT_COLOR, lw=2, label="ground-truth outline"),
            Line2D([], [], color=PRED_COLOR, lw=2, ls="--", label=f"predicted outline (min_area {min_area} px)"),
        ],
        loc="outside lower center",
        ncol=2,
        fontsize=10,
    )
    fig.suptitle("U-Net on internal-test: best, median and worst Dice per tumor class")
    return _save(fig, paths, "p4_qualitative.png")


def dice_by_class_plane(paths: Paths, df: pd.DataFrame) -> str:
    t = df[df["is_tumor"]]
    rng = np.random.default_rng(42)  # horizontal jitter only
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for i, c in enumerate(TUMOR_CLASSES):
        for j, p in enumerate(PLANE_COLORS):
            v = t.loc[(t["class_code"] == c) & (t["plane"] == p), "pp_dice"].to_numpy(float)
            x = i + (j - 1) * 0.27
            if len(v):
                ax.boxplot(
                    v,
                    positions=[x],
                    widths=0.22,
                    showfliers=False,
                    medianprops={"color": "black", "lw": 1.8},
                    boxprops={"color": PLANE_COLORS[p]},
                    whiskerprops={"color": PLANE_COLORS[p]},
                    capprops={"color": PLANE_COLORS[p]},
                )
                ax.scatter(
                    x + rng.uniform(-0.08, 0.08, len(v)), v, s=7, color=PLANE_COLORS[p], alpha=0.35, linewidths=0
                )
            ax.text(x, 1.045, f"n={len(v)}", ha="center", fontsize=8)
    ax.set_xticks(range(len(TUMOR_CLASSES)), [CLASS_NAMES[c] for c in TUMOR_CLASSES])
    ax.set_xlim(-0.5, len(TUMOR_CLASSES) - 0.5)
    ax.set_ylim(-0.03, 1.09)
    ax.set_xlabel("tumor class")
    ax.set_ylabel("per-image Dice (0–1, foreground)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(
        handles=[Patch(color=PLANE_COLORS[p], label=PLANE_NAMES[p]) for p in PLANE_COLORS],
        title="plane",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )
    ax.set_title(
        f"internal-test: Dice by class and plane (n={len(t)} tumor images, min_area {int(df['min_area'].iloc[0])} px)"
    )
    fig.tight_layout()
    return _save(fig, paths, "p4_dice_by_class_plane.png")


def notumor_fp(paths: Paths, df: pd.DataFrame) -> str:
    evals = {s: json.loads((paths.metrics / f"p4_seg_eval_{s}.json").read_text())["metrics"] for s in SETS}
    min_area = evals[SPLIT]["min_area"]
    fp = df[~df["is_tumor"] & df["pp_is_fp"].astype(bool)].sort_values(
        ["pp_pred_area", "image_id"], ascending=[False, True]
    )
    shown = fp["image_id"].tolist()[:MAX_FP_EXAMPLES]
    fig = plt.figure(figsize=(13, 5.4))
    grid = fig.add_gridspec(2, 4, width_ratios=[1.5, 1.5, 1, 1])
    ax = fig.add_subplot(grid[:, :2])
    top = 0.0
    for k, (row, label, color) in enumerate(
        (
            ("primary", f"min_area {min_area} px (primary)", "#0072B2"),
            ("min_area_0", "min_area 0 (secondary)", "#D55E00"),
        )
    ):
        for i, s in enumerate(SETS):
            r = evals[s]["rows"][row]
            h, ci = r["no_tumor"]["overall"], r["ci95"]["no_tumor"]["overall"]["fp_rate"]
            rate, lo, hi = 100 * h["fp_rate"], 100 * ci["lo"], 100 * ci["hi"]
            x = i + (k - 0.5) * 0.36
            ax.bar(x, rate, width=0.34, color=color, label=label if i == 0 else None)
            ax.errorbar(x, rate, yerr=[[max(rate - lo, 0)], [max(hi - rate, 0)]], color="black", capsize=3, lw=1)
            ax.text(x, hi + 0.15, f"{h['n_fp']}/{h['n']}", ha="center", va="bottom", fontsize=8)
            top = max(top, hi)
    ax.set_xticks(range(len(SETS)), [SET_NAMES[s] for s in SETS], fontsize=9)
    ax.set_ylim(0, max(top * 1.25, 1.0) + 0.5)
    ax.set_ylabel("no-tumor images with a predicted mask (%), 95% CI")
    ax.set_xlabel("test set")
    ax.set_title("False-mask rate on no-tumor images (k/n above bars)", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    cells = [grid[0, 2], grid[0, 3], grid[1, 2], grid[1, 3]]
    if not shown:
        box = fig.add_subplot(grid[:, 2:])
        box.axis("off")
        box.text(
            0.5,
            0.5,
            f"no false-positive mask on internal-test\nat min_area {min_area} px",
            ha="center",
            va="center",
            fontsize=12,
        )
    else:
        images, masks = _images(shown), load_masks(masks_path(paths, SPLIT))
        area = df.set_index("image_id")["pp_pred_area"]
        for cell, name in zip(cells, shown):
            a = fig.add_subplot(cell)
            a.imshow(images[name][0], cmap="gray", vmin=0, vmax=255)
            _outline(a, remove_small_components(masks[name], min_area), PRED_COLOR, "solid")
            a.set_title(f"{_short(name)}\nfalse mask {int(area[name])} px (outline)", fontsize=8)
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle(
        f"No-tumor images: false masks (examples: internal-test, {len(shown)} of {len(fp)} false positives, largest first)"
    )
    fig.tight_layout()
    return _save(fig, paths, "p4_notumor_fp.png")


def make_figures(paths: Paths = Paths()) -> list[str]:
    df = predictions(paths, SPLIT)
    return [qualitative(paths, df), dice_by_class_plane(paths, df), notumor_fp(paths, df)]


def main() -> None:
    for f in make_figures():
        print("->", f)


if __name__ == "__main__":
    main()
