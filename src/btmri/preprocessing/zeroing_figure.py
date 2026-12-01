"""P2.5b review figure: unzeroed | zeroed with the tumor contour, 12 random (1 per class x plane, seed 42) + the 4 largest zeroed fractions.

Images are drawn from the DEV set only (the internal-test is not displayed). Caption lives in docs/04_DATA_AUDIT.md §9.2.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from btmri.preprocessing.standardize import load_gray
from btmri.utils.metrics_io import repo_path

MASK = "#56B4E9"
PLANES, CLASSES = ("ax", "co", "sa"), ("gl", "me", "pi", "no")


def pick(meta: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, list[str]]:
    """1 random dev image per class x plane (12) + the 4 dev images with the largest zeroed fraction."""
    dev = meta[meta["role"] == "dev"]
    rng = np.random.default_rng(seed)
    rows, notes = [], []
    for c in CLASSES:
        for p in PLANES:
            g = dev[(dev["class_code"] == c) & (dev["plane_code"] == p)]
            if len(g):
                rows.append(g.iloc[int(rng.integers(len(g)))])
                notes.append("random")
    taken = {r["basename"] for r in rows}
    for _, r in dev[~dev["basename"].isin(taken)].nlargest(4, "zeroed_px_frac").iterrows():
        rows.append(r)
        notes.append("largest zeroed")
    return pd.DataFrame(rows).reset_index(drop=True), notes


def make_figure(meta: pd.DataFrame, cfg: dict) -> None:
    sel, notes = pick(meta, cfg["seed"])
    root = repo_path("")
    n, ncp = len(sel), 4
    nr = int(np.ceil(n / ncp))
    fig, axs = plt.subplots(nr, ncp * 2, figsize=(ncp * 3.4, nr * 1.9 + 0.8), squeeze=False)
    for i, r in enumerate(sel.itertuples()):
        a, b = axs[i // ncp, 2 * (i % ncp)], axs[i // ncp, 2 * (i % ncp) + 1]
        a.imshow(load_gray(root / r.processed_path), cmap="gray", vmin=0, vmax=255)
        b.imshow(load_gray(root / r.processed_z_path), cmap="gray", vmin=0, vmax=255)
        if isinstance(r.mask_path, str):
            m = load_gray(root / r.mask_path) > 127
            for ax in (a, b):
                ax.contour(m.astype(float), levels=[0.5], colors=MASK, linewidths=0.8)
        tail = r.basename.replace("brisc2025_", "").replace("_t1.jpg", "")
        a.set_title(f"{tail} {r.class_code}/{r.plane_code} ({notes[i]})", fontsize=5.5)
        b.set_title(f"zeroed: {100 * r.zeroed_px_frac:.0f}% of image", fontsize=5.5)
    for j in range(n, nr * ncp):
        for ax in axs[j // ncp, 2 * (j % ncp) : 2 * (j % ncp) + 2]:
            ax.axis("off")
    for ax in axs.ravel():
        ax.axis("off")
    d = cfg["standardize"]["zero_background"]["dilation_px"]
    fig.suptitle(
        f"P2.5b background zeroing (d = {d} px): processed image (left of each pair) vs zeroed image (right); blue = tumor mask contour",
        fontsize=9,
    )
    fig.legend(
        handles=[plt.Line2D([], [], color=MASK, label="tumor mask contour (unchanged, crops/masks)")],
        loc="lower center",
        ncol=1,
        fontsize=7,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(
        repo_path(cfg["standardize"]["figures_dir"]) / "p2_zeroing_review.png", dpi=cfg["standardize"]["fig_dpi"]
    )
    plt.close(fig)
