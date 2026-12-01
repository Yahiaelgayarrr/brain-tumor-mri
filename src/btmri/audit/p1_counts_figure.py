"""Figure: observed (release filename codes) vs paper class x plane counts. Reads p1_dataset_summary.json only.
``python -m btmri.audit.p1_counts_figure`` -> reports/figures/p1_counts_vs_paper.png
Caption: grouped bars per class x plane; blue = paper (arXiv 2506.14318v5), orange = this release; numbers above = observed - paper.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from btmri.utils.metrics_io import load_config, repo_path

PAPER, OBS = "#0072B2", "#E69F00"  # Okabe-Ito blue / orange (colour-blind safe)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    rec = json.loads((repo_path(cfg["paths"]["metrics_dir"]) / "p1_dataset_summary.json").read_text())
    cells = rec["metrics"]["counts_vs_paper"]["class_plane"]["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=False)
    for ax, split in zip(axes, ("train", "test")):
        sub = [c for c in cells if c["split"] == split]
        x = np.arange(len(sub))
        ax.bar(x - 0.2, [c["expected"] for c in sub], 0.4, color=PAPER, label="Paper (arXiv 2506.14318v5)")
        ax.bar(x + 0.2, [c["observed"] for c in sub], 0.4, color=OBS, label="Release (filename plane codes)")
        for xi, c in zip(x, sub):
            if c["diff"]:
                ax.text(
                    xi,
                    max(c["observed"], c["expected"]) * 1.02,
                    f"{c['diff']:+d}",
                    ha="center",
                    fontsize=9,
                    fontweight="bold",
                )
        ax.set_xticks(x, [f"{c['class']}\n{c['plane']}" for c in sub], fontsize=8)
        ax.set_title(f"{split.capitalize()} split: images per class × plane")
        ax.set_xlabel("class (gl/me/pi/no) and plane (ax/co/sa)")
        ax.set_ylabel("number of images")
        ax.set_ylim(0, max(max(c["observed"], c["expected"]) for c in sub) * 1.22)  # headroom for legend + labels
        ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.suptitle("BRISC 2025: class × plane counts, release vs paper (numbers = observed − paper)")
    fig.tight_layout()
    out = repo_path("reports/figures/p1_counts_vs_paper.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    main()
