"""P1.5 step 1: visualizations #1-#5 and #10 of rubric Step 5 (the other four were made in P1.3/P1.4).

``python -m btmri.audit.visualize`` writes six figures to reports/figures/ (p1_hist_kde_features, p1_scatter_size_brightness,
p1_corr_heatmap, p1_pairplot_by_class, p1_class_balance_bars, p1_mask_centroid_heatmap) and
reports/metrics/p1_visualizations.json (run P1-AUD-017: sample sizes, correlation matrix, centroid grid counts).

Why: these figures describe the metadata features (D-003) so a reader can SEE the class-dependent file properties (RF-1) before
any model exists. Everything is description: train is used for the distribution/correlation figures, train + test are
shown (never fitted) where the figure says so. The class -> colour map is FIXED (Okabe-Ito, shared with the outlier figures).
"""

from __future__ import annotations

import argparse

import matplotlib
import matplotlib.colors

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from btmri.audit.balance import PLANES
from btmri.audit.outliers import CLASS_COLORS, CLASSES, TUMOR_CLASSES
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P1-AUD-017"
SEED, PAIRPLOT_N = 42, 1500
SPLIT_MARKERS = {"train": "o", "test": "^"}
CORR_FEATURES = [
    "width",
    "height",
    "aspect",
    "file_bytes",
    "int_mean",
    "int_std",
    "int_p1",
    "int_p99",
    "near_black_frac",
    "brain_frac",
    "jpeg_qt_luma_mean",
    "n_channels",
]
CENTROID_BINS = 20


# ----------------------------------------------------------------------------------------------- helpers (unit-tested where pure)
def stratified_sample(df: pd.DataFrame, n: int, strata: list[str], seed: int = SEED) -> pd.DataFrame:
    """Proportional stratified sample of exactly ``n`` rows (largest-remainder rounding), >= 1 row per non-empty stratum.

    Why proportional: the pairplot should look like the data, but with tiny strata (test no-tumor) a plain random sample could
    drop one; the >= 1 floor guarantees every split x class is visible.
    """
    sizes = df.groupby(strata).size()
    assert n >= len(sizes) and n <= len(df)
    quota = sizes * n / len(df)
    take = np.maximum(np.floor(quota).astype(int), 1)
    rem = (quota - np.floor(quota)).sort_values(ascending=False)
    i = 0
    while take.sum() < n:
        take[rem.index[i % len(rem)]] += 1
        i += 1
    while take.sum() > n:  # only if the floor-of-1 over-allocated
        big = (take - 1).idxmax()
        take[big] -= 1
    parts = [g.sample(n=int(take[k]), random_state=seed) for k, g in df.groupby(strata)]
    return pd.concat(parts).sort_index()


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Derived columns used by the figures (no fitted quantity)."""
    return df.assign(
        area_px=df["width"] * df["height"],
        log10_file_bytes=np.log10(df["file_bytes"]),
        is_no_tumor=df["class_code"].eq("no").astype(int),
        is_grayscale_stored=df["pil_mode"].eq("L").astype(int),
    )


def savefig(fig, out) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- figures
def fig_hist_kde(df: pd.DataFrame, out) -> None:
    """#1 histogram + KDE per class (train), 2x3 panels."""
    tr = df[df["split"] == "train"]
    feats = [
        ("int_mean", "mean intensity (0-255 grey level)"),
        ("int_std", "intensity std (grey levels)"),
        ("brain_frac", "brain area fraction (share of image)"),
        ("log10_file_bytes", "log10(file size in bytes)"),
        ("aspect", "aspect ratio (width / height)"),
        ("near_black_frac", "near-black pixel fraction (share of image)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, (f, lab) in zip(axes.ravel(), feats):
        for c in CLASSES:
            v = tr.loc[tr["class_code"] == c, f].to_numpy(float)
            sns.histplot(
                v,
                ax=ax,
                stat="density",
                bins=40,
                element="step",
                fill=True,
                alpha=0.18,
                color=CLASS_COLORS[c],
                linewidth=1.2,
                label=f"{c} (n={len(v)})",
                kde=bool(np.std(v) > 0),
                line_kws={"linewidth": 2},
            )
        ax.set_xlabel(lab)
        ax.set_ylabel("density")
        ax.set_title(f)
    axes[0, 0].legend(title="class (train)", fontsize=9)
    fig.suptitle(
        "Feature distributions per class (TRAIN, histogram + KDE); aspect is a spike at 1.0 (KDE smooths it)",
        fontsize=13,
    )
    fig.tight_layout()
    savefig(fig, out)


def fig_scatter(df: pd.DataFrame, out) -> None:
    """#2 image area (log) vs mean intensity, colour = class, marker = split; the 512x512 band is annotated."""
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for sp, mk, a, s in (("train", "o", 0.35, 14), ("test", "^", 0.7, 24)):
        for c in CLASSES:
            m = (df["split"] == sp) & (df["class_code"] == c)
            ax.scatter(
                df.loc[m, "area_px"],
                df.loc[m, "int_mean"],
                s=s,
                marker=mk,
                alpha=a,
                color=CLASS_COLORS[c],
                edgecolors="none",
                label=f"{c} {sp}",
            )
    ax.set_xscale("log")
    ax.axvline(512 * 512, color="black", ls="--", lw=1)
    ax.annotate(
        "512×512 images form a vertical band\n(262,144 px; the dominant size)",
        xy=(512 * 512, ax.get_ylim()[1] * 0.92),
        xytext=(512 * 512 * 1.35, ax.get_ylim()[1] * 0.92),
        fontsize=10,
        arrowprops={"arrowstyle": "->"},
        va="center",
    )
    ax.set_xlabel("image area (width × height, pixels, log scale)")
    ax.set_ylabel("mean intensity (0-255 grey level)")
    ax.set_title("Image size vs brightness by class (train ○, test △)")
    ax.legend(ncol=2, fontsize=8, title="class, split")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    savefig(fig, out)


def corr_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation on TRAIN rows among the file/intensity features plus two label-related indicator columns.

    Spearman (rank) because the features are skewed and sizes are discrete. Constant columns give NaN (shown as '–').
    """
    tr = df[df["split"] == "train"]
    return tr[CORR_FEATURES + ["is_no_tumor", "is_grayscale_stored"]].corr(method="spearman")


def fig_corr(corr: pd.DataFrame, out) -> None:
    """#3 annotated Spearman heatmap (diverging, colour-blind-safe)."""
    fig, ax = plt.subplots(figsize=(13, 10.5))
    sns.heatmap(
        corr,
        ax=ax,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 8},
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.4,
        cbar_kws={"label": "Spearman correlation ρ (unitless)"},
    )
    ax.axhline(len(CORR_FEATURES), color="black", lw=2)
    ax.axvline(len(CORR_FEATURES), color="black", lw=2)
    ax.set_xlabel("feature (train images)")
    ax.set_ylabel("feature / indicator (train images)")
    ax.set_title(
        "Spearman correlation (TRAIN), 12 features + 2 indicators\nindicator rows (below the line) show file-property ↔ label association (RF-1)",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, out)


def fig_pairplot(sample: pd.DataFrame, out) -> None:
    """#4 pairplot on the stratified sample, hue = class (fixed colours)."""
    feats = ["aspect", "log10_file_bytes", "int_mean", "int_std", "brain_frac"]
    d = sample[feats + ["class_code"]].copy()
    d["class"] = d["class_code"]
    g = sns.pairplot(
        d[feats + ["class"]],
        hue="class",
        hue_order=list(CLASSES),
        palette=CLASS_COLORS,
        diag_kind="kde",
        corner=False,
        plot_kws={"s": 12, "alpha": 0.5, "linewidth": 0},
        diag_kws={"common_norm": False, "warn_singular": False},
        height=2.4,
    )
    g.figure.suptitle(
        f"Pairplot of 5 features by class (stratified sample of {len(sample):,} images, split × class, seed {SEED}; train + test)",
        y=1.01,
        fontsize=13,
    )
    for ax in g.axes.ravel():
        if ax is not None and ax.get_xlabel() == "log10_file_bytes":
            ax.set_xlabel("log10(file bytes)")
    g.figure.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(g.figure)


def fig_class_balance(df: pd.DataFrame, out) -> None:
    """#5 class balance bars: class x split (counts, %), binary x split, class x plane (train, test); 70% reference on share panels."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    sps = ("train", "test")
    n = {sp: int((df["split"] == sp).sum()) for sp in sps}
    cnt = {sp: [int(((df["split"] == sp) & (df["class_code"] == c)).sum()) for c in CLASSES] for sp in sps}
    x = np.arange(len(CLASSES))
    # (a) counts
    ax = axes[0, 0]
    for k, sp in enumerate(sps):
        bars = ax.bar(
            x + (k - 0.5) * 0.38,
            cnt[sp],
            0.38,
            color=[CLASS_COLORS[c] for c in CLASSES],
            hatch="" if sp == "train" else "//",
            edgecolor="black",
        )
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(x, CLASSES)
    ax.set_xlabel("class (solid = train, hatched = test)")
    ax.set_ylabel("images (count)")
    ax.set_title("Class × split: counts")
    # (b) shares + 70% line
    ax = axes[0, 1]
    for k, sp in enumerate(sps):
        sh = [100 * v / n[sp] for v in cnt[sp]]
        bars = ax.bar(
            x + (k - 0.5) * 0.38,
            sh,
            0.38,
            color=[CLASS_COLORS[c] for c in CLASSES],
            hatch="" if sp == "train" else "//",
            edgecolor="black",
        )
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8)
    ax.axhline(70, color="black", ls="--")
    ax.text(len(CLASSES) - 0.5, 71.5, "70% rule", ha="right", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xticks(x, CLASSES)
    ax.set_xlabel("class (solid = train, hatched = test)")
    ax.set_ylabel("share of split (%)")
    ax.set_title("Class × split: shares (4-class → balanced)")
    # (c) binary
    ax = axes[0, 2]
    bx = np.arange(2)
    for k, sp in enumerate(sps):
        tum = sum(cnt[sp][:3])
        no = cnt[sp][3]
        sh = [100 * tum / n[sp], 100 * no / n[sp]]
        bars = ax.bar(
            bx + (k - 0.5) * 0.38,
            sh,
            0.38,
            color=["#555555", CLASS_COLORS["no"]],
            hatch="" if sp == "train" else "//",
            edgecolor="black",
        )
        ax.bar_label(bars, labels=[f"{sh[0]:.1f}%\n(n={tum})", f"{sh[1]:.1f}%\n(n={no})"], fontsize=8)
    ax.axhline(70, color="black", ls="--")
    ax.text(1.45, 71.5, "70% rule", ha="right", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_xticks(bx, ["tumor (gl+me+pi)", "no tumor"])
    ax.set_xlabel("binary label (solid = train, hatched = test)")
    ax.set_ylabel("share of split (%)")
    ax.set_title("Binary tumor / no-tumor × split (→ imbalanced)")
    # (d,e) class x plane
    for ax, sp in ((axes[1, 0], "train"), (axes[1, 1], "test")):
        px = np.arange(len(PLANES))
        for k, c in enumerate(CLASSES):
            v = [int(((df["split"] == sp) & (df["class_code"] == c) & (df["plane_code"] == p)).sum()) for p in PLANES]
            bars = ax.bar(px + (k - 1.5) * 0.2, v, 0.2, color=CLASS_COLORS[c], edgecolor="black", label=c)
            ax.bar_label(bars, fontsize=7)
        ax.set_xticks(px, PLANES)
        ax.set_xlabel("plane (ax = axial, co = coronal, sa = sagittal)")
        ax.set_ylabel("images (count)")
        ax.set_title(f"Class × plane ({sp})")
        ax.legend(title="class", fontsize=8)
    # (f) plane share by split
    ax = axes[1, 2]
    px = np.arange(len(PLANES))
    for k, sp in enumerate(sps):
        sh = [100 * int(((df["split"] == sp) & (df["plane_code"] == p)).sum()) / n[sp] for p in PLANES]
        bars = ax.bar(
            px + (k - 0.5) * 0.38, sh, 0.38, color="#888888", hatch="" if sp == "train" else "//", edgecolor="black"
        )
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8)
    ax.axhline(70, color="black", ls="--")
    ax.text(2.45, 71.5, "70% rule", ha="right", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xticks(px, PLANES)
    ax.set_xlabel("plane (solid = train, hatched = test)")
    ax.set_ylabel("share of split (%)")
    ax.set_title("Plane × split: shares (balanced)")
    fig.suptitle(
        "Class, binary and plane balance of the released BRISC classification set (filename labels; colours = fixed class map)",
        fontsize=13,
    )
    fig.tight_layout()
    savefig(fig, out)


def centroid_grid(df: pd.DataFrame) -> dict:
    """2-D histograms (counts) of the normalized mask centroid per tumor class x plane, train + test pooled, image frame."""
    edges = np.linspace(0, 1, CENTROID_BINS + 1)
    out = {}
    for c in TUMOR_CLASSES:
        for p in PLANES:
            s = df[(df["class_code"] == c) & (df["plane_code"] == p)]
            h, _, _ = np.histogram2d(
                s["mask_centroid_y_norm"], s["mask_centroid_x_norm"], bins=[edges, edges]
            )  # rows = y (down), cols = x (right)
            assert int(h.sum()) == len(s), "centroids outside [0, 1]"
            out[(c, p)] = (h, len(s))
    return out


def fig_centroid(df: pd.DataFrame, out) -> dict:
    """#10 3x3 centroid heatmap (class x plane), shared colour scale, x right / y down (image frame, not brain frame)."""
    grid = centroid_grid(df)
    vmax = max(h.max() for h, _ in grid.values())
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 12.5), sharex=True, sharey=True)
    for i, c in enumerate(TUMOR_CLASSES):
        for j, p in enumerate(PLANES):
            h, n = grid[(c, p)]
            ax = axes[i, j]
            im = ax.imshow(
                h,
                origin="upper",
                extent=(0, 1, 1, 0),
                cmap="viridis",
                norm=matplotlib.colors.PowerNorm(gamma=0.5, vmin=0, vmax=vmax),
                aspect="equal",
            )
            ax.set_title(f"{c} / {p}  (n={n})", fontsize=11)
            if i == 2:
                ax.set_xlabel("centroid x (fraction of width, → right)")
            if j == 0:
                ax.set_ylabel("centroid y (fraction of height, ↓ down)")
    fig.colorbar(
        im,
        ax=axes,
        shrink=0.8,
        label=f"tumors per {CENTROID_BINS}×{CENTROID_BINS} bin (count; shared scale, square-root colour axis)",
    )
    fig.suptitle(
        "Tumor mask centroid per class × plane (train + test pooled)\nimage frame, not brain frame: position is only comparable within a plane",
        fontsize=12,
    )
    savefig(fig, out)
    return {f"{c}/{p}": {"n": n, "max_bin_count": int(h.max())} for (c, p), (h, n) in grid.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    df = add_derived(pd.read_parquet(repo_path(cfg["metadata"]["parquet"])).reset_index(drop=True))
    fdir = repo_path("reports/figures")
    assert set(CLASS_COLORS) == set(CLASSES)

    fig_hist_kde(df, fdir / "p1_hist_kde_features.png")
    fig_scatter(df, fdir / "p1_scatter_size_brightness.png")
    corr = corr_matrix(df)
    fig_corr(corr, fdir / "p1_corr_heatmap.png")
    sample = stratified_sample(df, PAIRPLOT_N, ["split", "class_code"], SEED)
    assert len(sample) == PAIRPLOT_N and sample.groupby(["split", "class_code"]).size().shape[0] == 8
    fig_pairplot(sample, fdir / "p1_pairplot_by_class.png")
    fig_class_balance(df, fdir / "p1_class_balance_bars.png")
    cent = fig_centroid(df[df["class_code"] != "no"], fdir / "p1_mask_centroid_heatmap.png")

    metrics = {
        "colour_map": CLASS_COLORS,
        "correlation": {
            "method": "spearman",
            "population": "train",
            "features": list(corr.columns),
            "matrix": corr.round(6).to_dict(),
            "constant_columns_nan": [c for c in corr.columns if corr[c].isna().all()],
            "indicator_definitions": {"is_no_tumor": "class_code == 'no'", "is_grayscale_stored": "pil_mode == 'L'"},
        },
        "pairplot_sample": {
            "n": len(sample),
            "seed": SEED,
            "strata": "split x class_code (proportional, largest remainder, >= 1 each)",
            "n_per_stratum": {
                f"{k[0]}/{k[1]}": int(v) for k, v in sample.groupby(["split", "class_code"]).size().items()
            },
        },
        "centroid_grid": {"bins": CENTROID_BINS, "frame": "image frame, not brain frame", "panels": cent},
        "figures": {
            "hist_kde": "train only",
            "scatter": "train + test",
            "corr": "train only",
            "pairplot": "train + test sample",
            "class_balance": "train + test counts",
            "centroid": "train + test pooled (description only)",
        },
    }
    arts = [
        f"reports/figures/{n}.png"
        for n in (
            "p1_hist_kde_features",
            "p1_scatter_size_brightness",
            "p1_corr_heatmap",
            "p1_pairplot_by_class",
            "p1_class_balance_bars",
            "p1_mask_centroid_heatmap",
        )
    ]
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p1_visualizations.json",
        run_id=RUN_ID,
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        artifacts=arts,
    )
    print("pairplot strata:", metrics["pairplot_sample"]["n_per_stratum"])
    print("indicator correlations:\n", corr.loc[["is_no_tumor", "is_grayscale_stored"]].round(2).T.to_string())


if __name__ == "__main__":
    main()
