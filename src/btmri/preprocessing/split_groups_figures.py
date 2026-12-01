"""P2.3 figures for the split-grouping and tier-2 decisions (reports/figures/p2_*.png, 150 dpi, colour-blind-safe Okabe-Ito palette).

Review grids use RANDOM pairs (seed 42), not boundary-picked ones, so the visual verdict is not biased toward easy cases.
Every pair carries a label (B<band>-<k> / T<band>-<k>) so the Sub-Director can write a verdict per label (as in P1.3b).
"""

from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from btmri.utils.metrics_io import repo_path  # noqa: E402

BLUE, ORANGE, GREEN, RED, SKY, PURPLE, GREY = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#56B4E9",
    "#CC79A7",
    "#555555",
)
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


# ------------------------------------------------------------------------------------------------ pair sampling
def _entry(ctx, a: int, b: int, label: str, **extra) -> dict:
    m = ctx.meta

    def f(i):
        return {
            "idx": int(i),
            "basename": m["basename"].iat[i],
            "class": m["class_code"].iat[i],
            "plane": m["plane_code"].iat[i],
            "file_index": int(m["index"].iat[i]),
            "processed_path": m["processed_path"].iat[i],
        }

    return {"label": label, "a": f(a), "b": f(b), **extra}


def _lookup(ctx, a: int, b: int) -> tuple[float | None, float | None]:
    """(raw NCC, cropped NCC) of a pair from the merged table; None when below the stored 0.90."""
    pr = ctx.pairs
    hit = pr[(pr["idx_a"] == min(a, b)) & (pr["idx_b"] == max(a, b))]
    if hit.empty:
        return None, None
    r = hit.iloc[0]
    return (None if pd.isna(r["ncc_raw"]) else float(r["ncc_raw"])), (
        None if pd.isna(r["ncc_crop"]) else float(r["ncc_crop"])
    )


def sample_pairs(ctx, cfg: dict, mats: dict, seed: int = 42) -> dict:
    """Random pool-pool pairs per NCC band (not already >= 0.98) and random tier-2-ADDED pairs per cosine band (no NCC >= 0.93 link)."""
    g = cfg["groups"]
    k = g["review_pairs_per_band"]
    pr = ctx.pairs
    a, b = pr["idx_a"].to_numpy(), pr["idx_b"].to_numpy()
    pp = ctx.pool[a] & ctx.pool[b]
    out = {"split": [], "tier2": [], "seed": seed}
    for lo, hi in g["split_ncc_bands"]:
        m = np.flatnonzero(
            pp
            & (pr["ncc_max"] >= lo).to_numpy()
            & (pr["ncc_max"] < hi).to_numpy()
            & (pr["ncc_max"] < g["tier1_threshold"]).to_numpy()
        )
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(m, size=min(k, len(m)), replace=False)) if len(m) else []
        for n, i in enumerate(pick, 1):
            r = pr.iloc[int(i)]
            both = r["ncc_raw"] >= g["split_ncc_sweep"][0] and r["ncc_crop"] >= g["split_ncc_sweep"][0]
            src = "both" if both else ("raw" if r["ncc_raw"] >= g["split_ncc_sweep"][0] else "crop")
            out["split"].append(
                _entry(
                    ctx,
                    int(r["idx_a"]),
                    int(r["idx_b"]),
                    f"B{round(lo * 100)}-{n}",
                    band=[lo, hi],
                    ncc=float(r["ncc_max"]),
                    ncc_raw=None if pd.isna(r["ncc_raw"]) else float(r["ncc_raw"]),
                    ncc_crop=None if pd.isna(r["ncc_crop"]) else float(r["ncc_crop"]),
                    source=src,
                    cross_class=bool(r["cross_class"]),
                    cross_plane=bool(r["cross_plane"]),
                )
            )
    tr = mats["train_pos"]
    G, Graw = mats["centered"], mats["raw"]
    pool_tr = torch.from_numpy(ctx.pool[tr]).to(G.device)
    pp_t = torch.triu(pool_tr[:, None] & pool_tr[None, :], diagonal=1)
    linked = set(
        (
            pr.loc[(pr["ncc_max"] >= g["split_ncc_sweep"][0]), "idx_a"].to_numpy() * 6000
            + pr.loc[(pr["ncc_max"] >= g["split_ncc_sweep"][0]), "idx_b"].to_numpy()
        ).tolist()
    )
    for lo, hi in g["tier2_bands"]:
        ii, jj = torch.nonzero(pp_t & (G >= lo) & (G < hi), as_tuple=True)
        ia, ib = tr[ii.cpu().numpy()], tr[jj.cpu().numpy()]
        free = ~np.isin(ia * 6000 + ib, np.fromiter(linked, dtype=np.int64))
        ia, ib, ii, jj = ia[free], ib[free], ii.cpu().numpy()[free], jj.cpu().numpy()[free]
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(len(ia), size=min(k, len(ia)), replace=False)) if len(ia) else []
        for n, p in enumerate(pick, 1):
            x, y = int(ia[p]), int(ib[p])
            out["tier2"].append(
                _entry(
                    ctx,
                    x,
                    y,
                    f"T{round(lo * 100)}-{n}",
                    band=[lo, hi],
                    cosine_centered=float(G[ii[p], jj[p]]),
                    cosine_raw=float(Graw[ii[p], jj[p]]),
                    cross_class=bool(ctx.cls[x] != ctx.cls[y]),
                    cross_plane=bool(ctx.plane[x] != ctx.plane[y]),
                )
            )
        out.setdefault("tier2_band_sizes", []).append({"band": [lo, hi], "n_added_pairs_available": int(len(ia))})
    return out


# ------------------------------------------------------------------------------------------------ drawing
def _img(path: str) -> np.ndarray:
    g = cv2.imread(str(repo_path(path)), cv2.IMREAD_GRAYSCALE)
    return g if g.shape == (256, 256) else cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA)


def _pair_axes(ax, e: dict, title: str) -> None:
    """Two processed images side by side with a thin white gap; label, class/plane of both images underneath."""
    A, B = _img(e["a"]["processed_path"]), _img(e["b"]["processed_path"])
    ax.imshow(np.hstack([A, np.full((256, 8), 255, np.uint8), B]), cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title, fontsize=10.5, color=RED if e["cross_class"] else "black", pad=3)
    a, b = e["a"], e["b"]
    ax.set_xlabel(
        f"A {a['class']}-{a['plane']} #{a['file_index']}   |   B {b['class']}-{b['plane']} #{b['file_index']}",
        fontsize=10,
        labelpad=2,
    )


def pairs_figure(
    entries: list[dict], bands: list, prefix_title: str, path, fmt, per_row: int, dpi: int, suptitle: str, note: str
) -> None:
    fig, axes = plt.subplots(len(bands), per_row, figsize=(4.0 * per_row, 3.1 * len(bands) + 1.2), squeeze=False)
    for r, band in enumerate(bands):
        es = [e for e in entries if e["band"] == list(band)]
        for c in range(per_row):
            ax = axes[r][c]
            if c < len(es):
                _pair_axes(ax, es[c], fmt(es[c]))
            else:
                ax.axis("off")
        axes[r][0].set_ylabel(prefix_title(band), fontsize=12, fontweight="bold")
    fig.suptitle(suptitle, fontsize=15, fontweight="bold", y=0.995)
    fig.text(0.5, 0.003, note, ha="center", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.015, 1, 0.975))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ the four figures
def fig_split_sweep(
    sweep: list[dict], bands: list[dict], base: dict, limit: int, t_final: float, path, dpi: int
) -> None:
    ts = [r["threshold"] for r in sweep]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    for key, col, lab, mk in (
        ("train_only", BLUE, "official-train graph (split_group)", "o"),
        ("all_6000", ORANGE, "all-6,000 graph (split_group_all)", "s"),
    ):
        ax[0].plot(ts, [r[key]["largest_group_images"] for r in sweep], marker=mk, color=col, lw=2, label=lab)
        ax[1].plot(
            ts, [r[key]["pool_pct_in_non_singleton_groups"] for r in sweep], marker=mk, color=col, lw=2, label=lab
        )
    ax[0].axhline(limit, color=RED, ls="--", lw=1.8, label=f"2% limit = {limit} images")
    for a in ax[:2]:
        a.axvline(t_final, color=GREEN, ls="-.", lw=2.2, label=f"chosen NCC = {t_final}")
    ax[0].set_title("(a) Largest group vs NCC threshold")
    ax[0].set_ylabel("images in the largest group")
    ax[0].legend(loc="center right")
    ax[1].set_title("(b) Pool images in non-singleton groups")
    ax[1].set_ylabel("% of the 4,956 pool images")
    ax[1].legend(loc="lower right")
    for a in ax[:2]:
        a.set_xlabel("split-grouping NCC threshold (raw OR cropped)")
        a.set_xticks(ts)
        a.invert_xaxis()
    labs = [f"{b['band'][0]:.2f}-{b['band'][1]:.2f}" for b in bands]
    x = np.arange(len(bands))
    cc = [b["cross_class_share"] if b["cross_class_share"] is not None else np.nan for b in bands]
    ax[2].bar(x, [100 * v for v in cc], color=BLUE, width=0.6, label="pairs in the NCC band (pool-pool)")
    ax[2].axhline(
        100 * base["cross_class_share"],
        color=RED,
        ls="--",
        lw=1.8,
        label=f"random pairs ({base['n_pairs']:,}): {100 * base['cross_class_share']:.0f}%",
    )
    for xi, b, v in zip(x, bands, cc):
        ax[2].text(
            xi, (0 if np.isnan(v) else 100 * v) + 1.5, f"{100 * v:.1f}%\nn={b['n_pairs']}", ha="center", fontsize=9.5
        )
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(labs)
    ax[2].set_ylim(0, 100)
    ax[2].set_xlabel("NCC band (max of raw, cropped; pairs below 0.98)")
    ax[2].set_ylabel("share of pairs with different tumor class (%)")
    ax[2].set_title("(c) Cross-class share per band vs random")
    ax[2].legend(loc="upper left", fontsize=9)
    fig.suptitle(
        f"P2.3b split-grouping sweep (final choice NCC = {t_final}): lower threshold = larger groups; true same-subject links are rarely cross-class",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def fig_tier2_sweep(sw: dict, limit: int, final: dict, path, dpi: int) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.4))
    st = {"centered": ("-", "o"), "raw": ("--", "s")}
    for mode, (ls, mk) in st.items():
        rows = sw["rows"][mode]
        cs = [r["cosine"] for r in rows]
        ax[0].plot(
            cs,
            [r["tier2_alone"]["largest_group_pool_images"] for r in rows],
            ls=ls,
            marker=mk,
            color=ORANGE,
            lw=2,
            label=f"tier-2 alone ({mode})",
        )
        ax[0].plot(
            cs,
            [r["combined_with_ncc"]["largest_group_pool_images"] for r in rows],
            ls=ls,
            marker=mk,
            color=BLUE,
            lw=2,
            label=f"NCC {sw['split_ncc_threshold']} ∪ tier-2 ({mode})",
        )
        v = [100 * r["added_cross_class_share"] if r["added_cross_class_share"] is not None else np.nan for r in rows]
        ax[1].plot(
            cs,
            v,
            ls=ls,
            marker=mk,
            color=GREEN if mode == "centered" else PURPLE,
            lw=2,
            label=f"tier-2-added pairs ({mode})",
        )
    ax[0].axhline(limit, color=RED, ls=":", lw=2, label=f"2% limit = {limit}")
    if final["tier2_included"]:
        for a in ax:
            a.axvline(
                final["tier2_cosine"],
                color=GREEN,
                ls="-.",
                lw=2.2,
                label=f"chosen centered cosine = {final['tier2_cosine']}",
            )
    ax[0].set_yscale("log")
    ax[0].set_xlabel("cosine threshold")
    ax[0].set_ylabel("images in the largest group (log scale)")
    ax[0].set_title("(a) Chaining: largest group vs cosine")
    ax[0].legend(fontsize=8.5, loc="upper right")
    ax[1].axhline(
        100 * sw["baseline_random_pairs"]["cross_class_share"],
        color=RED,
        ls=":",
        lw=2,
        label=f"random pairs: {100 * sw['baseline_random_pairs']['cross_class_share']:.0f}%",
    )
    ax[1].set_xlabel("cosine threshold")
    ax[1].set_ylabel("cross-class share of added pairs (%)")
    ax[1].set_ylim(0, 100)
    ax[1].set_title("(b) Pairs tier-2 adds beyond NCC ≥ 0.93: cross-class share")
    ax[1].legend(fontsize=9, loc="center right")
    for a in ax:
        a.invert_xaxis()
    fig.suptitle(
        "P2.3b tier-2 sweep (ResNet50 a1_in1k, GAP, official-train pool): centered vs raw cosine; final choice marked",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def make_all(
    ctx, cfg: dict, review: dict, sweep: list[dict], bands: list[dict], base: dict, sweep_t2: dict, final: dict
) -> None:
    g = cfg["groups"]
    out = repo_path(cfg["paths"]["figures_dir"])
    dpi, limit = g["fig_dpi"], g["limit_expected"]
    fig_split_sweep(sweep, bands, base, limit, g["split_ncc_threshold"], out / "p2_split_threshold_sweep.png", dpi)
    fig_tier2_sweep(sweep_t2, limit, final, out / "p2_tier2_sweep.png", dpi)

    def fmt_b(e):
        return f"{e['label']}  NCC {e['ncc']:.3f}  src {e['source']}" + ("  CROSS-CLASS" if e["cross_class"] else "")

    pairs_figure(
        review["split"],
        g["split_ncc_bands"],
        lambda b: f"NCC {b[0]:.2f}-{b[1]:.2f}",
        out / "p2_split_pairs_review.png",
        fmt_b,
        6,
        dpi,
        "P2.3 split-grouping review: 6 RANDOM official-train pairs per NCC band (seed 42), processed 256² images, A | B",
        "Source = which pass reached ≥ 0.93 (raw / crop / both). Red title = the two images have different tumor classes. Label format: B<band lower bound ×100>-<k>.",
    )

    def fmt_t(e):
        return f"{e['label']}  cos {e['cosine_centered']:.3f} (raw {e['cosine_raw']:.3f})" + (
            "  CROSS-CLASS" if e["cross_class"] else ""
        )

    pairs_figure(
        review["tier2"],
        g["tier2_bands"],
        lambda b: f"cos {b[0]:.2f}-{b[1]:.2f}",
        out / "p2_tier2_pairs_review.png",
        fmt_t,
        6,
        dpi,
        "P2.3 tier-2 review: 6 RANDOM pairs per centered-cosine band that NCC ≥ 0.93 does NOT link (seed 42), A | B",
        "Only pairs ADDED by tier-2 (no raw or cropped NCC ≥ 0.93 link). Red title = different tumor classes. Label format: T<band lower bound ×100>-<k>.",
    )
