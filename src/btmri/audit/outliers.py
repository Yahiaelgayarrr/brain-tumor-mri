"""P1.4 step 4-6: outliers by Z-score, IQR and IsolationForest + figures + gallery (rubric Step 4).
``python -m btmri.audit.outliers`` -> reports/metrics/p1_outliers.json (run P1-AUD-013),
reports/metrics/p1_outlier_gallery.json (P1-AUD-014) and four figures (p1_outlier_boxplots, p1_outlier_scatter_iforest,
p1_outlier_gallery, p1_mask_area_hist).

Why: "outlier" for images means an unusual measurement of the image (size, aspect, brightness, contrast, brain-area fraction,
mask area) taken from the metadata table (D-003). All limits and the IsolationForest are fitted on TRAIN only and merely applied
to test (L1/L4), so nothing here depends on test images. Nothing is deleted or capped: every flag is a RECOMMENDATION for P2,
and the gallery exists so a human can look at what was flagged before anything is done about it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID, GALLERY_RUN_ID = "P1-AUD-013", "P1-AUD-014"
ALL_FEATURES = ["width", "height", "aspect", "file_bytes", "int_mean", "int_std", "near_black_frac", "brain_frac"]
TUMOR_FEATURES = ["mask_area_pct", "mask_n_components"]
CLASSES, TUMOR_CLASSES = ("gl", "me", "pi", "no"), ("gl", "me", "pi")
CONTAMINATION, IF_SEED, Z_LIM = 0.02, 42, 3.0
TINY_PCT, HUGE_PCT = (
    0.1,
    10.0,
)  # mask area (% of image) fixed cut-offs for "tiny"/"huge" (local choice; IQR lower limit is < 0)
CLASS_COLORS = {"gl": "#0072B2", "me": "#E69F00", "pi": "#009E73", "no": "#CC79A7"}  # Okabe-Ito
CLASS_MARKERS = {"gl": "o", "me": "s", "pi": "^", "no": "D"}


# ----------------------------------------------------------------------------------------------- pure helpers (unit-tested)
def z_limits(train: np.ndarray, k: float = Z_LIM) -> tuple[float, float]:
    """mean ± k·std of the TRAIN values (population std, ddof=0). |z| > k  <=>  outside these limits."""
    x = np.asarray(train, float)
    m, s = x.mean(), x.std(ddof=0)
    return float(m - k * s), float(m + k * s)


def iqr_limits(train: np.ndarray, k: float = 1.5) -> tuple[float, float]:
    """Tukey fences Q1 − k·IQR, Q3 + k·IQR from the TRAIN values (linear-interpolated quartiles, numpy default)."""
    q1, q3 = np.percentile(np.asarray(train, float), [25, 75])
    return float(q1 - k * (q3 - q1)), float(q3 + k * (q3 - q1))


def outside(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Boolean flag, strictly outside [lo, hi]; NaN is never flagged."""
    v = np.asarray(values, float)
    return (v < lo) | (v > hi)


def fit_iforest(
    df: pd.DataFrame,
    features: list[str],
    fit_mask: pd.Series,
    contamination: float = CONTAMINATION,
    seed: int = IF_SEED,
):
    """StandardScaler -> IsolationForest fitted ONLY on rows where ``fit_mask`` is True. Returns (pipeline, fit_index).

    The returned index is what the unit test inspects to prove no test row reached ``fit``."""
    fit_idx = df.index[fit_mask.to_numpy()]
    pipe = make_pipeline(StandardScaler(), IsolationForest(contamination=contamination, random_state=seed, n_jobs=1))
    pipe.fit(df.loc[fit_idx, features].to_numpy(float))
    return pipe, fit_idx


# ----------------------------------------------------------------------------------------------- analysis
def pct(n: int, d: int) -> float:
    return 100.0 * n / d if d else float("nan")


def breakdown(flag: pd.Series, df: pd.DataFrame, pop: pd.Series, classes) -> dict:
    """n/% flagged within a population, per split and per class."""
    out = {}
    for sp in ("train", "test"):
        m = pop & df["split"].eq(sp)
        out[sp] = {
            "n_flagged": int((flag & m).sum()),
            "population": int(m.sum()),
            "pct": pct(int((flag & m).sum()), int(m.sum())),
            "per_class": {
                c: {
                    "n_flagged": int((flag & m & df["class_code"].eq(c)).sum()),
                    "population": int((m & df["class_code"].eq(c)).sum()),
                    "pct": pct(int((flag & m & df["class_code"].eq(c)).sum()), int((m & df["class_code"].eq(c)).sum())),
                }
                for c in classes
            },
        }
    return out


def feature_table(df: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Z and IQR per feature (limits from TRAIN). Returns (json block, z-flag frame, iqr-flag frame)."""
    zf = pd.DataFrame(False, index=df.index, columns=ALL_FEATURES + TUMOR_FEATURES)
    qf = zf.copy()
    block = {}
    tumor = df["class_code"].ne("no")
    for f in ALL_FEATURES + TUMOR_FEATURES:
        pop, classes = (pd.Series(True, index=df.index), CLASSES) if f in ALL_FEATURES else (tumor, TUMOR_CLASSES)
        tr = df.loc[pop & df["split"].eq("train"), f].to_numpy(float)
        zl, ql = z_limits(tr), iqr_limits(tr)
        zf[f] = pd.Series(outside(df[f].to_numpy(float), *zl), index=df.index) & pop
        qf[f] = pd.Series(outside(df[f].to_numpy(float), *ql), index=df.index) & pop
        entry = {
            "population": "all images" if f in ALL_FEATURES else "tumor images only",
            "zscore": {"limits_from_train": list(zl), "rule": "|z| > 3", **breakdown(zf[f], df, pop, classes)},
            "iqr": {
                "limits_from_train": list(ql),
                "rule": "outside Q1-1.5*IQR, Q3+1.5*IQR",
                **breakdown(qf[f], df, pop, classes),
            },
        }
        if f == "mask_n_components":
            entry["note"] = (
                "discrete feature with IQR = 0 (Q1 = Q3 = 1): every multi-component mask is flagged by IQR; Z limit is wider"
            )
        if f == "file_bytes":
            lg = np.log(df["file_bytes"].to_numpy(float))
            lim = z_limits(lg[df["split"].eq("train").to_numpy()])
            fl = pd.Series(outside(lg, *lim), index=df.index)
            entry["zscore_on_log_file_bytes_note"] = {
                "limits_from_train_log": list(lim),
                "limits_bytes": [float(np.exp(lim[0])), float(np.exp(lim[1]))],
                "why": "file_bytes is right-skewed; Z on log is the better-behaved variant",
                **breakdown(fl, df, pop, classes),
            }
        block[f] = entry
    return block, zf, qf


def iforest_block(df: pd.DataFrame, pipe, fit_idx) -> tuple[dict, pd.Series, pd.Series]:
    """Score every image; flag = pipeline.predict == -1 (the train contamination quantile is the threshold)."""
    x = df[ALL_FEATURES].to_numpy(float)
    score = pd.Series(-pipe.score_samples(x), index=df.index)  # higher = more anomalous
    flag = pd.Series(pipe.predict(x) == -1, index=df.index)
    allp = pd.Series(True, index=df.index)

    def top(sp: str, n: int) -> list[dict]:
        t = df[df["split"].eq(sp)].assign(score=score).sort_values("score", ascending=False).head(n)
        return [
            {
                "rank": i + 1,
                "basename": r.basename,
                "class": r.class_code,
                "plane": r.plane_code,
                "anomaly_score": float(r.score),
                "flagged": bool(flag[r.Index]),
                **{f: float(getattr(r, f)) for f in ALL_FEATURES},
            }
            for i, r in enumerate(t.itertuples())
        ]

    blk = {
        "contamination": CONTAMINATION,
        "random_state": IF_SEED,
        "pipeline": "StandardScaler -> IsolationForest",
        "features": ALL_FEATURES,
        "fit_rows": f"train only (n={len(fit_idx)})",
        "anomaly_score_definition": "-score_samples (higher = more anomalous)",
        **breakdown(flag, df, allp, CLASSES),
        "top20_train": top("train", 20),
        "top10_test": top("test", 10),
    }
    return blk, flag, score


def concentration(flags: dict[str, pd.Series], df: pd.DataFrame) -> dict:
    """Cross-tab flagged vs class per method and split; chi-square of independence (descriptive) and the class with the highest rate."""
    out = {}
    for name, fl in flags.items():
        out[name] = {}
        for sp in ("train", "test"):
            m = df["split"].eq(sp)
            tab = np.array(
                [
                    [int((fl & m & df["class_code"].eq(c)).sum()), int((~fl & m & df["class_code"].eq(c)).sum())]
                    for c in CLASSES
                ]
            )
            rates = {c: pct(tab[i, 0], tab[i].sum()) for i, c in enumerate(CLASSES)}
            overall = pct(tab[:, 0].sum(), tab.sum())
            p = float(chi2_contingency(tab)[1]) if tab[:, 0].sum() > 0 else None
            top = max(rates, key=rates.get)
            out[name][sp] = {
                "flagged_by_class": {c: int(tab[i, 0]) for i, c in enumerate(CLASSES)},
                "pct_by_class": rates,
                "overall_pct": overall,
                "chi2_p_value": p,
                "highest_rate_class": top,
                "highest_over_overall": rates[top] / overall if overall else None,
                "concentrates": bool(p is not None and p < 0.001 and overall > 0 and rates[top] / overall >= 1.5),
            }
    return out


def mask_area_extremes(df: pd.DataFrame) -> dict:
    """Tiny/huge masks per class and split, plus Z/IQR flags on mask_area_pct (limits from train tumor images)."""
    t = df[df["class_code"].ne("no")]
    tr = t.loc[t["split"].eq("train"), "mask_area_pct"].to_numpy(float)
    zl, ql = z_limits(tr), iqr_limits(tr)
    out = {
        "definitions": {
            "tiny": f"mask_area_pct < {TINY_PCT}",
            "huge": f"mask_area_pct > {HUGE_PCT}",
            "why_fixed": "IQR lower fence is negative, so tiny cannot be defined by IQR",
        },
        "zscore_limits_train": list(zl),
        "iqr_limits_train": list(ql),
        "per_class": {},
    }
    for sp in ("train", "test"):
        out["per_class"][sp] = {}
        for c in TUMOR_CLASSES:
            a = t.loc[t["split"].eq(sp) & t["class_code"].eq(c), "mask_area_pct"].to_numpy(float)
            out["per_class"][sp][c] = {
                "n": len(a),
                "min": float(a.min()),
                "median": float(np.median(a)),
                "max": float(a.max()),
                "n_tiny": int((a < TINY_PCT).sum()),
                "n_huge": int((a > HUGE_PCT).sum()),
                "n_z_flagged": int(outside(a, *zl).sum()),
                "n_iqr_flagged": int(outside(a, *ql).sum()),
            }
    return out


# ----------------------------------------------------------------------------------------------- figures
def fig_boxplots(df: pd.DataFrame, feat_block: dict, out) -> None:
    feats = ALL_FEATURES + TUMOR_FEATURES
    fig, axes = plt.subplots(2, 5, figsize=(21, 9))
    tr = df[df["split"] == "train"]
    for ax, f in zip(axes.ravel(), feats):
        classes = CLASSES if f in ALL_FEATURES else TUMOR_CLASSES
        data = [tr.loc[tr["class_code"] == c, f].dropna().to_numpy(float) for c in classes]
        bp = ax.boxplot(
            data,
            tick_labels=list(classes),
            patch_artist=True,
            flierprops={"marker": ".", "markersize": 3, "alpha": 0.4},
            whis=1.5,
        )
        for patch, c in zip(bp["boxes"], classes):
            patch.set_facecolor(CLASS_COLORS[c])
            patch.set_alpha(0.7)
        lo, hi = feat_block[f]["iqr"]["limits_from_train"]
        ax.axhline(hi, color="#D55E00", ls="--", lw=1.2, label="train IQR limits")
        if lo > min(np.concatenate(data)):
            ax.axhline(lo, color="#D55E00", ls="--", lw=1.2)
        if f == "file_bytes":
            ax.set_yscale("log")
        ax.set_title(f, fontsize=11)
        ax.set_xlabel("class")
        ax.set_ylabel(
            f
            + (
                " (bytes, log)"
                if f == "file_bytes"
                else " (px)"
                if f in ("width", "height")
                else " (% of image)"
                if f == "mask_area_pct"
                else ""
            )
        )
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        "Outlier boxplots by class (TRAIN images, whiskers 1.5×IQR); dashed = train IQR limits applied to train and test",
        fontsize=13,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_scatter(df: pd.DataFrame, pipe, flag: pd.Series, out) -> None:
    z = pipe[0].transform(df[ALL_FEATURES].to_numpy(float))
    pca = PCA(n_components=2, random_state=42).fit(
        z[df["split"].eq("train").to_numpy()]
    )  # PCA also fitted on train only
    p = pca.transform(z)
    fig, ax = plt.subplots(figsize=(10, 8))
    for c in CLASSES:
        for fl, col, a, s in ((False, "#999999", 0.35, 12), (True, "#D55E00", 0.95, 38)):
            m = (df["class_code"] == c).to_numpy() & flag.to_numpy() == fl
            ax.scatter(
                p[m, 0],
                p[m, 1],
                c=col,
                alpha=a,
                s=s,
                marker=CLASS_MARKERS[c],
                edgecolors="none" if not fl else "black",
                linewidths=0.4,
                label=f"{c}, {'flagged' if fl else 'normal'}",
            )
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.1f}% of variance, standardized features)")
    ax.set_ylabel(f"PC2 ({100 * ev[1]:.1f}% of variance)")
    ax.set_title(
        "IsolationForest flags (contamination 0.02, fit on train) in 2-D PCA of the 8 standardized features\ncolour = flag, marker = class; train and test points"
    )
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_mask_area(df: pd.DataFrame, extremes: dict, out) -> None:
    t = df[df["class_code"] != "no"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    zl, ql = extremes["zscore_limits_train"], extremes["iqr_limits_train"]
    for j, c in enumerate(TUMOR_CLASSES):
        for row, logx in enumerate((False, True)):
            ax = axes[row, j]
            allv = t.loc[t["class_code"] == c, "mask_area_pct"].to_numpy(float)
            bins = (
                np.logspace(np.log10(allv.min()), np.log10(allv.max()), 50) if logx else np.linspace(0, allv.max(), 50)
            )
            for sp, col in (("train", "#0072B2"), ("test", "#D55E00")):
                v = t.loc[(t["class_code"] == c) & (t["split"] == sp), "mask_area_pct"].to_numpy(float)
                ax.hist(v, bins=bins, alpha=0.55, color=col, density=True, label=f"{sp} (n={len(v)})")
            ax.axvline(ql[1], color="black", ls="--", label=f"IQR upper {ql[1]:.2f}")
            ax.axvline(zl[1], color="#009E73", ls=":", lw=2, label=f"Z>3 upper {zl[1]:.2f}")
            ax.axvline(TINY_PCT, color="#CC79A7", ls="-.", label=f"tiny < {TINY_PCT}")
            if logx:
                ax.set_xscale("log")
            ax.set_xlabel("mask area (% of image)" + (", log scale" if logx else ""))
            ax.set_ylabel("density (train and test normalised separately)")
            ax.set_title(f"{c}" + (" — log x" if logx else " — linear x"))
            ax.legend(fontsize=7)
    fig.suptitle(
        "Mask area per tumor class (train vs test) with train Z/IQR limits (limits from all train tumor images)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def build_gallery(
    df: pd.DataFrame, score: pd.Series, flag: pd.Series, any_flag: pd.Series, zscores: pd.DataFrame, seed: int
) -> list[dict]:
    """Tile list in sections (a)-(e); every tile has its reason and score. visual_verdict is left null for the Sub-Director."""
    tiles: list[dict] = []

    def add(section: str, idx, reason: str, sc: float | None) -> None:
        r = df.loc[idx]
        tiles.append(
            {
                "id": f"O{len(tiles) + 1}",
                "section": section,
                "basename": r["basename"],
                "split": r["split"],
                "class": r["class_code"],
                "plane": r["plane_code"],
                "width": int(r["width"]),
                "height": int(r["height"]),
                "mode": r["pil_mode"],
                "reason": reason,
                "score": None if sc is None else float(sc),
                "rel_path": r["rel_path"],
                "visual_verdict": None,
            }
        )

    for sp, n in (("train", 12), ("test", 6)):
        for rank, i in enumerate(score[df["split"].eq(sp)].sort_values(ascending=False).head(n).index, 1):
            add("a", i, f"IF top-{rank} {sp}", score[i])
    bright = np.maximum(zscores["int_mean"], zscores["int_std"])
    for i in bright.sort_values(ascending=False).head(4).index:
        add(
            "b",
            i,
            f"bright/high-contrast: z(int_mean)={zscores.at[i, 'int_mean']:.1f}, z(int_std)={zscores.at[i, 'int_std']:.1f}",
            bright[i],
        )
    for i in df["brain_frac"].sort_values().head(4).index:
        add("c", i, f"lowest brain_frac={df.at[i, 'brain_frac']:.3f}", df.at[i, "brain_frac"])
    for cl, bn in (("c00260", "brisc2025_train_01303_me_ax_t1.jpg"), ("c00264", "brisc2025_train_01250_me_ax_t1.jpg")):
        i = df.index[df["basename"] == bn][0]
        assert df.at[i, "dup_cluster_t1"] == cl
        add("d", i, f"P1.3b review cluster {cl}", score[i])
    for c in CLASSES:
        pool = df[(df["split"] == "train") & (df["class_code"] == c) & ~any_flag]
        for i in pool.sample(n=2, random_state=seed).index:
            add("e", i, "typical (no method flags it)", score[i])
    return tiles


def fig_gallery(tiles: list[dict], raw: Path, out) -> None:
    ncol = 6
    nrow = int(np.ceil(len(tiles) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.9 * nrow))
    for ax in axes.ravel():
        ax.axis("off")
    sec_col = {"a": "#D55E00", "b": "#0072B2", "c": "#009E73", "d": "#CC79A7", "e": "#555555"}
    for ax, t in zip(axes.ravel(), tiles):
        ax.imshow(Image.open(raw / t["rel_path"]).convert("L"), cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"#{t['id']} ({t['section']}) {t['basename'].replace('brisc2025_', '').replace('.jpg', '')}\n{t['class']}/{t['plane']}/{t['split']}  {t['width']}×{t['height']} {t['mode']}\n"
            f"{t['reason']}" + ("" if t["score"] is None or t["section"] in "bc" else f"  score={t['score']:.3f}"),
            fontsize=6.8,
            color=sec_col[t["section"]],
        )
    fig.suptitle(
        "Outlier gallery — (a) IsolationForest top train/test, (b) bright/high-contrast, (c) lowest brain_frac, (d) P1.3b clusters, (e) typical for contrast; "
        "visual verdict pending (Sub-Director)",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def degenerate_iqr_block(df: pd.DataFrame, feat_block: dict) -> dict:
    """P1.5 follow-up A: features whose TRAIN Q1 == Q3 (IQR = 0). Every value different from Q1 is outside the fences, so the IQR
    flag is not informative for them (it just says "not the modal value")."""
    out = {}
    for f in ALL_FEATURES + TUMOR_FEATURES:
        pop = df["class_code"].ne("no") if f in TUMOR_FEATURES else pd.Series(True, index=df.index)
        q1, q3 = np.percentile(df.loc[pop & df["split"].eq("train"), f].to_numpy(float), [25, 75])
        if q1 == q3:
            out[f] = {
                "train_q1": float(q1),
                "train_q3": float(q3),
                "iqr_train_n_flagged": feat_block[f]["iqr"]["train"]["n_flagged"],
                "iqr_test_n_flagged": feat_block[f]["iqr"]["test"]["n_flagged"],
            }
    out["note"] = "IQR = 0 → every value ≠ Q1 is flagged; IQR not informative for these features"
    return out


def flags_excluding_degenerate(
    df: pd.DataFrame, zf: pd.DataFrame, qf: pd.DataFrame, if_flag: pd.Series, degenerate: list[str]
) -> dict:
    """P1.5 follow-up A: IQR-any and >=2-methods rates recomputed with the degenerate-IQR features dropped from the IQR rule only.

    Z-any and IsolationForest are unchanged (their features are not degenerate in the same sense), so ge2 = (Z-any, IQR-any without
    degenerate features, IF) - at least 2 of 3. Per split and class, same layout as ``overall_flags``."""
    allp = pd.Series(True, index=df.index)
    q_any = qf.drop(columns=degenerate).any(axis=1)
    n = zf.any(axis=1).astype(int) + q_any.astype(int) + if_flag.astype(int)
    return {
        "dropped_from_iqr_rule": degenerate,
        "iqr_any_feature_excluding_degenerate": breakdown(q_any, df, allp, CLASSES),
        "flagged_by_ge2_methods_excluding_degenerate": breakdown(n >= 2, df, allp, CLASSES),
        "definition": "ge2 = at least 2 of {zscore_any_feature (all 10 features), iqr_any_feature without the degenerate features, isolation_forest}",
    }


def iforest_test_me_check(df: pd.DataFrame, if_flag: pd.Series) -> dict:
    """P1.5 follow-up B: why does IsolationForest flag 18% of TEST meningioma (4.7% in train)? Cross-tabs of the flag by image size
    (512x512 or not) and, for test, by whether the image has a train look-alike (test_has_train_match_t1). Description only."""
    sq = df["width"].eq(512) & df["height"].eq(512)
    out = {}
    for sp in ("test", "train"):
        m = df["split"].eq(sp) & df["class_code"].eq("me")
        rows = {}
        for s_lab, s_val in (("512x512", True), ("other_size", False)):
            if sp == "test":
                rows[s_lab] = {}
                for t_lab, t_val in (("has_train_match", True), ("no_train_match", False)):
                    mm = m & sq.eq(s_val) & df["test_has_train_match_t1"].eq(t_val).fillna(False)
                    rows[s_lab][t_lab] = {
                        "n": int(mm.sum()),
                        "if_flagged": int((mm & if_flag).sum()),
                        "not_flagged": int((mm & ~if_flag).sum()),
                        "pct_flagged": pct(int((mm & if_flag).sum()), int(mm.sum())),
                    }
            else:
                mm = m & sq.eq(s_val)
                rows[s_lab] = {
                    "n": int(mm.sum()),
                    "if_flagged": int((mm & if_flag).sum()),
                    "not_flagged": int((mm & ~if_flag).sum()),
                    "pct_flagged": pct(int((mm & if_flag).sum()), int(mm.sum())),
                }
        out[sp] = {
            "n": int(m.sum()),
            "if_flagged": int((m & if_flag).sum()),
            "by_size" + ("_x_train_match" if sp == "test" else ""): rows,
        }
    t_other = int((df["split"].eq("test") & df["class_code"].eq("me") & ~sq).sum())
    r_other = int((df["split"].eq("train") & df["class_code"].eq("me") & ~sq).sum())
    t_if_sq = int((df["split"].eq("test") & df["class_code"].eq("me") & sq & if_flag).sum())
    r_if_sq = int((df["split"].eq("train") & df["class_code"].eq("me") & sq & if_flag).sum())
    out["conclusion"] = (
        f"IsolationForest flags {t_if_sq} of the 512x512 test and {r_if_sq} of the 512x512 train meningioma images; every flagged meningioma is a non-512x512 image, "
        f"and non-512x512 images are {pct(t_other, int(out['test']['n'])):.1f}% of test meningioma but {pct(r_other, int(out['train']['n'])):.1f}% of train meningioma "
        "(flag rate among them is similar in both splits), so the higher test flag rate follows from the size mix, not from having a train look-alike."
    )
    return out


def add_followups_only(cfg: dict) -> None:
    """P1.5: add degenerate_iqr_features, overall_flags_excluding_degenerate_iqr and iforest_test_me_check to p1_outliers.json
    without touching any existing key (the IsolationForest is refitted deterministically: same data, seed 42)."""
    import json

    path = repo_path(cfg["paths"]["metrics_dir"]) / "p1_outliers.json"
    new_keys = ("degenerate_iqr_features", "overall_flags_excluding_degenerate_iqr", "iforest_test_me_check")
    old = {
        k: v for k, v in json.loads(path.read_text())["metrics"].items() if k not in new_keys
    }  # re-runnable: keep only the original keys
    df = pd.read_parquet(repo_path(cfg["metadata"]["parquet"])).reset_index(drop=True)
    feat_block, zf, qf = feature_table(df)
    pipe, fit_idx = fit_iforest(df, ALL_FEATURES, df["split"].eq("train"))
    assert not df.loc[fit_idx, "split"].eq("test").any()
    _, if_flag, _ = iforest_block(df, pipe, fit_idx)
    assert (
        int(if_flag.sum())
        == old["isolation_forest"]["train"]["n_flagged"] + old["isolation_forest"]["test"]["n_flagged"]
    ), "refit does not reproduce the stored IF flags"
    deg = degenerate_iqr_block(df, feat_block)
    names = [k for k in deg if k != "note"]
    new = {
        **old,
        "degenerate_iqr_features": deg,
        "overall_flags_excluding_degenerate_iqr": flags_excluding_degenerate(df, zf, qf, if_flag, names),
        "iforest_test_me_check": iforest_test_me_check(df, if_flag),
    }
    write_metrics_json(
        path,
        run_id=RUN_ID,
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=new,
        artifacts=json.loads(path.read_text())["artifacts"],
    )
    after = json.loads(path.read_text())["metrics"]
    same = all(json.dumps(after[k], sort_keys=True) == json.dumps(old[k], sort_keys=True) for k in old)
    print(f"existing keys byte-identical: {same} ({len(old)} keys)")
    assert same
    print("degenerate IQR features:", names)
    print(json.dumps(after["iforest_test_me_check"], indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    ap.add_argument(
        "--add-followups-only",
        action="store_true",
        help="P1.5: only add the degenerate-IQR and IF test-meningioma keys",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.add_followups_only:
        add_followups_only(cfg)
        return
    df = pd.read_parquet(repo_path(cfg["metadata"]["parquet"])).reset_index(drop=True)
    raw = repo_path(cfg["paths"]["raw_dir"])
    fdir = repo_path("reports/figures")

    feat_block, zf, qf = feature_table(df)
    pipe, fit_idx = fit_iforest(df, ALL_FEATURES, df["split"].eq("train"))
    assert not df.loc[fit_idx, "split"].eq("test").any(), "IsolationForest must be fitted on train rows only"
    if_block, if_flag, if_score = iforest_block(df, pipe, fit_idx)

    z_any, q_any = zf.any(axis=1), qf.any(axis=1)
    n_methods = z_any.astype(int) + q_any.astype(int) + if_flag.astype(int)
    allp = pd.Series(True, index=df.index)
    flags = {
        "zscore_any_feature": z_any,
        "iqr_any_feature": q_any,
        "isolation_forest": if_flag,
        "flagged_by_ge1_method": n_methods >= 1,
        "flagged_by_ge2_methods": n_methods >= 2,
    }
    overall = {k: breakdown(v, df, allp, CLASSES) for k, v in flags.items()}
    overall["method_definitions"] = (
        "z/iqr 'any feature' = flagged on at least one of the 10 features (tumor-only features count for tumor images only)"
    )
    conc = concentration(flags, df)

    # z-scores with TRAIN mean/std for review/gallery
    zs = pd.DataFrame(
        {
            f: (df[f] - df.loc[df["split"].eq("train"), f].mean()) / df.loc[df["split"].eq("train"), f].std(ddof=0)
            for f in ALL_FEATURES
        }
    )
    review = []
    for cl in ("c00260", "c00264"):
        for r in df[df["dup_cluster_t1"] == cl].itertuples():
            review.append(
                {
                    "cluster": cl,
                    "basename": r.basename,
                    "split": r.split,
                    "class": r.class_code,
                    "pil_mode": r.pil_mode,
                    "z_scores": {f: float(zs.at[r.Index, f]) for f in ALL_FEATURES},
                    "z_flagged_features": [f for f in zf.columns if zf.at[r.Index, f]],
                    "iqr_flagged_features": [f for f in qf.columns if qf.at[r.Index, f]],
                    "iforest_anomaly_score": float(if_score[r.Index]),
                    "iforest_flagged": bool(if_flag[r.Index]),
                }
            )
    ext = mask_area_extremes(df)

    # figures
    fig_boxplots(df, feat_block, fdir / "p1_outlier_boxplots.png")
    fig_scatter(df, pipe, if_flag, fdir / "p1_outlier_scatter_iforest.png")
    fig_mask_area(df, ext, fdir / "p1_mask_area_hist.png")
    tiles = build_gallery(df, if_score, if_flag, n_methods >= 1, zs, int(cfg.get("seed", 42)))
    fig_gallery(tiles, raw, fdir / "p1_outlier_gallery.png")

    actions = {
        "size_mode_jpeg_outliers": "handled by D-004 standardization (resize/pad to 256², 1-channel); re-measured after preprocessing in P2 (p2_outliers_after.json)",
        "label_conflicts": "exclude per D-018",
        "brain_frac_below_0.20": "check the D-004 crop fallback on these images",
        "content_outliers": "pending the Sub-Director visual verdict on p1_outlier_gallery.png; listed for P2 review, none removed",
        "extreme_mask_areas": "keep (genuine tumor sizes); inspect tiny masks in P2 for the D-012 small-object caveat",
        "delete_or_cap": "nothing deleted or capped in P1",
    }
    metrics = {
        "limits_fitted_on": "train only; applied to train and test (L1/L4)",
        "features_all_images": ALL_FEATURES,
        "features_tumor_only": TUMOR_FEATURES,
        "per_feature": feat_block,
        "isolation_forest": if_block,
        "overall_flags": overall,
        "class_concentration": conc,
        "class_concentration_link": "see p1_type_checks.json shortcut_check (RF-1 file-property shortcut); this table only says whether flags concentrate in a class",
        "p1_3b_review_list": review,
        "mask_area_extremes": ext,
        "recommended_p2_actions": actions,
    }
    out = repo_path(cfg["paths"]["metrics_dir"]) / "p1_outliers.json"
    arts = [cfg["metadata"]["parquet"]] + [
        f"reports/figures/{n}.png"
        for n in ("p1_outlier_boxplots", "p1_outlier_scatter_iforest", "p1_outlier_gallery", "p1_mask_area_hist")
    ]
    write_metrics_json(out, run_id=RUN_ID, phase=1, task="AUD", cfg=cfg, metrics=metrics, artifacts=arts)
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p1_outlier_gallery.json",
        run_id=GALLERY_RUN_ID,
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics={
            "n_tiles": len(tiles),
            "sections": {
                "a": "IF top-12 train + top-6 test",
                "b": "4 most extreme bright/high-contrast (z of int_mean/int_std)",
                "c": "4 lowest brain_frac",
                "d": "one member each of clusters c00260 and c00264",
                "e": "2 typical train images per class",
            },
            "visual_verdict_instructions": "Sub-Director fills `visual_verdict` per tile",
            "tiles": tiles,
        },
        artifacts=["reports/figures/p1_outlier_gallery.png"],
    )
    print(f"wrote {out}")
    print("IF flagged:", {sp: round(if_block[sp]["pct"], 2) for sp in ("train", "test")})
    for k, v in overall.items():
        if isinstance(v, dict):
            print(f"  {k}: train {v['train']['pct']:.1f}%  test {v['test']['pct']:.1f}%")


if __name__ == "__main__":
    main()
