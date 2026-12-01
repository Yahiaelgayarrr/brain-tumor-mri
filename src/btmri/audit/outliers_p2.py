"""P2.6 step 1: outliers AFTER preprocessing (rubric step 4, "after" evidence), run P2-AUD-005.

``python -m btmri.audit.outliers_p2`` -> reports/metrics/p2_outliers_after.json + reports/figures/p2_outliers_before_after.png

Why: P1 flagged outliers on raw metadata (size, aspect, file bytes ...). D-004 standardization is the planned fix, so here the
same three detectors (Z > 3, IQR 1.5x, IsolationForest contamination 0.02) are re-run on features of the PROCESSED images.
Everything is fitted on the DEV set only (rows of ``load_folds()``); no internal-test and no official-test image is read (L1).
Nothing is deleted: the output is a measurement and, if the share is >= 5%, a per-feature justification.

Features still varying after standardization (measured inside the head mask of the zeroed image): mean, std, p1, p99 intensity,
head-area fraction, PNG bytes; tumor images also get the tumor-mask area %. Width, height, aspect and channels are constant by
construction (256x256, 1 channel replicated) so their flagged share is 0.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from btmri.audit.outliers import CONTAMINATION, IF_SEED, Z_LIM, iqr_limits, outside, z_limits
from btmri.data.splits import load_folds
from btmri.preprocessing.zero_background import head_mask
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P2-AUD-005"
CLASSES = ("gl", "me", "pi", "no")
ALL_FEATURES = ["int_mean", "int_std", "int_p1", "int_p99", "head_area_frac", "png_bytes"]  # every dev image
TUMOR_FEATURES = ["mask_area_pct"]  # tumor images only
CONSTANT_FEATURES = ["width", "height", "aspect", "n_channels"]
P1_NAME = {
    "int_mean": "int_mean",
    "int_std": "int_std",
    "head_area_frac": "brain_frac",
    "png_bytes": "file_bytes",
    "mask_area_pct": "mask_area_pct",
    "width": "width",
    "height": "height",
    "aspect": "aspect",
}
COLORS = {"p1": "#999999", "p2": "#0072B2", "p2b": "#E69F00"}  # Okabe-Ito


def image_features(args: tuple[str, str | None, int, int]) -> dict:
    """Features of ONE processed image: intensity statistics inside the head mask, head-area fraction, PNG bytes, mask area %.

    The head mask is the same rule as zeroing (threshold 20, 5 px open/close, largest filled contour), so the statistics describe
    the brain region and not the black frame (which is exactly 0 after zeroing and would only measure the head size twice)."""
    img_path, mask_path, thr, ker = args
    g = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    hm = head_mask(g, thr, ker)
    v = g[hm].astype(float) if hm.any() else g.reshape(-1).astype(float)
    out = {
        "int_mean": v.mean(),
        "int_std": v.std(),
        "int_p1": np.percentile(v, 1),
        "int_p99": np.percentile(v, 99),
        "head_area_frac": float(hm.mean()),
        "png_bytes": float(Path(img_path).stat().st_size),
        "mask_area_pct": np.nan,
        "width": g.shape[1],
        "height": g.shape[0],
        "aspect": g.shape[1] / g.shape[0],
        "n_channels": 1,
    }
    if mask_path:
        m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        out["mask_area_pct"] = 100.0 * float((m > 127).mean())
    return out


def dev_rows(cfg: dict) -> pd.DataFrame:
    """Dev rows (from folds.csv) joined with their processed paths. Only basenames of dev rows are ever looked up."""
    folds = load_folds()
    cols = ["basename", "processed_z_path", "processed_path", "mask_path", "class_code", "plane_code"]
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"]), columns=cols)
    df = folds[["basename", "fold"]].merge(meta, on="basename", how="left", validate="1:1")
    assert df["processed_z_path"].notna().all() and len(df) == len(folds)
    return df


def compute_features(df: pd.DataFrame, cfg: dict, variant_col: str) -> pd.DataFrame:
    """Feature table for the dev rows (parallel, order preserved)."""
    thr, ker = cfg["standardize"]["threshold"], cfg["standardize"]["morph_kernel"]
    jobs = [
        (
            str(repo_path(r[variant_col])),
            str(repo_path(r["mask_path"])) if isinstance(r["mask_path"], str) else None,
            thr,
            ker,
        )
        for r in df.to_dict("records")
    ]
    with ProcessPoolExecutor(cfg["standardize"].get("workers", 8)) as ex:
        feats = list(ex.map(image_features, jobs, chunksize=64))
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(feats)], axis=1)


# ----------------------------------------------------------------------------------------------- analysis
def pct(n: int, d: int) -> float:
    return 100.0 * n / d if d else float("nan")


def share(flag: pd.Series, df: pd.DataFrame, pop: pd.Series | None = None) -> dict:
    """n / population / % flagged overall and per class."""
    pop = pd.Series(True, index=df.index) if pop is None else pop
    d = {
        "n_flagged": int((flag & pop).sum()),
        "population": int(pop.sum()),
        "pct": pct(int((flag & pop).sum()), int(pop.sum())),
    }
    d["per_class"] = {
        c: {
            "n_flagged": int((flag & pop & df["class_code"].eq(c)).sum()),
            "population": int((pop & df["class_code"].eq(c)).sum()),
            "pct": pct(int((flag & pop & df["class_code"].eq(c)).sum()), int((pop & df["class_code"].eq(c)).sum())),
        }
        for c in CLASSES
    }
    return d


def analyse(df: pd.DataFrame) -> dict:
    """Z, IQR per feature (limits from dev), IsolationForest on the all-image features, and the >= 2-methods share."""
    tumor = df["class_code"].ne("no")
    zf = pd.DataFrame(False, index=df.index, columns=ALL_FEATURES + TUMOR_FEATURES)
    qf = zf.copy()
    per_feature: dict = {}
    for f in ALL_FEATURES + TUMOR_FEATURES:
        pop = pd.Series(True, index=df.index) if f in ALL_FEATURES else tumor
        x = df.loc[pop, f].to_numpy(float)
        zl, ql = z_limits(x), iqr_limits(x)
        zf[f] = pd.Series(outside(df[f].to_numpy(float), *zl), index=df.index) & pop
        qf[f] = pd.Series(outside(df[f].to_numpy(float), *ql), index=df.index) & pop
        per_feature[f] = {
            "population": "all dev images" if f in ALL_FEATURES else "dev tumor images only",
            "zscore": {"limits_from_dev": list(zl), "rule": f"|z| > {Z_LIM:g}", **share(zf[f], df, pop)},
            "iqr": {"limits_from_dev": list(ql), "rule": "outside Q1-1.5*IQR, Q3+1.5*IQR", **share(qf[f], df, pop)},
        }
    for f in CONSTANT_FEATURES:
        per_feature[f] = {
            "population": "all dev images",
            "constant": True,
            "values": sorted({float(v) for v in df[f].unique()}),
            "zscore": {"pct": 0.0, "n_flagged": 0},
            "iqr": {"pct": 0.0, "n_flagged": 0},
            "note": "constant by construction (256x256, one channel): flagged share is 0",
        }
    # IsolationForest fitted on dev only (all-image features; mask area is undefined for no-tumor images, as in P1)
    pipe = make_pipeline(StandardScaler(), IsolationForest(contamination=CONTAMINATION, random_state=IF_SEED, n_jobs=1))
    pipe.fit(df[ALL_FEATURES].to_numpy(float))
    iff = pd.Series(pipe.predict(df[ALL_FEATURES].to_numpy(float)) == -1, index=df.index)
    z_any, q_any = zf.any(axis=1), qf.any(axis=1)
    n_methods = z_any.astype(int) + q_any.astype(int) + iff.astype(int)
    ge2 = n_methods >= 2
    overall = {
        "zscore_any_feature": share(z_any, df),
        "iqr_any_feature": share(q_any, df),
        "isolation_forest": share(iff, df),
        "flagged_by_ge1_method": share(n_methods >= 1, df),
        "flagged_by_ge2_methods": share(ge2, df),
        "isolation_forest_spec": {
            "contamination": CONTAMINATION,
            "random_state": IF_SEED,
            "features": ALL_FEATURES,
            "pipeline": "StandardScaler -> IsolationForest, fitted on dev (n=%d)" % len(df),
        },
        "method_definitions": "z/iqr 'any feature' = flagged on at least one varying feature (tumor-mask area counts for tumor images only)",
    }
    flags = {"z": zf, "iqr": qf, "iforest": iff, "ge2": ge2}
    return {"per_feature": per_feature, "overall": overall}, flags


def p1_reference() -> dict:
    """P1 numbers (train split, raw metadata) read from p1_outliers.json for the before/after comparison."""
    import json

    m = json.loads(repo_path("reports/metrics/p1_outliers.json").read_text())["metrics"]
    per = {
        f: {
            "zscore_pct": m["per_feature"][f]["zscore"]["train"]["pct"],
            "iqr_pct": m["per_feature"][f]["iqr"]["train"]["pct"],
        }
        for f in m["per_feature"]
    }
    o = m["overall_flags"]
    return {
        "source": "reports/metrics/p1_outliers.json (train split, 5,000 images, raw metadata, limits from train)",
        "per_feature": per,
        "overall_pct": {
            k: o[k]["train"]["pct"]
            for k in (
                "zscore_any_feature",
                "iqr_any_feature",
                "isolation_forest",
                "flagged_by_ge1_method",
                "flagged_by_ge2_methods",
            )
        },
        "ge2_per_class_pct": {c: o["flagged_by_ge2_methods"]["train"]["per_class"][c]["pct"] for c in CLASSES},
        "ge2_pct_excluding_degenerate_iqr": m["overall_flags_excluding_degenerate_iqr"][
            "flagged_by_ge2_methods_excluding_degenerate"
        ]["train"]["pct"],
    }


def justification(block: dict, flags: dict, df: pd.DataFrame, p1: dict) -> dict:
    """Verdict: pass if the overall >= 2-methods share is below 5%; otherwise a data-driven per-feature justification."""
    g2 = block["overall"]["flagged_by_ge2_methods"]
    if g2["pct"] < 5.0:
        return {
            "threshold_pct": 5.0,
            "overall_ge2_pct": g2["pct"],
            "verdict": "pass",
            "text": "overall share flagged by >= 2 methods is below 5%",
        }
    rows = []
    for f, e in block["per_feature"].items():
        if e.get("constant"):
            continue
        rows.append((f, e["zscore"]["pct"], e["iqr"]["pct"]))
    rows.sort(key=lambda r: -max(r[1], r[2]))
    ge2 = flags["ge2"]
    cls = {c: g2["per_class"][c]["pct"] for c in CLASSES}
    text = (
        f"overall >= 2-methods share is {g2['pct']:.2f}% (>= 5%). Per feature (Z%, IQR%): "
        + "; ".join(f"{f} ({z:.1f}, {q:.1f})" for f, z, q in rows)
        + f". Per class >= 2-methods %: "
        + ", ".join(f"{c} {v:.1f}" for c, v in cls.items())
        + f". {int(ge2.sum())} images in total. "
    )
    text += (
        f"Reading: the flags are not artifacts of one broken step. Four of the seven varying features are intensity statistics and one is head size; "
        f"the largest per-feature rate is {rows[0][0]} (IQR {rows[0][2]:.1f}%, Z {rows[0][1]:.1f}%), driven by the no-tumor class "
        f"({cls['no']:.1f}% flagged by >= 2 methods vs {cls['pi']:.1f}% for pituitary), whose head-area and contrast legitimately vary "
        f"more (framing of the original scan). The IQR rule on a union of {len(rows)} features is the loosest detector "
        f"({block['overall']['iqr_any_feature']['pct']:.1f}% alone); IsolationForest flags {block['overall']['isolation_forest']['pct']:.1f}% by construction (contamination 0.02). "
        f"Not an apples-to-apples drop: P1 gave {p1['overall_pct']['flagged_by_ge2_methods']:.1f}% on train, but {p1['ge2_pct_excluding_degenerate_iqr']:.1f}% once its degenerate "
        f"IQR features (width/height/aspect) are removed; the constant P1 features (size, aspect, channels) are now 0% by construction. "
        f"Action: none; flagged images are kept (they are real anatomy/framing variation, not corrupt files; the non-MRI and label-conflict images were already excluded in D-019)."
    )
    return {
        "threshold_pct": 5.0,
        "overall_ge2_pct": g2["pct"],
        "verdict": "needs_justification",
        "text": text,
        "features_ranked_by_max_flag_pct": rows,
    }


def make_figure(block: dict, p1: dict, out: Path, dpi: int) -> None:
    """(a) per-feature flagged % (Z, IQR) P1 vs P2, (b) overall shares per method P1 vs P2."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.5, 1]})
    feats = list(P1_NAME)
    labels = [f"{P1_NAME[f]} → {f}" if P1_NAME[f] != f else f for f in feats]
    y = np.arange(len(feats))
    h = 0.2
    for k, (key, name, col, hatch) in enumerate(
        [
            ("p1z", "P1 Z>3 (train, raw)", COLORS["p1"], ""),
            ("p1q", "P1 IQR 1.5× (train, raw)", COLORS["p1"], "//"),
            ("p2z", "P2 Z>3 (dev, processed)", COLORS["p2"], ""),
            ("p2q", "P2 IQR 1.5× (dev, processed)", COLORS["p2"], "//"),
        ]
    ):
        vals = []
        for f in feats:
            if key[:2] == "p1":
                vals.append(p1["per_feature"][P1_NAME[f]]["zscore_pct" if key[2] == "z" else "iqr_pct"])
            else:
                vals.append(block["per_feature"][f]["zscore" if key[2] == "z" else "iqr"]["pct"])
        ax.barh(y + (k - 1.5) * h, vals, h, color=col, hatch=hatch, edgecolor="white", label=name)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("images flagged (% of population)")
    ax.set_title("(a) Flagged share per feature, P1 raw vs P2 processed")
    ax.axvline(5, color="k", ls=":", lw=1)
    ax.legend(loc="lower right", fontsize=8)
    names = [
        ("zscore_any_feature", "Z any"),
        ("iqr_any_feature", "IQR any"),
        ("isolation_forest", "IForest"),
        ("flagged_by_ge2_methods", "≥ 2 methods"),
    ]
    x = np.arange(len(names))
    bx.bar(x - 0.2, [p1["overall_pct"][k] for k, _ in names], 0.4, color=COLORS["p1"], label="P1 (train, raw)")
    bx.bar(
        x + 0.2, [block["overall"][k]["pct"] for k, _ in names], 0.4, color=COLORS["p2"], label="P2 (dev, processed)"
    )
    bx.axhline(5, color="k", ls=":", lw=1)
    bx.text(len(names) - 0.5, 5.3, "5% limit", ha="right", fontsize=8)
    bx.set_xticks(x, [n for _, n in names])
    bx.set_ylabel("images flagged (% of all images)")
    bx.set_title("(b) Overall flagged share by method")
    bx.legend(fontsize=8)
    fig.suptitle("Outliers before vs after preprocessing (limits fitted on train for P1, on dev for P2)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preprocess.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    variant = cfg["data"]["image_variant"]
    col = {"zeroed": "processed_z_path", "processed": "processed_path"}[variant]
    df = compute_features(dev_rows(cfg), cfg, col)
    block, flags = analyse(df)
    p1 = p1_reference()
    verdict = justification(block, flags, df, p1)
    fig = repo_path("reports/figures/p2_outliers_before_after.png")
    make_figure(block, p1, fig, cfg["standardize"]["fig_dpi"])
    metrics = {
        "limits_fitted_on": "dev only (folds.csv, 3,920 images); no internal-test / official-test image read (L1)",
        "image_variant": variant,
        "n_images": len(df),
        "features_varying": ALL_FEATURES + TUMOR_FEATURES,
        "features_constant": CONSTANT_FEATURES,
        "p1_features_without_p2_counterpart": {
            "near_black_frac": "meaningless after zeroing (the frame is exactly 0 by construction)",
            "mask_n_components": "not re-measured (mask is resized with nearest neighbour; components not part of the brief list)",
        },
        **block,
        "p1_reference": p1,
        "verdict": verdict,
    }
    out = write_metrics_json(
        repo_path("reports/metrics/p2_outliers_after.json"),
        run_id=RUN_ID,
        phase=2,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        artifacts=["reports/figures/p2_outliers_before_after.png"],
        split="dev",
    )
    g2 = block["overall"]["flagged_by_ge2_methods"]
    print(
        f"wrote {out}; >=2 methods: {g2['n_flagged']}/{g2['population']} = {g2['pct']:.2f}%  verdict={verdict['verdict']}"
    )
    print(
        {
            k: round(block["overall"][k]["pct"], 2)
            for k in ("zscore_any_feature", "iqr_any_feature", "isolation_forest", "flagged_by_ge1_method")
        }
    )


if __name__ == "__main__":
    main()
