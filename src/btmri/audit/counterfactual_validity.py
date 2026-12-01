"""P2.6b-fix1 step 3: does the raw-space counterfactual move the image-derived resolution fingerprint? (run P2-PRB-008)

``python -m btmri.audit.counterfactual_validity``  ->  reports/metrics/p2_counterfactual_validity.json (+ per-image predictions parquet)

No CNN. The instrument is probe (iv) (image-only resampling/texture features inside the brain), binary tumor vs no-tumor, HGB and LR,
exactly the probe recipe of P2.5 (``probes.make_probe``). For each DEV fold k it is fitted on the zeroed images of dev rows with fold != k
(L4: imputer/scaler/model inside one Pipeline, training folds only) and then asked for P(no tumor) on the TUMOR images of fold k in three
versions: standard, A1 (counterfactual at the no-tumor dev median side) and A2 (A1 + JPEG q90). If the counterfactual really makes a
tumor image look like the low-resolution no-tumor source, P(no tumor) must rise. Only dev rows are read (``load_folds()``); the
internal-test and the official test are never opened. Bootstrap: resample ``split_group`` clusters (duplicates stay together), 1,000x.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from btmri.audit.features_p2 import TEX_COLS, texture_features
from btmri.audit.probes import make_probe
from btmri.audit.probes_p2 import dev_table, load_table
from btmri.data.counterfactual import padded_side, resolution_counterfactual_from_raw
from btmri.data.splits import load_folds
from btmri.preprocessing.zero_background import head_mask
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P2-PRB-008"
OUT_JSON = "reports/metrics/p2_counterfactual_validity.json"
OUT_PRED = "reports/metrics/p2_counterfactual_validity_predictions.parquet"
VERSIONS = ("standard", "A1", "A2")
CLASSES = ("gl", "me", "pi", "no")
THRESH = 0.5  # probe decision threshold on P(no tumor) (probes use class_weight="balanced")
N_BOOT = 1000
MODELS = ("hgb", "lr")


def png_bytes(gray: np.ndarray) -> int:
    """PNG size with the compression level used when the processed images were written (so tex_png_bytes_per_px matches the cached table)."""
    return len(cv2.imencode(".png", gray, [cv2.IMWRITE_PNG_COMPRESSION, 6])[1])


def tex_features(gray: np.ndarray, cfg: dict) -> dict:
    """Probe (iv) feature row of one in-memory 256x256 image, same function and parameters as ``features_p2.image_features``."""
    s, p = cfg["standardize"], cfg["probes_p2"]
    brain = head_mask(gray, s["threshold"], s["morph_kernel"])
    return texture_features(gray, brain, png_bytes(gray), p["fft_low"], p["fft_high"])


def _work(args: tuple) -> dict:
    row, cfg, target, variants = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        std = cv2.imread(str(repo_path(row["processed_z_path"])), cv2.IMREAD_GRAYSCALE)
        out = {"basename": row["basename"], "identity": padded_side(row) <= target, "side": padded_side(row)}
        imgs = {
            "standard": std,
            **{v: resolution_counterfactual_from_raw(row, target, q, cfg).image for v, q in variants.items()},
        }
        for v, g in imgs.items():
            out.update({f"{v}__{c}": x for c, x in tex_features(g, cfg).items()})
        out["max_abs_diff_A1"] = int(np.abs(imgs["A1"].astype(int) - std.astype(int)).max())
    return out


def build_features(tumor_meta: pd.DataFrame, cfg: dict, target: int, variants: dict) -> pd.DataFrame:
    """Probe (iv) features of the three versions for every dev tumor image (parallel; raw files of dev rows only)."""
    recs = tumor_meta.to_dict("records")
    with ProcessPoolExecutor(cfg["probes_p2"]["workers"]) as ex:
        res = list(ex.map(_work, [(r, cfg, target, variants) for r in recs], chunksize=16))
    return pd.DataFrame(res)


# ------------------------------------------------------------------ statistics
def group_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per split_group sums needed for every statistic (so the bootstrap only adds rows). df: p_std, p_var, group."""
    d = df.assign(
        n=1,
        s_std=df["p_std"],
        s_var=df["p_var"],
        n_pred_t=(df["p_std"] < THRESH).astype(int),
        n_flip=((df["p_std"] < THRESH) & (df["p_var"] >= THRESH)).astype(int),
        n_no_std=(df["p_std"] >= THRESH).astype(int),
        n_no_var=(df["p_var"] >= THRESH).astype(int),
        n_ident=df["identity"].astype(int),
    )
    return d.groupby("group")[["n", "s_std", "s_var", "n_pred_t", "n_flip", "n_no_std", "n_no_var", "n_ident"]].sum()


def summarize(g: pd.DataFrame) -> dict:
    t = g.sum()
    n = max(t["n"], 1)
    return {
        "n": int(t["n"]),
        "mean_p_no_standard": float(t["s_std"] / n),
        "mean_p_no_variant": float(t["s_var"] / n),
        "delta_mean_p_no": float((t["s_var"] - t["s_std"]) / n),
        "pred_no_share_standard": float(t["n_no_std"] / n),
        "pred_no_share_variant": float(t["n_no_var"] / n),
        "flip_rate": float(t["n_flip"] / t["n_pred_t"]) if t["n_pred_t"] else None,
        "n_predicted_tumor_standard": int(t["n_pred_t"]),
        "identity_share": float(t["n_ident"] / n),
    }


def boot_ci(g: pd.DataFrame, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict:
    """Group bootstrap 95% CI of delta_mean_p_no and flip_rate (resample groups with replacement, add their sums)."""
    m = g[["n", "s_std", "s_var", "n_pred_t", "n_flip"]].to_numpy(float)
    idx = rng.integers(0, len(m), size=(n_boot, len(m)))
    s = m[idx].sum(axis=1)
    delta = (s[:, 2] - s[:, 1]) / np.maximum(s[:, 0], 1)
    flip = np.where(s[:, 3] > 0, s[:, 4] / np.maximum(s[:, 3], 1), np.nan)

    def f(a):
        return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]

    return {"delta_mean_p_no_ci95": f(delta), "flip_rate_ci95": f(flip)}


def evaluate(pred: pd.DataFrame, seed: int = 42) -> dict:
    """pred columns: model, variant, class_code, group, identity, p_std, p_var -> nested stats per model / variant / subset / class."""
    out: dict = {}
    for model in MODELS:
        for variant in ("A1", "A2"):
            d = pred[(pred["model"] == model) & (pred["variant"] == variant)]
            res = {}
            for subset, dd in (("all", d), ("non_identity", d[~d["identity"]])):
                rng = np.random.default_rng(seed)
                res[subset] = {}
                for cls in ("overall", *CLASSES[:3]):
                    x = dd if cls == "overall" else dd[dd["class_code"] == cls]
                    if len(x) == 0:
                        continue
                    g = group_stats(x)
                    res[subset][cls] = {**summarize(g), **boot_ci(g, rng)}
            out.setdefault(model, {})[variant] = res
    return out


def verdict(stats: dict) -> dict:
    """ "Moves the fingerprint" for a model if mean P(no tumor) rises with a CI excluding 0 for at least one variant (all tumor images)."""
    by_model = {}
    for model, v in stats.items():
        ok = {var: bool(r["all"]["overall"]["delta_mean_p_no_ci95"][0] > 0) for var, r in v.items()}
        by_model[model] = {"rises_with_ci_excluding_0": ok, "moves": any(ok.values())}
    moves = all(m["moves"] for m in by_model.values())
    return {
        "by_model": by_model,
        "verdict": "counterfactual moves the fingerprint"
        if moves
        else "counterfactual does NOT move the fingerprint (mean P(no tumor) does not rise with a CI excluding 0 for at least one variant in both models)",
    }


def main() -> None:
    cfg = load_config("configs/preprocess.yaml")
    cf = cfg["data"]["resolution_reference"]["counterfactual"]
    target = int(cf["target_side"])
    variants = {"A1": cf["variants"]["A1"]["jpeg_quality"], "A2": cf["variants"]["A2"]["jpeg_quality"]}
    folds = load_folds()
    meta = pd.read_parquet(repo_path(cfg["paths"]["metadata_parquet"])).set_index("basename")
    dev = dev_table(
        load_table(cfg, "zeroed"), cfg
    )  # cached zeroed-image probe features, dev rows only, fold checked vs folds.csv
    assert (
        set(dev["basename"]) == set(folds["basename"])
        and (meta.loc[dev["basename"], "role"].astype(str) == "dev").all()
    )
    y = (dev["class_code"] == "no").to_numpy().astype(int)
    tum = dev[dev["class_code"] != "no"]
    tmeta = meta.loc[tum["basename"]].reset_index()
    ft = build_features(tmeta, cfg, target, variants)
    assert (ft["basename"].to_numpy() == tum["basename"].to_numpy()).all()
    # consistency: in-memory features of the standard image == cached table features (same pipeline, same PNG compression)
    ref = tum[TEX_COLS].to_numpy(float)
    mine = ft[[f"standard__{c}" for c in TEX_COLS]].to_numpy(float)
    feat_dev = float(np.nanmax(np.abs(ref - mine) / (np.abs(ref) + 1e-9)))
    assert feat_dev < 1e-6, f"in-memory standard features differ from the cached table (max rel diff {feat_dev})"
    group = folds.set_index("basename").loc[tum["basename"], "split_group"].to_numpy()
    dev_group = folds.set_index("basename").loc[dev["basename"], "split_group"].to_numpy()
    rows = []
    X_all = dev[TEX_COLS].astype(float)
    for k in range(5):
        tr = (dev["fold"] != k).to_numpy()
        vi = np.flatnonzero((tum["fold"] == k).to_numpy())
        assert tr.sum() + (dev["fold"] == k).sum() == len(dev) and not (set(dev_group[tr]) & set(group[vi])), (
            "split_group spans train and validation (L3)"
        )
        for model in MODELS:
            pipe = make_probe(model, X_all).fit(X_all[tr], y[tr])  # fitted on training folds only (L4)
            col = list(pipe.classes_).index(1)
            p = {
                v: pipe.predict_proba(
                    ft.iloc[vi][[f"{v}__{c}" for c in TEX_COLS]].rename(columns=lambda s: s.split("__")[1])
                )[:, col]
                for v in VERSIONS
            }
            for variant in ("A1", "A2"):
                rows.append(
                    pd.DataFrame(
                        {
                            "model": model,
                            "variant": variant,
                            "fold": k,
                            "basename": tum["basename"].to_numpy()[vi],
                            "class_code": tum["class_code"].to_numpy()[vi],
                            "group": group[vi],
                            "identity": ft["identity"].to_numpy()[vi],
                            "p_std": p["standard"],
                            "p_var": p[variant],
                        }
                    )
                )
    pred = pd.concat(rows, ignore_index=True)
    assert pred.groupby(["model", "variant"])["basename"].nunique().eq(len(tum)).all() and set(pred["basename"]) <= set(
        folds["basename"]
    )
    stats = evaluate(pred)
    v = verdict(stats)
    pred.to_parquet(repo_path(OUT_PRED), index=False)
    metrics = {
        "rows_used": "dev tumor images only (load_folds()); fold k predicted by a probe fitted on dev folds != k",
        "probe": "(iv) resampling/texture features, binary tumor vs no-tumor, HGB and LR (probes.make_probe), zeroed images",
        "target_side_px": target,
        "variants": {
            "A1": "raw -> crop+pad -> INTER_AREA to target -> 256 -> zeroing d=10",
            "A2": "A1 with JPEG q90 round trip at target size",
        },
        "decision_threshold_p_no_tumor": THRESH,
        "flip_definition": "predicted tumor under standard (P<0.5) and no tumor under the variant (P>=0.5), share of images predicted tumor under standard",
        "bootstrap": {"unit": "split_group", "n_resamples": N_BOOT, "seed": 42},
        "n_tumor_dev": int(len(tum)),
        "identity_share_overall": float(ft["identity"].mean()),
        "n_identity": int(ft["identity"].sum()),
        "feature_consistency_max_rel_diff_vs_cached_table": feat_dev,
        "max_abs_pixel_diff_A1_vs_standard": {
            "median": float(ft["max_abs_diff_A1"].median()),
            "max": int(ft["max_abs_diff_A1"].max()),
        },
        "results": stats,
        "verdict": v["verdict"],
        "verdict_detail": v["by_model"],
    }
    write_metrics_json(
        repo_path(OUT_JSON),
        run_id=RUN_ID,
        phase=2,
        task="PRB",
        cfg=cfg,
        metrics=metrics,
        artifacts=[OUT_JSON, OUT_PRED],
        split="dev (5 folds, tumor images)",
    )
    print("VERDICT:", v["verdict"])
    for m in MODELS:
        for var in ("A1", "A2"):
            o = stats[m][var]["all"]["overall"]
            print(
                m,
                var,
                f"P(no) {o['mean_p_no_standard']:.3f} -> {o['mean_p_no_variant']:.3f}  delta {o['delta_mean_p_no']:+.4f} CI {o['delta_mean_p_no_ci95']}  flip {o['flip_rate']} CI {o['flip_rate_ci95']}",
            )
    print("identity share", metrics["identity_share_overall"])


if __name__ == "__main__":
    main()
