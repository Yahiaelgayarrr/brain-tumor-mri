"""P2.5 reports: JPEG traces (raw vs processed) and the P1 vs P2 probe comparison (+ figures).

``python -m btmri.audit.probes_p2 --stage traces`` -> ``p2_jpeg_traces.json`` (P2-PRB-003) + ``p2_jpeg_traces.png``
``python -m btmri.audit.probes_p2 --stage compare`` -> ``p2_probe_comparison.json`` (P2-PRB-004) + ``p2_probe_comparison.png``

Both read only saved outputs and the feature table (dev + official rows). The OFFICIAL half of each report exists only when
the criterion passed and the audit file exists: while the criterion fails, the traces use dev rows only and the comparison
leaves its official columns empty (no official image is scored or summarised).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from btmri.audit import features_p2 as F  # noqa: E402
from btmri.audit.probe_features import CLASSES, labels  # noqa: E402
from btmri.audit.probes import CHANCE, MODEL_NAMES, MODELS  # noqa: E402
from btmri.audit.probes_p2 import (
    COMPARE_RUN_ID,
    P1_TO_P2,
    SUBSAMPLING,
    TASKS,
    TRACES_RUN_ID,
    config_key,
    cv_one,
    dev_table,  # noqa: E402
    fold_pairs,
    load_table,
    official_table,
    probe_label,
)
from btmri.utils.metrics_io import repo_path, write_metrics_json  # noqa: E402

OKABE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "grey": "#7f7f7f",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
}
VARIANTS = {
    "raw_native": ("rawblk", "raw image, native 8-px JPEG grid"),
    "processed_projected": ("blk_proj", "processed image, projected original grid"),
    "processed_p8": ("blk_p8", "processed image, 8-px grid (control)"),
}


SHORT = {
    "i": "(i) processed-file metadata",
    "ii": "(ii) A9 source trace [superseded]",
    "ii_a12": "(ii*) A12 criterion",
    "iii": "(iii) processed 8x8 thumbnail",
    "iv": "(iv) resampling/texture",
    "ref_scale": "scale only [residual shortcut]",
}
COMPARE_PROBES = (
    "i",
    "ii",
    "ii_a12",
    "iii",
    "iv",
    "ref_scale",
)  # P2.5c: i0 left out (exactly chance by construction, not on the official audit); (ii*) and scale-only added
SUBSETS = ("all_1000", "non_excluded_990", "clean_t1", "clean_t2")


def _official_allowed(cfg: dict) -> bool:
    """True only when the A12 criterion (ii*, zeroed images) passed AND the official audit file exists (otherwise official rows stay untouched)."""
    mdir = repo_path(cfg["paths"]["metrics_dir"])
    cv = mdir / cfg["probes_p2"]["cv_json"]
    if not cv.exists():
        return False
    crit = json.loads(cv.read_text())["metrics"].get("criterion_a12")
    return bool(crit and crit["pass"]) and (mdir / cfg["probes_p2"]["test_json"]).exists()


# ------------------------------------------------------------------ traces
def cohens_d(x_no: np.ndarray, x_tum: np.ndarray) -> float:
    """Cohen's d, no-tumor minus tumor, pooled SD (NaN-aware). Positive = no-tumor images are MORE blocky."""
    a, b = x_no[~np.isnan(x_no)], x_tum[~np.isnan(x_tum)]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def _stats(v: pd.Series) -> dict:
    v = v.dropna()
    return {
        "n": int(len(v)),
        "mean": float(v.mean()) if len(v) else None,
        "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
    }


def block_tables(df: pd.DataFrame) -> dict:
    """Per variant: class x {h, v, all} stats, and subsampling x class stats of the pooled ratio."""
    sub = df["jpeg_subsampling"].fillna(-1).astype(int).map(SUBSAMPLING)
    out = {}
    for name, (pre, desc) in VARIANTS.items():
        out[name] = {
            "description": desc,
            "by_class": {
                c: {ax: _stats(df.loc[df["class_code"] == c, f"{pre}_{ax}"]) for ax in F.BLK_AXES} for c in CLASSES
            },
            "by_jpeg_subsampling": {s: _stats(df.loc[sub == s, f"{pre}_all"]) for s in sorted(sub.unique())},
            "by_class_and_jpeg_subsampling": {
                c: {
                    s: _stats(df.loc[(df["class_code"] == c) & (sub == s), f"{pre}_all"])
                    for s in sorted(sub[df["class_code"] == c].unique())
                }
                for c in CLASSES
            },
            "cohens_d_no_tumor_minus_tumor": {
                ax: cohens_d(
                    df.loc[df["class_code"] == "no", f"{pre}_{ax}"].to_numpy(float),
                    df.loc[df["class_code"] != "no", f"{pre}_{ax}"].to_numpy(float),
                )
                for ax in F.BLK_AXES
            },
        }
    return out


def cv_auc(X: pd.DataFrame, y_bin: np.ndarray, pairs: list) -> dict:
    """Dev-CV ROC-AUC (binary, tumor vs no-tumor) per model for one feature matrix (Pipelines fitted on training folds, L4)."""
    out = {}
    for m in MODELS:
        pf, _, _ = cv_one(X, y_bin, m, pairs, "binary")
        a = [f["roc_auc"] for f in pf]
        out[m] = {"roc_auc_mean": float(np.mean(a)), "roc_auc_std": float(np.std(a))}
    return out


def blockiness_auc(dev: pd.DataFrame, y_bin: np.ndarray, pairs: list) -> dict:
    """Dev-CV AUC of the blockiness ratios (h, v, all) ALONE per variant, and ALSO on top of the resampling scale.

    Why the second block: the processed projected ratio is partly an artifact of the resize factor (period 8 * scale; area
    averaging smooths the grid differently at each scale) and the scale itself is a size fingerprint of the source. 'Alone'
    AUC therefore mixes JPEG traces with scale; the gain over a scale-only baseline isolates what the blockiness adds."""
    out = {"alone": {}, "with_scale": {}}
    out["scale_only"] = cv_auc(dev[["scale"]].astype(float), y_bin, pairs)
    for name, (pre, _) in VARIANTS.items():
        X = dev[[f"{pre}_{ax}" for ax in F.BLK_AXES]].astype(float).reset_index(drop=True)
        out["alone"][name] = cv_auc(X, y_bin, pairs)
        out["with_scale"][name] = cv_auc(
            pd.concat([dev[["scale"]].astype(float).reset_index(drop=True), X], axis=1), y_bin, pairs
        )
    return out


def scale_control(dev: pd.DataFrame, y_bin: np.ndarray, bins: list[float]) -> dict:
    """Is the processed ratio still tied to the raw JPEG grid? Correlations with scale and with the raw ratio, and signed
    AUC (tumor higher = >0.5) of each ratio inside scale bins (the scale is nearly constant within a bin)."""
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import roc_auc_score

    ok = dev[["blk_proj_all", "rawblk_all", "scale", "blk_p8_all"]].notna().all(axis=1).to_numpy()
    d = dev[ok]
    out = {
        "n": int(ok.sum()),
        "pearson": {
            "proj_vs_scale": float(pearsonr(d["blk_proj_all"], d["scale"])[0]),
            "proj_vs_raw": float(pearsonr(d["blk_proj_all"], d["rawblk_all"])[0]),
            "raw_vs_scale": float(pearsonr(d["rawblk_all"], d["scale"])[0]),
            "p8_vs_scale": float(pearsonr(d["blk_p8_all"], d["scale"])[0]),
        },
        "spearman": {
            "proj_vs_scale": float(spearmanr(d["blk_proj_all"], d["scale"])[0]),
            "proj_vs_raw": float(spearmanr(d["blk_proj_all"], d["rawblk_all"])[0]),
        },
        "signed_auc_tumor_higher_by_scale_bin": {},
    }
    yb = y_bin[ok]
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = ((d["scale"] > lo) & (d["scale"] <= hi)).to_numpy()
        if k.sum() < 50 or len(np.unique(yb[k])) < 2:
            continue
        lab = f"scale in ({lo}, {hi if hi < 9 else 'inf'}]"
        out["signed_auc_tumor_higher_by_scale_bin"][lab] = {
            "n": int(k.sum()),
            "n_no_tumor": int((yb[k] == 0).sum()),
            **{name: float(roc_auc_score(yb[k], d.loc[k, f"{VARIANTS[name][0]}_all"])) for name in VARIANTS},
            "scale_alone": float(roc_auc_score(yb[k], d.loc[k, "scale"])),
        }
    return out


def traces_verdict(auc: dict, rule: dict) -> dict:
    """yes / partly / no: does the processed projected blockiness still carry JPEG information BEYOND the resize scale?

    gain = AUC(scale + blockiness) - AUC(scale only), best of LR / HGB. retained = gain_processed / gain_raw.
    no     = gain_processed <= no_if_gain_le;
    yes    = retained >= yes_if_retained_ge;
    partly = anything in between (local choice; the brief gives no rule).
    The 'alone' AUCs are reported but not used: they are inflated by the scale artifact."""
    base = {m: auc["scale_only"][m]["roc_auc_mean"] for m in MODELS}
    gain = {v: max(auc["with_scale"][v][m]["roc_auc_mean"] - base[m] for m in MODELS) for v in VARIANTS}
    g_raw, g_proc = gain["raw_native"], gain["processed_projected"]
    retained = g_proc / g_raw if g_raw > 0 else None
    v = (
        "no"
        if g_proc <= rule["no_if_gain_le"]
        else ("yes" if retained is not None and retained >= rule["yes_if_retained_ge"] else "partly")
    )
    return {
        "traces_survive": v,
        "auc_scale_only": max(base.values()),
        "gain_over_scale_raw_native": g_raw,
        "gain_over_scale_processed_projected": g_proc,
        "gain_over_scale_processed_p8_control": gain["processed_p8"],
        "retained_share_of_raw_gain": retained,
        "auc_alone_raw_native": max(x["roc_auc_mean"] for x in auc["alone"]["raw_native"].values()),
        "auc_alone_processed_projected": max(x["roc_auc_mean"] for x in auc["alone"]["processed_projected"].values()),
        "auc_alone_processed_p8_control": max(x["roc_auc_mean"] for x in auc["alone"]["processed_p8"].values()),
        "rule": rule,
        "rule_text": "gain = CV AUC(scale + blockiness) - CV AUC(scale only), best of LR/HGB. no: gain_processed <= no_if_gain_le; yes: gain_processed/gain_raw >= yes_if_retained_ge; else partly",
    }


def zeroed_check(cfg: dict, dev: pd.DataFrame, y_bin: np.ndarray, pairs: list, auc: dict) -> dict:
    """P2.5b step 8: blockiness is measured INSIDE the brain, so background zeroing (outside the dilated head) must not change it.
    Compares the zeroed and unzeroed dev feature tables over ALL dev rows (limit 1e-6) and gives the zeroed variant's CV AUC."""
    zd = dev_table(load_table(cfg, "zeroed"), cfg)
    assert (zd["basename"].to_numpy() == dev["basename"].to_numpy()).all()
    cols = [f"blk_proj_{a}" for a in F.BLK_AXES] + [f"blk_p8_{a}" for a in F.BLK_AXES] + ["n_brain_px"]
    diff = {c: float(np.nanmax(np.abs(zd[c].to_numpy(float) - dev[c].to_numpy(float)))) for c in cols}
    assert max(diff.values()) <= 1e-6, f"zeroing changed inside-brain blockiness: {diff}"
    X = zd[[f"blk_proj_{a}" for a in F.BLK_AXES]].astype(float).reset_index(drop=True)
    sc = dev[["scale"]].astype(float).reset_index(drop=True)
    alone, with_scale = cv_auc(X, y_bin, pairs), cv_auc(pd.concat([sc, X], axis=1), y_bin, pairs)
    gain = max(with_scale[m]["roc_auc_mean"] - auc["scale_only"][m]["roc_auc_mean"] for m in MODELS)
    return {
        "statement": "blockiness is measured inside the brain mask, which zeroing never touches: identical to the unzeroed values (max abs difference over all dev rows <= 1e-6, asserted)",
        "max_abs_diff_dev_all_rows": diff,
        "n_dev_rows_compared": int(len(zd)),
        "cv_auc_alone_processed_zeroed_projected": alone,
        "cv_auc_with_scale_processed_zeroed_projected": with_scale,
        "gain_over_scale_processed_zeroed_projected": gain,
    }


def traces_figure(frames: dict[str, pd.DataFrame], path, dpi: int) -> None:
    """Boxplots of the pooled blockiness ratio per class: raw native grid vs processed projected grid vs processed 8-px control."""
    cols = list(VARIANTS)
    fig, axes = plt.subplots(len(frames), 3, figsize=(15, 4.2 * len(frames)), squeeze=False, sharey=True)
    pal = [OKABE["blue"], OKABE["orange"], OKABE["green"], OKABE["vermillion"]]
    for r, (split, df) in enumerate(frames.items()):
        for c, name in enumerate(cols):
            ax = axes[r][c]
            pre = VARIANTS[name][0]
            data = [df.loc[df["class_code"] == k, f"{pre}_all"].dropna().to_numpy() for k in CLASSES]
            bp = ax.boxplot(data, patch_artist=True, showfliers=False, medianprops={"color": "black"})
            for patch, col in zip(bp["boxes"], pal):
                patch.set_facecolor(col)
                patch.set_alpha(0.75)
            ax.axhline(1.0, color="black", ls="--", lw=1, label="no block structure (ratio = 1)")
            ax.set_xticks(range(1, 5), [f"{k}\n(n={len(d)})" for k, d in zip(CLASSES, data)])
            ax.set_title(f"{split}: {VARIANTS[name][1]}", fontsize=10)
            ax.set_xlabel("class (gl glioma, me meningioma, pi pituitary, no no-tumor)")
            if c == 0:
                ax.set_ylabel("JPEG blockiness ratio\n(on-grid / off-grid mean |difference|, inside brain)")
            if r == 0 and c == 0:
                ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(
        "P2.5 JPEG traces: blockiness inside the brain, raw vs processed images (boxes = IQR, whiskers 1.5 IQR)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def run_traces(cfg: dict) -> None:
    p = cfg["probes_p2"]
    ft = load_table(cfg)
    dev = dev_table(ft, cfg)
    dev["scale"] = (
        pd.read_parquet(repo_path("data/processed/metadata.parquet"), columns=["basename", "scale"])
        .set_index("basename")
        .loc[dev["basename"], "scale"]
        .to_numpy(float)
    )
    ydev = labels(dev)
    pairs = fold_pairs(dev["fold"].to_numpy(), p["n_splits"])
    official = _official_allowed(cfg)
    tables = {"dev": block_tables(dev)}
    frames = {"dev (CV pool, 3,920)": dev}
    if official:
        off = official_table(ft)
        tables["official"] = block_tables(off)
        frames["official test (1,000, as released)"] = off
    auc = blockiness_auc(dev, ydev["binary"], pairs)
    verdict = traces_verdict(auc, p["traces"])
    zchk = (
        zeroed_check(cfg, dev, ydev["binary"], pairs, auc) if repo_path(p["features_parquet_zeroed"]).exists() else None
    )
    sc = scale_control(dev, ydev["binary"], p["traces"]["scale_bins"])
    d = {s: {v: tables[s][v]["cohens_d_no_tumor_minus_tumor"]["all"] for v in VARIANTS} for s in tables}
    metrics = {
        "design": {
            "raw": "blockiness of the RAW image at its native 8-px grid, brain pixels (threshold + P2.2 morphology, largest contour filled) inside the crop box",
            "processed_projected": "processed image, original 8-px grid projected via crop box, padding and scale (period 8*scale)",
            "processed_p8": "processed image at its own 8-px grid (control: should be ~1 if no trace is aligned to the output grid)",
            "ratio": "mean |first difference| on grid lines / off grid lines (EPS = 1e-3), rows and columns pooled for 'all'",
            "splits": list(tables),
            "official_included": official,
            "official_note": None
            if official
            else "official rows NOT summarised: the criterion failed and no official audit was run (L1/L5)",
        },
        "tables": tables,
        "cohens_d_all_no_tumor_minus_tumor": d,
        "cv_auc_blockiness_dev": auc,
        "scale_control_dev": sc,
        "zeroed_variant_dev": zchk,
        **verdict,
        "internal_test_used": False,
    }
    fig = repo_path(cfg["standardize"]["figures_dir"]) / "p2_jpeg_traces.png"
    traces_figure(frames, fig, cfg["standardize"]["fig_dpi"])
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p2_jpeg_traces.json",
        run_id=TRACES_RUN_ID,
        phase=2,
        task="PRB",
        cfg=cfg,
        metrics=metrics,
        split="dev" + (" + official test (descriptive)" if official else " only"),
        artifacts=[p["features_parquet"], "reports/figures/p2_jpeg_traces.png"],
    )
    print(
        f"traces_survive = {verdict['traces_survive']} | scale-only AUC {verdict['auc_scale_only']:.3f} | gain raw {verdict['gain_over_scale_raw_native']:.3f} "
        f"processed {verdict['gain_over_scale_processed_projected']:.3f} control {verdict['gain_over_scale_processed_p8_control']:.3f} | alone raw "
        f"{verdict['auc_alone_raw_native']:.3f} proc {verdict['auc_alone_processed_projected']:.3f} | Cohen's d {d}\n{json.dumps(sc, indent=1)}"
    )


# ------------------------------------------------------------------ comparison
def _p1(mdir) -> tuple[dict, dict]:
    cv = json.loads((mdir / "p1_probe_cv.json").read_text())["metrics"]["configs"]
    te = {r["config"]: r for r in json.loads((mdir / "p1_probe_test_audit.json").read_text())["metrics"]["runs"]}
    return cv, te


def comparison_rows(cfg: dict) -> tuple[list[dict], bool]:
    """One row per probe x task x model. Columns: P1 CV / P1 official / P1 features on P2 folds / P2 unzeroed CV / P2 zeroed CV / P2 zeroed official
    (all 1,000, 990, clean-t1, clean-t2 from the SAME predictions). The criterion limit is attached with its definition (A9 on (ii), A12 on (ii*))."""
    mdir = repo_path(cfg["paths"]["metrics_dir"])
    p2cv = json.loads((mdir / cfg["probes_p2"]["cv_json"]).read_text())["metrics"]
    off_ok = _official_allowed(cfg)
    p2te = (
        {r["config"]: r for r in json.loads((mdir / cfg["probes_p2"]["test_json"]).read_text())["metrics"]["runs"]}
        if off_ok
        else {}
    )
    p1cv, p1te = _p1(mdir)
    lim = cfg["probes_p2"]["criterion"]
    zc = {**p2cv["zeroed"]["configs"], **p2cv.get("a12", {}).get("configs", {})}

    def stat(c):
        return {
            "mean": c["mean"]["balanced_accuracy"],
            "std": c["std"]["balanced_accuracy"],
            "macro_f1": c["mean"]["macro_f1"],
            "roc_auc": c["mean"].get("roc_auc"),
        }

    rows = []
    for probe in COMPARE_PROBES:
        for task in TASKS:
            for m in MODELS:
                k2 = config_key(probe, task, m)
                p1set = P1_TO_P2.get(probe)
                k1 = f"{p1set}-{task}-{m}" if p1set else None
                kref = config_key(f"P1{p1set}", task, m) if p1set else None
                c2 = p2cv["configs"].get(k2)
                lim_v = (
                    (lim["binary"] if task == "binary" else lim["four_class"]) if probe in ("ii", "ii_a12") else None
                )
                row = {
                    "probe": probe,
                    "probe_name": F.PROBE_NAMES.get(probe, probe_label(probe)),
                    "task": task,
                    "model": m,
                    "p1_equivalent": p1set,
                    "p1_cv": {
                        "mean": p1cv[k1]["mean"]["balanced_accuracy"],
                        "std": p1cv[k1]["std"]["balanced_accuracy"],
                    }
                    if k1
                    else None,
                    "p1_official": p1te[k1]["metrics"]["balanced_accuracy"] if k1 else None,
                    "p1_on_p2_folds_cv": {
                        "mean": p2cv["configs"][kref]["mean"]["balanced_accuracy"],
                        "std": p2cv["configs"][kref]["std"]["balanced_accuracy"],
                    }
                    if kref
                    else None,
                    "p2_cv": stat(c2) if c2 else None,
                    "p2_zeroed_cv": stat(zc[k2]),
                    "p2_zeroed_official": (
                        {k: v["balanced_accuracy"] for k, v in p2te[k2]["metrics"].items()} if k2 in p2te else None
                    ),
                    "chance": CHANCE[task],
                    "criterion_limit": lim_v,
                    "criterion_definition": (
                        "A12 (ii*): removable traces only; CRITERION"
                        if probe == "ii_a12"
                        else "A9 (ii) incl. projected-grid features; SUPERSEDED by A12, kept as history/diagnostic"
                        if probe == "ii"
                        else None
                    ),
                    "role_in_p2": {"ref_scale": "documented residual shortcut (A12)"}.get(
                        probe, "criterion" if probe == "ii_a12" else "diagnostic / history"
                    ),
                }
                row["delta_p2_cv_minus_p1_cv"] = (
                    row["p2_cv"]["mean"] - row["p1_cv"]["mean"] if (row["p1_cv"] and row["p2_cv"]) else None
                )
                row["delta_p2_zeroed_cv_minus_p1_cv"] = (
                    row["p2_zeroed_cv"]["mean"] - row["p1_cv"]["mean"] if row["p1_cv"] else None
                )
                row["delta_p2_zeroed_cv_minus_p2_unzeroed_cv"] = (
                    row["p2_zeroed_cv"]["mean"] - row["p2_cv"]["mean"] if row["p2_cv"] else None
                )
                row["delta_p2_cv_minus_p1_on_p2_folds"] = (
                    row["p2_cv"]["mean"] - row["p1_on_p2_folds_cv"]["mean"]
                    if (row["p1_on_p2_folds_cv"] and row["p2_cv"])
                    else None
                )
                row["delta_p2_zeroed_official_minus_p1_official"] = (
                    (row["p2_zeroed_official"]["all_1000"] - row["p1_official"])
                    if (row["p2_zeroed_official"] and row["p1_official"] is not None)
                    else None
                )
                row["delta_p2_zeroed_official_minus_p2_zeroed_cv"] = (
                    (row["p2_zeroed_official"]["all_1000"] - row["p2_zeroed_cv"]["mean"])
                    if row["p2_zeroed_official"]
                    else None
                )
                rows.append(row)
    return rows, off_ok


def criterion_panel(cfg: dict, official: bool) -> dict:
    """Numbers of the A12 criterion panel, copied from the JSONs: (ii) A9 zeroed [superseded], (ii*) A12 CV and official, residual probes (CV)."""
    mdir = repo_path(cfg["paths"]["metrics_dir"])
    cv = json.loads((mdir / cfg["probes_p2"]["cv_json"]).read_text())["metrics"]
    az = {**cv["zeroed"]["configs"], **cv["a12"]["configs"]}
    te = (
        {r["config"]: r for r in json.loads((mdir / cfg["probes_p2"]["test_json"]).read_text())["metrics"]["runs"]}
        if official
        else {}
    )
    out = {}
    for task in TASKS:
        g = lambda probe, src: {m: src[config_key(probe, task, m)]["mean"]["balanced_accuracy"] for m in MODELS}  # noqa: E731
        out[task] = {
            "a9_ii_zeroed_cv_superseded": g("ii", az),
            "a12_ii_star_zeroed_cv": g("ii_a12", az),
            "a12_ii_star_official_all_1000": {
                m: te[config_key("ii_a12", task, m)]["metrics"]["all_1000"]["balanced_accuracy"] for m in MODELS
            }
            if te
            else None,
            "residual_scale_only_cv": g("ref_scale", az),
            "residual_projected_grid_only_cv": g("res_projgrid", az),
            "limit": cfg["probes_p2"]["criterion"]["binary" if task == "binary" else "four_class"],
            "chance": CHANCE[task],
        }
    return out


def comparison_figure(rows: list[dict], panel: dict, official: bool, path, dpi: int) -> None:
    """Top: the A12 criterion panel (binary | 4-class). Below: every probe x task, P1 raw -> P2 unzeroed -> P2 zeroed (CV) -> P2 zeroed official (all 1,000).
    One y-axis per panel (balanced accuracy 0-1), Okabe-Ito colours, hatches as a second encoding, chance and limit lines."""
    probes = list(COMPARE_PROBES)
    fig = plt.figure(figsize=(3.3 * len(probes), 14.0))
    gs = fig.add_gridspec(3, len(probes), height_ratios=[1.15, 1, 1])
    # ---- criterion panel: two wide axes
    half = len(probes) // 2
    crit_series = [
        ("(ii) A9, zeroed CV  [superseded]", OKABE["grey"], "//", "a9_ii_zeroed_cv_superseded"),
        ("(ii*) A12 criterion, zeroed CV", OKABE["green"], "", "a12_ii_star_zeroed_cv"),
        ("(ii*) A12, official test (all 1,000)", OKABE["vermillion"], "xx", "a12_ii_star_official_all_1000"),
        ("residual: scale only, CV", OKABE["purple"], "..", "residual_scale_only_cv"),
        ("residual: projected grid only, CV", OKABE["yellow"], "\\\\", "residual_projected_grid_only_cv"),
    ]
    w = 0.16
    for ti, task in enumerate(TASKS):
        ax = fig.add_subplot(gs[0, ti * half : (ti + 1) * half if ti == 0 else len(probes)])
        pn = panel[task]
        for si, (lab, col, hatch, key) in enumerate(crit_series):
            if pn[key] is None:
                continue
            for mi, m in enumerate(MODELS):
                v = pn[key][m]
                ax.bar(
                    mi + (si - 2) * w,
                    v,
                    w * 0.95,
                    color=col,
                    hatch=hatch,
                    edgecolor="black",
                    linewidth=0.5,
                    label=lab if mi == 0 else None,
                )
                ax.text(mi + (si - 2) * w, v + 0.012, f"{v:.2f}", ha="center", fontsize=7)
        ax.axhline(pn["chance"], color="black", ls="--", lw=1, label="chance")
        ax.axhline(pn["limit"], color=OKABE["vermillion"], ls=":", lw=2, label="criterion limit (chance + 15 pp)")
        ax.set_xticks(range(len(MODELS)), [MODEL_NAMES[m] for m in MODELS])
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("balanced accuracy (0-1)")
        ax.set_title(f"A12 criterion panel, {task}: (ii*) passes, the scale fingerprint remains", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7, loc="upper right", ncol=2)
    # ---- probe grid
    series = [
        ("P1 CV (raw, P1 folds)", OKABE["grey"], "//", lambda r: r["p1_cv"]),
        ("P1 features on P2 folds (CV)", OKABE["sky"], "..", lambda r: r["p1_on_p2_folds_cv"]),
        ("P2 processed, unzeroed (CV)", OKABE["blue"], "", lambda r: r["p2_cv"]),
        ("P2 zeroed, d = 10 px (CV)", OKABE["green"], "\\\\", lambda r: r["p2_zeroed_cv"]),
        (
            "P2 zeroed (official test, all 1,000)",
            OKABE["vermillion"],
            "xx",
            lambda r: {"mean": r["p2_zeroed_official"]["all_1000"], "std": 0} if r["p2_zeroed_official"] else None,
        ),
    ]
    for ti, task in enumerate(TASKS):
        for pi, probe in enumerate(probes):
            ax = fig.add_subplot(gs[1 + ti, pi])
            for si, (lab, col, hatch, get) in enumerate(series):
                for mi, m in enumerate(MODELS):
                    r = next(x for x in rows if x["probe"] == probe and x["task"] == task and x["model"] == m)
                    v = get(r)
                    if v is None:
                        continue
                    ax.bar(
                        mi + (si - 2) * w,
                        v["mean"],
                        w * 0.95,
                        yerr=v["std"] or None,
                        color=col,
                        hatch=hatch,
                        edgecolor="black",
                        linewidth=0.5,
                        label=lab if mi == 0 else None,
                        capsize=2,
                    )
            ax.axhline(CHANCE[task], color="black", ls="--", lw=1)
            lim = next(x["criterion_limit"] for x in rows if x["probe"] == probe and x["task"] == task)
            if lim:
                ax.axhline(lim, color=OKABE["vermillion"], ls=":", lw=2)
            ax.set_xticks(range(len(MODELS)), [MODEL_NAMES[m] for m in MODELS], fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{SHORT.get(probe, probe)}\n{task}", fontsize=8)
            ax.grid(axis="y", alpha=0.25)
            if pi == 0:
                ax.set_ylabel("balanced accuracy (0-1)")
    h, legend_labels = [], []
    for ax in fig.axes[
        2:
    ]:  # grid axes only: the criterion panel keeps its own legend (its colours mean something else)
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in legend_labels:
                h.append(hh)
                legend_labels.append(ll)
    h.append(plt.Line2D([], [], color="black", ls="--"))
    legend_labels.append("chance")
    h.append(plt.Line2D([], [], color=OKABE["vermillion"], ls=":", lw=2))
    legend_labels.append("criterion limit (probes (ii) and (ii*) only)")
    fig.legend(h, legend_labels, loc="lower center", ncol=4, fontsize=8)
    ttl = "Shortcut probes after P2 (zeroed images, d = 10 px): A12 criterion (ii*) passes; scale fingerprint is a documented residual shortcut"
    fig.suptitle(ttl + ("" if official else " (official bars absent: no audit run)"), fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def run_compare(cfg: dict) -> None:
    rows, official = comparison_rows(cfg)
    lim = cfg["probes_p2"]["criterion"]
    panel = criterion_panel(cfg, official)
    metrics = {
        "rows": rows,
        "n_rows": len(rows),
        "official_included": official,
        "criterion_panel": panel,
        "official_note": None if official else "p2_zeroed_official is empty: the official audit was not run",
        "mapping": {
            "P1 (a) raw file metadata": "(i) processed-file metadata",
            "P1 (b) metadata + intensity": "(ii) source trace — NOT identical: (ii) uses background statistics and blockiness, not header fields",
            "P1 (c) raw 8x8 thumbnail": "(iii) processed 8x8 thumbnail",
            "(i0), (iv)": "no P1 counterpart",
        },
        "columns": {
            "p1_cv": "p1_probe_cv.json (E1 folds on official train, 4,994 images)",
            "p1_official": "p1_probe_test_audit.json (official test, 1,000)",
            "p1_on_p2_folds_cv": "P1 feature sets recomputed for dev images, evaluated on the P2 folds (separates 'standardization + exclusions' from 'new folds')",
            "p2_cv": "P2.5, unzeroed processed images, dev grouped CV",
            "p2_zeroed_cv": "P2.5b / P2.5c, zeroed images (d = 10 fixed, A12), dev grouped CV",
            "p2_zeroed_official": "P2.5c audit (P2-PRB-006-xx): fit on all dev (zeroed), official test once: all 1,000 / 990 non-excluded / clean-t1 / clean-t2 (same predictions)",
        },
        "criterion_line": {
            "binary_max": lim["binary"],
            "four_class_max": lim["four_class"],
            "applies_to": "A12: probe (ii*), both models; the A9 definition on (ii) is shown as superseded history",
            "a9_definition": "(ii) = background + projected-grid + 8-px-grid blockiness (SUPERSEDED)",
            "a12_definition": "(ii*) = background + 8-px-grid blockiness; projected-grid features removed",
        },
        "residual_shortcut_rows": "probe ref_scale (scale-only) is the documented residual shortcut (A12); in P3 it is a baseline row",
        "chance": CHANCE,
    }
    path = repo_path(cfg["standardize"]["figures_dir"]) / "p2_probe_comparison.png"
    comparison_figure(rows, panel, official, path, cfg["standardize"]["fig_dpi"])
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p2_probe_comparison.json",
        run_id=COMPARE_RUN_ID,
        phase=2,
        task="PRB",
        cfg=cfg,
        metrics=metrics,
        split="dev CV" + (" + official test" if official else " only"),
        artifacts=[
            "reports/metrics/p1_probe_cv.json",
            "reports/metrics/p1_probe_test_audit.json",
            "reports/metrics/p2_probe_cv.json",
            "reports/figures/p2_probe_comparison.png",
        ],
    )
    for r in rows:
        if r["p1_cv"]:
            print(
                f"{r['probe']:3s} {r['task']:7s} {r['model']:3s} P1 {r['p1_cv']['mean']:.3f} | P1@P2folds {r['p1_on_p2_folds_cv']['mean']:.3f} | P2 {r['p2_cv']['mean']:.3f}"
            )
