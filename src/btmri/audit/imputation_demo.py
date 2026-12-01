"""P1.4 step 3: imputation DEMONSTRATION on simulated MCAR. ``python -m btmri.audit.imputation_demo``
-> reports/metrics/p1_imputation_demo.json (run P1-AUD-012) and reports/figures/p1_imputation_demo.png

DEMONSTRATION on simulated MCAR — the real metadata has 0 true missing values (D-003 rule 2).
Why: the rubric asks to compare mean / median / KNN imputation. Since nothing is truly missing, we hide known cells at random
(MCAR = missing completely at random), impute them back and score ONLY the hidden cells, so the comparison is honest.
Train rows only; each method is a scikit-learn Pipeline (StandardScaler -> imputer) and predictions are mapped back to the
original units with the scaler's inverse transform (the imputer itself has no inverse).
nRMSE = RMSE / std(true values of that feature over all train rows), so features with different units are comparable.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P1-AUD-012"
TITLE = "DEMONSTRATION on simulated MCAR — the real metadata has 0 true missing values"
FEATURES = [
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
]
RATES, SEEDS, KNN_K = (0.05, 0.10, 0.20), (42, 0, 1), 5
METHODS = ("mean", "median", "knn5")
COLORS = {"mean": "#0072B2", "median": "#E69F00", "knn5": "#009E73"}  # Okabe-Ito


def mcar_mask(shape: tuple[int, int], rate: float, seed: int) -> np.ndarray:
    """Boolean mask, True = hidden. Exactly round(rate * size) cells are hidden, chosen uniformly (MCAR)."""
    rng = np.random.default_rng(seed)
    m = np.zeros(shape[0] * shape[1], bool)
    m[rng.choice(m.size, size=int(round(rate * m.size)), replace=False)] = True
    return m.reshape(shape)


def masked_rmse(true: np.ndarray, imputed: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-column RMSE computed on masked cells only (NaN for a column with no masked cell)."""
    out = np.full(true.shape[1], np.nan)
    for j in range(true.shape[1]):
        k = mask[:, j]
        if k.any():
            out[j] = np.sqrt(np.mean((imputed[k, j] - true[k, j]) ** 2))
    return out


def make_pipe(method: str):
    """StandardScaler -> imputer. Median/mean are computed in standardized space, which maps back to the same raw value."""
    imp = {
        "mean": SimpleImputer(strategy="mean"),
        "median": SimpleImputer(strategy="median"),
        "knn5": KNNImputer(n_neighbors=KNN_K),
    }[method]
    return make_pipeline(StandardScaler(), imp)


def impute(x_missing: np.ndarray, method: str) -> np.ndarray:
    """Fit scaler+imputer on the train matrix with holes, fill them, return values in original units."""
    pipe = make_pipe(method)
    z = pipe.fit_transform(x_missing)
    return pipe[0].inverse_transform(z)


def run(x: np.ndarray, rates=RATES, seeds=SEEDS) -> dict:
    """nRMSE per (rate, seed, method, feature)."""
    sd = x.std(axis=0, ddof=0)
    res: dict = {}
    for rate in rates:
        for seed in seeds:
            mask = mcar_mask(x.shape, rate, seed)
            xm = np.where(mask, np.nan, x)
            for m in METHODS:
                rm = masked_rmse(x, impute(xm, m), mask)
                res[(rate, seed, m)] = {
                    "rmse": rm,
                    "nrmse": rm / sd,
                    "n_masked": int(mask.sum()),
                    "achieved_rate": float(mask.mean()),
                }
    return res


def summarize(res: dict, features: list[str]) -> dict:
    out = {}
    for rate in RATES:
        out[f"{int(rate * 100)}%"] = {}
        for m in METHODS:
            nr = np.array([res[(rate, s, m)]["nrmse"] for s in SEEDS])  # seeds x features
            rm = np.array([res[(rate, s, m)]["rmse"] for s in SEEDS])
            overall = nr.mean(axis=1)  # per seed: mean over features
            out[f"{int(rate * 100)}%"][m] = {
                "per_feature": {
                    f: {
                        "rmse_mean": float(rm[:, i].mean()),
                        "rmse_std": float(rm[:, i].std(ddof=0)),
                        "nrmse_mean": float(nr[:, i].mean()),
                        "nrmse_std": float(nr[:, i].std(ddof=0)),
                    }
                    for i, f in enumerate(features)
                },
                "overall_nrmse_mean": float(overall.mean()),
                "overall_nrmse_std": float(overall.std(ddof=0)),
                "achieved_rate_per_seed": [res[(rate, s, m)]["achieved_rate"] for s in SEEDS],
            }
    return out


def figure(summ: dict, features: list[str], out) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [3.2, 1]})
    w, xs = 0.26, np.arange(len(features))
    for k, m in enumerate(METHODS):
        pf = summ["10%"][m]["per_feature"]
        a.bar(
            xs + (k - 1) * w,
            [pf[f]["nrmse_mean"] for f in features],
            w,
            yerr=[pf[f]["nrmse_std"] for f in features],
            capsize=2,
            label=m if m != "knn5" else "KNN (k=5)",
            color=COLORS[m],
        )
    a.set_xticks(xs, features, rotation=30, ha="right")
    a.set_ylabel("normalized RMSE (RMSE / feature std; lower = better)")
    a.set_xlabel("numeric metadata feature (10% MCAR, masked cells only)")
    a.set_title("per feature at 10% MCAR (error bars = std over seeds 42, 0, 1)")
    a.legend()
    for m in METHODS:
        y = [summ[f"{int(r * 100)}%"][m]["overall_nrmse_mean"] for r in RATES]
        e = [summ[f"{int(r * 100)}%"][m]["overall_nrmse_std"] for r in RATES]
        b.errorbar(
            [int(r * 100) for r in RATES],
            y,
            yerr=e,
            marker="o",
            capsize=3,
            color=COLORS[m],
            label=m if m != "knn5" else "KNN (k=5)",
        )
    b.set_xticks([int(r * 100) for r in RATES])
    b.set_xlabel("MCAR rate (% of cells hidden)")
    b.set_ylabel("overall nRMSE (mean over features)")
    b.set_title("overall vs rate")
    b.legend()
    fig.suptitle(TITLE, fontsize=13, fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    meta = pd.read_parquet(repo_path(cfg["metadata"]["parquet"]))
    tr = meta[meta["split"] == "train"]  # train rows only (L1: test never used)
    x = tr[FEATURES].to_numpy(float)
    assert not np.isnan(x).any(), "the real features must have 0 missing values"
    res = run(x)
    summ = summarize(res, FEATURES)
    fig = repo_path("reports/figures/p1_imputation_demo.png")
    figure(summ, FEATURES, fig)
    best = {k: min(METHODS, key=lambda m: v[m]["overall_nrmse_mean"]) for k, v in summ.items()}
    metrics = {
        "label": TITLE,
        "n_train_rows": len(tr),
        "features": FEATURES,
        "rates": list(RATES),
        "seeds": list(SEEDS),
        "knn_k": KNN_K,
        "scoring": "RMSE on masked cells only; nRMSE = RMSE / std of the true values of that feature over all train rows",
        "feature_std_train": dict(zip(FEATURES, x.std(axis=0, ddof=0).tolist())),
        "real_true_missing_in_features": 0,
        "results_by_rate": summ,
        "best_method_by_overall_nrmse": best,
        "interpretation_note": "Only a demonstration of the technique; no real value is imputed anywhere in the pipeline.",
    }
    out = repo_path(cfg["paths"]["metrics_dir"]) / "p1_imputation_demo.json"
    write_metrics_json(
        out,
        run_id=RUN_ID,
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        split="train",
        artifacts=[cfg["metadata"]["parquet"], "reports/figures/p1_imputation_demo.png"],
    )
    print(f"wrote {out}")
    for k, v in summ.items():
        print(k, {m: round(v[m]["overall_nrmse_mean"], 4) for m in METHODS})


if __name__ == "__main__":
    main()
