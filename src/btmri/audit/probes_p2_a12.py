"""P2.5c: the A12 criterion (ii*) and the residual-shortcut record, both on the ZEROED images, dev grouped CV (D-004 amendment A12).

``python -m btmri.audit.probes_p2 --stage cv_a12`` -> run P2-PRB-007, merged into ``p2_probe_cv.json``:

* ``metrics.criterion_a12``      : verdict of (ii*) = background + 8-px-grid blockiness (projected-grid features removed), both models, both tasks.
* ``metrics.residual_shortcut``  : scale-only probe (+ log original crop side) and projected-grid-only probe, binary and 4-class, both models,
                                   labelled "documented residual shortcut (A12)".
* ``metrics.a12``                : the CV configs behind both, a label-shuffle sanity row for (ii*), provenance.

The earlier verdicts (``criterion`` = A9 on unzeroed, ``criterion_zeroed`` = A9 on zeroed) stay as history and get ``superseded_by``.
Per-image out-of-fold predictions of the new configs are appended to the zeroed CV predictions parquet (rows of the same config are replaced).
Nothing here reads an official or internal-test image: only dev rows of the zeroed feature table.
"""

from __future__ import annotations

import json
import time

import pandas as pd

from btmri.audit import features_p2 as F
from btmri.audit import probes_p2 as P
from btmri.audit.probe_features import labels
from btmri.audit.probes import CHANCE, summarize
from btmri.audit.probes_p2_zeroed import _merge, _provenance
from btmri.utils.metrics_io import repo_path

RESIDUAL_LABEL = "documented residual shortcut (A12): original-resolution fingerprint; P3 baseline row + resolution counterfactual test"
SUPERSEDED = (
    "criterion_a12 (D-004 amendment A12 item 1: projected-grid features are scale-locked, not a removable trace)"
)


def _bal(cfgs: dict, probe: str) -> dict:
    return {f"{t}-{m}": cfgs[P.config_key(probe, t, m)]["mean"]["balanced_accuracy"] for t in P.TASKS for m in P.MODELS}


def residual_block(cfgs: dict) -> dict:
    """The residual-shortcut record from the CV configs (numbers copied, nothing re-fitted)."""
    return {
        "label": RESIDUAL_LABEL,
        "why": (
            "The 8-px-grid ratio of the original JPEG, projected into the processed image, tracks the resize scale (corr 0.66) and not the raw blockiness "
            "(corr 0.017); the scale itself reveals the source because the no-tumor images are smaller. This is intrinsic to the pixels (D-004 A12)."
        ),
        "probes": {
            "scale_only": {
                "probe": "ref_scale",
                "feature": "resize scale = 256 / original crop side",
                "balanced_accuracy": _bal(cfgs, "ref_scale"),
            },
            "log_original_crop_side": {
                "probe": "res_logside",
                "feature": "log10 of the original crop side (px)",
                "balanced_accuracy": _bal(cfgs, "res_logside"),
            },
            "projected_grid_only": {
                "probe": "res_projgrid",
                "feature": "blk_proj_h/v/all",
                "balanced_accuracy": _bal(cfgs, "res_projgrid"),
            },
        },
        "chance": CHANCE,
        "image_variant": "zeroed",
        "split": "dev grouped 5-fold CV (folds.csv)",
        "next": "P3: scale-only probe as a baseline row next to the CNN; resolution counterfactual test on internal-test tumor images (D-004 A12 item 3); resolution-randomizing augmentation (D-010 A12)",
    }


def run_cv_a12(cfg: dict) -> None:
    p = cfg["probes_p2"]
    t0 = time.time()
    ft = P.load_table(cfg, "zeroed")
    dev = P.dev_table(ft, cfg)
    assert (dev["role"] == "dev").all() and len(dev) == 3920
    meta = P.load_meta().set_index("basename")
    y = labels(dev)
    pairs = P.fold_pairs(dev["fold"].to_numpy(), p["n_splits"])
    ids = dev[["basename", "fold", "class_code"]]
    assert not set(F.FEATURE_SETS["ii_a12"]) & set(F.JPEG_PROJ_COLS), (
        "A12: no projected-grid feature may be in the criterion probe"
    )
    results, preds = {}, []
    for probe in ("ii_a12", *P.RESIDUAL_PROBES):
        X = P.feature_frame(probe, dev, meta)
        for task in P.TASKS:
            for m in P.MODELS:
                pf, oof, classes = P.cv_one(X, y[task], m, pairs, task)
                key = P.config_key(probe, task, m)
                results[key] = {
                    "probe": probe,
                    "probe_name": P.probe_label(probe),
                    "task": task,
                    "model": m,
                    "n_features": int(X.shape[1]),
                    "feature_columns": list(X.columns),
                    "per_fold": pf,
                    **summarize(pf),
                }
                preds.append(P.pred_rows(ids, key, probe, task, m, y[task], oof, classes))
                print(
                    f"{key:24s} bal-acc {results[key]['mean']['balanced_accuracy']:.3f} +- {results[key]['std']['balanced_accuracy']:.3f}",
                    flush=True,
                )
    pred_df = pd.concat(preds, ignore_index=True)
    P.check_oof_coverage(pred_df, len(dev))
    shuffle = P.label_shuffle(P.feature_frame("ii_a12", dev), y, pairs, p["label_shuffle_repeats"])
    shuffle["probe"] = "ii_a12"
    crit = P.criterion_verdict(results, p["criterion"], probe="ii_a12")
    crit["definition"] = P.A12_DEFINITION
    crit["feature_columns"] = F.FEATURE_SETS["ii_a12"]
    crit["removed_features"] = F.JPEG_PROJ_COLS

    mdir = repo_path(cfg["paths"]["metrics_dir"])
    pp = mdir / p["cv_predictions_zeroed"]
    old = pd.read_parquet(pp)
    old = old[~old["config"].isin(pred_df["config"].unique())]
    pd.concat([old, pred_df], ignore_index=True).to_parquet(pp, index=False)

    path = mdir / p["cv_json"]
    rec = json.loads(path.read_text())
    for blk in (rec["metrics"]["criterion"], rec["metrics"]["criterion_zeroed"], rec["metrics"]["zeroed"]["criterion"]):
        blk["superseded_by"] = SUPERSEDED
        blk["status"] = "history: A9 definition, (ii) with projected-grid features; superseded"
    path.write_text(json.dumps(rec, indent=2, default=str, ensure_ascii=False) + "\n")
    block = {
        **_provenance(P.A12_RUN_ID),
        "image_variant": "zeroed",
        "configs": results,
        "label_shuffle": shuffle,
        "criterion": crit,
        "oof_predictions": {
            "configs": sorted(pred_df["config"].unique()),
            "rows_per_config": int(len(dev)),
            "file": f"reports/metrics/{p['cv_predictions_zeroed']}",
        },
        "internal_test_used": False,
        "official_test_used": False,
        "runtime_s": round(time.time() - t0, 1),
    }
    _merge(
        cfg,
        {
            "a12": block,
            "criterion_a12": {**crit, "run_id": P.A12_RUN_ID},
            "residual_shortcut": {**residual_block(results), "run_id": P.A12_RUN_ID},
        },
        [],
    )
    ls = shuffle["configs"]
    print(
        f"CRITERION A12 (ii*): binary LR {crit['binary']['lr']:.3f} HGB {crit['binary']['hgb']:.3f} (limit {crit['binary']['limit']}) | 4-class LR {crit['four_class']['lr']:.3f} "
        f"HGB {crit['four_class']['hgb']:.3f} (limit {crit['four_class']['limit']}) -> {'PASS' if crit['pass'] else 'FAIL'}"
    )
    print("label shuffle (ii*):", {k: round(v["mean"], 3) for k, v in ls.items()})
