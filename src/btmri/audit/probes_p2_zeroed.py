"""P2.5b: probes re-run on the background-zeroed images (+ blur diagnostics when the criterion still fails).

``python -m btmri.audit.probes_p2 --stage cv_z``       -> block ``metrics.zeroed`` (run P2-PRB-005) + ``metrics.criterion_zeroed`` in p2_probe_cv.json
``python -m btmri.audit.probes_p2 --stage diag_blur``  -> block ``metrics.zeroed.diagnostics_blur`` (run P2-PRB-006), only if the criterion failed

The unzeroed P2.5 block of ``p2_probe_cv.json`` is left byte-for-byte as it was written (the file is merged in place), so the
record keeps the provenance (git hash, timestamp) of the run that produced each block; every new block carries its own.
Same code, same folds, same feature definitions (incl. the 10-px "outside" dilation) as P2.5; only the pixels differ.
"""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from btmri.audit import features_p2 as F
from btmri.audit import probes_p2 as P
from btmri.audit.probe_features import labels
from btmri.audit.probes import summarize
from btmri.utils.metrics_io import json_safe, repo_path
from btmri.utils.run_meta import git_state

CV_RUN_ID_Z, BLUR_RUN_ID = "P2-PRB-005", "P2-PRB-006"


def _provenance(run_id: str) -> dict:
    h, dirty = git_state()
    return {
        "run_id": run_id,
        "timestamp": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(timespec="seconds"),
        "git_hash": h,
        "git_dirty": dirty,
    }


def _merge(cfg: dict, update: dict, artifacts: list[str]) -> None:
    """Merge ``update`` into metrics of p2_probe_cv.json in place (existing keys other than the updated ones stay untouched)."""
    path = repo_path(cfg["paths"]["metrics_dir"]) / cfg["probes_p2"]["cv_json"]
    rec = json.loads(path.read_text())
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(rec["metrics"].get(k), dict) and k == "zeroed":
            rec["metrics"][k].update(json_safe(v))
        else:
            rec["metrics"][k] = json_safe(v)
    rec["artifacts"] = (
        sorted(set(rec["artifacts"]) | set(artifacts)) if isinstance(rec["artifacts"], list) else rec["artifacts"]
    )
    path.write_text(json.dumps(rec, indent=2, default=str, ensure_ascii=False) + "\n")


def run_cv_zeroed(cfg: dict) -> None:
    p = cfg["probes_p2"]
    metrics, pred_df = P.run_cv(cfg, "zeroed")
    P.check_oof_coverage(pred_df, metrics["design"]["n_dev"])
    mdir = repo_path(cfg["paths"]["metrics_dir"])
    pred_df.to_parquet(mdir / p["cv_predictions_zeroed"], index=False)
    crit = metrics["criterion"]
    block = {
        **_provenance(CV_RUN_ID_Z),
        "image_variant": "zeroed",
        "zero_background": cfg["standardize"]["zero_background"],
        "design": metrics["design"],
        "configs": metrics["configs"],
        "label_shuffle": metrics["label_shuffle"],
        "criterion": crit,
        "feature_diagnostics": metrics["feature_diagnostics"],
        "oof_predictions": metrics["oof_predictions"],
        "note": "dummies and P1 reference sets are identical to the unzeroed block (same folds, labels, raw files) and not repeated",
    }
    _merge(
        cfg,
        {"zeroed": block, "criterion_zeroed": crit},
        [p["features_parquet_zeroed"], f"reports/metrics/{p['cv_predictions_zeroed']}"],
    )
    print(
        f"CRITERION (ii, zeroed): binary max {crit['binary']['max']:.3f} (limit {crit['binary']['limit']}), 4-class max {crit['four_class']['max']:.3f} "
        f"(limit {crit['four_class']['limit']}) -> {'PASS' if crit['pass'] else 'FAIL'}"
    )
    print("label-shuffle:", {k: round(v["mean"], 3) for k, v in metrics["label_shuffle"]["configs"].items()})
    for k in ("ii", "ii_bg", "ii_jpeg", "ref_scale"):
        print(
            k,
            [
                round(metrics["configs"][f"{k}-{t}-{m}"]["mean"]["balanced_accuracy"], 3)
                for t in P.TASKS
                for m in P.MODELS
            ],
        )


def run_blur_diagnostics(cfg: dict) -> None:
    """Diagnostics only (images unchanged): (ii) and (ii-jpeg) dev CV after a Gaussian blur applied in feature extraction."""
    p = cfg["probes_p2"]
    path = repo_path(cfg["paths"]["metrics_dir"]) / p["cv_json"]
    rec = json.loads(path.read_text())["metrics"]
    if rec["criterion_zeroed"]["pass"]:
        print(
            "criterion passed on the zeroed images: blur diagnostics are not needed (P2.5b step 7 applies only on FAIL)"
        )
        return
    meta = P.load_meta()
    dev_ref = P.dev_table(P.load_table(cfg, "zeroed"), cfg)
    out = {}
    for sigma in p["blur_sigmas"]:
        ft = F.build_feature_table(meta, cfg, "zeroed", blur=float(sigma), roles=("dev",))
        assert (ft["role"] == "dev").all() and not (ft["role"] == "internal_test").any()
        dev = P.dev_table(ft, cfg)
        assert (dev["basename"].to_numpy() == dev_ref["basename"].to_numpy()).all()
        y = labels(dev)
        pairs = P.fold_pairs(dev["fold"].to_numpy(), p["n_splits"])
        res = {}
        for probe in ("ii", "ii_jpeg"):
            X = P.feature_frame(probe, dev)
            for task in P.TASKS:
                for m in P.MODELS:
                    pf, _, _ = P.cv_one(X, y[task], m, pairs, task)
                    s = summarize(pf)
                    base = rec["zeroed"]["configs"][P.config_key(probe, task, m)]["mean"]["balanced_accuracy"]
                    res[P.config_key(probe, task, m)] = {
                        "mean": s["mean"],
                        "std": s["std"],
                        "zeroed_unblurred_balanced_accuracy": base,
                        "delta_vs_unblurred": s["mean"]["balanced_accuracy"] - base,
                    }
                    print(
                        f"sigma {sigma}: {probe}-{task}-{m} {s['mean']['balanced_accuracy']:.3f} (unblurred {base:.3f})",
                        flush=True,
                    )
        # extra (not requested): the blur spills the kept 10-px frame ring into the outside zone; widen the outside margin by 3 sigma
        ftc = F.build_feature_table(meta, cfg, "zeroed", blur=float(sigma), roles=("dev",), halo_corrected=True)
        devc = P.dev_table(ftc, cfg)
        Xc = P.feature_frame("ii", devc)
        res_c = {}
        for task in P.TASKS:
            for m in P.MODELS:
                pf, _, _ = P.cv_one(Xc, y[task], m, pairs, task)
                s2 = summarize(pf)
                res_c[P.config_key("ii", task, m)] = {"mean": s2["mean"], "std": s2["std"]}
                print(f"sigma {sigma}: halo-corrected ii-{task}-{m} {s2['mean']['balanced_accuracy']:.3f}", flush=True)
        out[str(sigma)] = res
        out[str(sigma)]["halo_corrected_outside_margin"] = {
            "outside_margin_px": f"{cfg['probes_p2']['dilate_px']} + ceil(3*sigma)",
            "ii": res_c,
            "why": "blur spills the retained 10-px frame ring (still source noise) into the outside zone, which re-creates background signal",
        }
    c = {
        s: {
            m: out[s]["halo_corrected_outside_margin"]["ii"][f"ii-binary-{m}"]["mean"]["balanced_accuracy"]
            for m in P.MODELS
        }
        for s in out
    }
    block = {
        **_provenance(BLUR_RUN_ID),
        "what": "Gaussian blur (sigma px) applied to the zeroed image in feature extraction only; masks from the unblurred image; images on disk unchanged; dev rows only",
        "sigmas": p["blur_sigmas"],
        "results": out,
        "internal_test_used": False,
    }
    _merge(cfg, {"zeroed": {"diagnostics_blur": block}}, [])
    print("blur diagnostics written;", c)
