"""P6-APP-002: choose the missed-tumor threshold t on fold-0 validation and report what the guards do there (D-020/A21).

``python -m btmri.inference.guard_sweep --config configs/p6_inference.yaml``

Inference only, dev fold-0 validation only. The guard code is ``btmri.inference.guards``, the same one ``predict()`` calls, and the
classifier runs in the A22 evaluated-batch mode.

* False-warning rate FW(t): share of truly no-tumor images, predicted no tumor as uploaded, that get ``missed_tumor``.
* Rule (A21, applied literally): t = the smallest grid value with FW <= 0.05, else the last one; stop if FW at the last one > 0.10.
* Catch rate: of the transformed tumor images predicted "no tumor", the share the warning catches when run on that input.
  It is reported, never used to choose t.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from btmri.eval.bootstrap import cluster_bootstrap
from btmri.inference.guards import evaluate_guards, input_warnings, rotation_inputs
from btmri.inference.models import LoadedModels, load_models
from btmri.inference.parity import val_rows
from btmri.inference.predict import classify_rotations, rotations
from btmri.inference.preprocess import load_upload, preprocess_gray
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.xai import model_io
from btmri.xai.rotation_cf import TRANSFORMS

RULE = (
    "A21: t = the smallest value in the grid {0.20, 0.25, ..., 0.50} whose false-warning rate is <= 5% on fold-0 val images "
    "truly no-tumor and predicted no-tumor at 0 degrees; if none qualifies, t = 0.50. D-020 revisit if FW > 10% at t = 0.50."
)
ROTATION_LABELS = ("0", "90cw", "180", "270cw")


# ------------------------------------------------------------------ pure parts
def choose_threshold(fw: dict[float, float], max_rate: float, revisit_above: float) -> dict:
    """The A21 rule on {t: false-warning rate}."""
    grid = sorted(fw)
    qualifying = [t for t in grid if fw[t] <= max_rate]
    chosen = qualifying[0] if qualifying else grid[-1]
    return {
        "chosen_t": chosen,
        "any_t_qualifies": bool(qualifying),
        "fw_at_chosen_t": fw[chosen],
        "fw_at_last_t": fw[grid[-1]],
        "d020_revisit": bool(fw[grid[-1]] > revisit_above),
    }


def warned(row: pd.Series, t: float) -> bool:
    warnings, _ = evaluate_guards(row["p_tumor_rot"], row["decision_rot"], row["type_rot"], row["max_prob"], t)
    return any(w["code"] == "missed_tumor" for w in warnings)


def rate(flags: np.ndarray, groups: pd.Series, cfg: dict) -> dict:
    """Count, share and 95% cluster-bootstrap interval (whole split groups are resampled)."""
    sc = cfg["guard_sweep"]
    d = pd.DataFrame({"flag": np.asarray(flags, bool), "cluster": np.asarray(groups)})
    if not len(d):
        return {"n": 0, "count": 0, "rate": None, "ci_lo": None, "ci_hi": None}
    ci = cluster_bootstrap(lambda x: float(x["flag"].mean()), d, "cluster", sc["n_resamples"], sc["seed"])
    return {
        "n": int(len(d)),
        "n_clusters": int(d["cluster"].nunique()),
        "count": int(d["flag"].sum()),
        "rate": ci["point"],
        "ci_lo": ci["lo"],
        "ci_hi": ci["hi"],
    }


# ------------------------------------------------------------------ inference
def collect(meta: pd.DataFrame, cfg: dict, m: LoadedModels) -> pd.DataFrame:
    """One row per (image, input): the image as stored and, for tumor images, its four transforms (P5's definitions)."""
    raw_dir = repo_path(cfg["parity"]["raw_dir"])
    uncertainty, min_side = cfg["guard"]["uncertainty"], cfg["guard"]["min_short_side"]
    rows = []
    for i, r in enumerate(meta.itertuples()):
        processed = preprocess_gray(load_upload(raw_dir / r.rel_path), m.preprocess_params)
        names = ["identity"] + (cfg["guard_sweep"]["catch_transforms"] if r.class_code != "no" else [])
        codes = {w["code"] for w in input_warnings(processed.original_shape, processed.fallback, min_side)}
        for name in names:
            x = np.ascontiguousarray(TRANSFORMS[name](processed.processed))
            probs = classify_rotations(x, m)
            args = rotation_inputs(probs, m.class_order, m.threshold)
            _, notes = evaluate_guards(**args, t=1.0, uncertainty=uncertainty)  # the notes do not depend on t
            note_codes = {n["code"] for n in notes}
            rows.append(
                {
                    "image_id": r.basename,
                    "class_code": r.class_code,
                    "plane": r.plane_code,
                    "split_group": r.split_group,
                    "transform": name,
                    **args,
                    "pred": args["type_rot"][0] or "no",
                    "orientation_sensitivity": "orientation_sensitivity" in note_codes,
                    "uncertain": "uncertain" in note_codes,
                    "small_input": "small_input" in codes,
                    "no_brain_region": "no_brain_region" in codes,
                }
            )
        if i == 49:
            print(f"{i + 1}/{len(meta)} images done", flush=True)
    return pd.DataFrame(rows)


def restored_views(x: np.ndarray, transforms: list[str]) -> dict:
    """Which of the guard's rotations of a transformed input gives back the upright image or its left-right mirror.

    Why report it: if one does, the catch rate for that transform follows from the construction of the test and does not show
    that the guard would catch other misorientations (tilts, for example).
    """
    views = {"upright": x, "left-right mirror": x[:, ::-1]}
    out = {}
    for name in transforms:
        turned = rotations(np.ascontiguousarray(TRANSFORMS[name](x)))
        out[name] = [
            f"guard rotation {ROTATION_LABELS[k]} = {view}"
            for k in range(4)
            for view, target in views.items()
            if np.array_equal(turned[k], target)
        ]
    return out


# ------------------------------------------------------------------ analysis
def false_warnings(upright: pd.DataFrame, cfg: dict) -> dict:
    d = upright[(upright["class_code"] == "no") & (upright["pred"] == "no")]
    trigger = d["decision_rot"].map(lambda v: any(v[1:])).to_numpy(bool)
    table = {}
    for t in cfg["guard_sweep"]["grid"]:
        flags = d.apply(warned, axis=1, t=t).to_numpy(bool)
        table[f"{t:.2f}"] = {
            **rate(flags, d["split_group"], cfg),
            "by_plane": {
                str(p): rate(flags[(d["plane"] == p).to_numpy()], g["split_group"], cfg) for p, g in d.groupby("plane")
            },
        }
    return {
        "population": "fold-0 val images labelled no-tumor and predicted no-tumor as stored",
        "n": int(len(d)),
        "n_labelled_no_tumor": int((upright["class_code"] == "no").sum()),
        "rotation_to_tumor_trigger_alone": rate(trigger, d["split_group"], cfg),
        "table": table,
    }


def catch_rates(frame: pd.DataFrame, cfg: dict) -> dict:
    names = cfg["guard_sweep"]["catch_transforms"]
    missed = frame[(frame["class_code"] != "no") & frame["transform"].isin(names) & (frame["pred"] == "no")]
    table = {}
    for t in cfg["guard_sweep"]["grid"]:
        flags = missed.apply(warned, axis=1, t=t).to_numpy(bool)
        table[f"{t:.2f}"] = {
            "pooled": rate(flags, missed["split_group"], cfg),
            "per_transform": {
                n: rate(
                    flags[(missed["transform"] == n).to_numpy()],
                    missed.loc[missed["transform"] == n, "split_group"],
                    cfg,
                )
                for n in names
            },
        }
    trigger = missed["decision_rot"].map(lambda v: any(v[1:])).to_numpy(bool)
    return {
        "population": "val tumor images whose transformed input is predicted no-tumor; guard run on that input",
        "n_tumor_images": int(frame.loc[frame["class_code"] != "no", "image_id"].nunique()),
        "n_predicted_no_tumor": {n: int((missed["transform"] == n).sum()) for n in names},
        "rotation_to_tumor_trigger_alone_pooled": rate(trigger, missed["split_group"], cfg),
        "table": table,
    }


def p5_crosscheck(frame: pd.DataFrame, cfg: dict, order: list[str]) -> dict:
    """The counts of transformed tumor images predicted no-tumor must match P5-XAI-001; any difference is listed."""
    sc = cfg["guard_sweep"]
    p5 = json.loads(repo_path(sc["p5_json"]).read_text())["metrics"]["transforms"]
    table = pd.read_parquet(repo_path(sc["p5_table"]))
    position = {n: i for i, n in enumerate(order)}
    out = {}
    for name in sc["catch_transforms"]:
        here = set(
            frame.loc[
                (frame["transform"] == name) & (frame["pred"] == "no") & (frame["class_code"] != "no"), "image_id"
            ]
        )
        there = set(
            table.loc[
                (table["transform"] == name) & (table["pred"] == "no") & (table["class_code"] != "no"), "image_id"
            ]
        )
        out[name] = {
            "n_here": len(here),
            "n_p5": int(p5[name]["tumor"]["n_flip_to_no"]),
            "same_images": here == there,
            "differing": [
                {"image_id": n, "in_p5_last_partial_batch": position[n] >= len(order) // 32 * 32}
                for n in sorted(here ^ there)
            ],
        }
    return out


def by_class(upright: pd.DataFrame, column: str, cfg: dict) -> dict:
    out = {"overall": rate(upright[column], upright["split_group"], cfg)}
    for c, d in upright.groupby("class_code"):
        out[str(c)] = rate(d[column], d["split_group"], cfg)
    return out


def make_figure(m: dict, cfg: dict) -> None:
    """Two panels (the two rates have very different ranges): false warnings with the 5% / 10% lines, and the pooled catch rate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sc = cfg["guard_sweep"]
    ts = [float(t) for t in sc["grid"]]
    chosen = m["selection"]["chosen_t"]
    panels = [
        (
            "False warnings on healthy val images",
            "False-warning rate (%)",
            "#0072B2",
            [m["false_warning"]["table"][f"{t:.2f}"] for t in ts],
            f"n = {m['false_warning']['n']} images",
        ),
        (
            "Missed tumors caught (transformed tumor images)",
            "Catch rate (%)",
            "#D55E00",
            [m["catch"]["table"][f"{t:.2f}"]["pooled"] for t in ts],
            f"n = {m['catch']['table'][f'{ts[0]:.2f}']['pooled']['n']} transformed images",
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, (title, label, colour, rows, n_text) in zip(axes, panels):
        point = np.array([r["rate"] for r in rows]) * 100
        err = np.vstack(
            [point - np.array([r["ci_lo"] for r in rows]) * 100, np.array([r["ci_hi"] for r in rows]) * 100 - point]
        )
        ax.errorbar(
            ts,
            point,
            yerr=err.clip(0),
            color=colour,
            marker="o",
            ms=7,
            lw=2,
            capsize=4,
            label=f"rate with 95% cluster-bootstrap CI ({n_text})",
        )
        ax.axvline(chosen, color="#555555", ls="--", lw=1.2, label=f"chosen t = {chosen:.2f}")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("threshold t on the rise of P(tumor) (probability)")
        ax.set_ylabel(label)
        ax.set_xticks(ts)
        ax.grid(alpha=0.25)
    axes[0].axhline(100 * sc["max_false_warning"], color="#222222", ls=":", lw=1.4, label="5% selection limit (A21)")
    axes[0].axhline(100 * sc["revisit_above"], color="#222222", ls="-.", lw=1.2, label="10% revisit limit (D-020)")
    top = max(r["ci_hi"] for r in panels[0][3]) * 100
    axes[0].set_ylim(0, max(top, 100 * sc["revisit_above"]) * 1.25)
    axes[1].set_ylim(0, 108)
    axes[1].text(
        0.5,
        0.45,
        "100% follows from the test's construction:\none guard rotation of each transformed image\n"
        "gives back the upright image or its mirror.\nTilts and other misorientations were not tested.",
        transform=axes[1].transAxes,
        ha="center",
        va="center",
        fontsize=9,
        color="#222222",
    )
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5, frameon=False)
    fig.suptitle("Missed-tumor guard on dev fold-0 validation (rotations of the 256x256 model input)", fontsize=12)
    path = repo_path(sc["figure"])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=sc["fig_dpi"])
    plt.close(fig)


# ------------------------------------------------------------------ run
def run(cfg: dict) -> tuple[dict, pd.DataFrame]:
    meta = val_rows(cfg)  # asserts: dev, fold 0, on neither held-out list
    m = load_models("cuda")
    sc = cfg["guard_sweep"]
    with model_io.val_only_guard([]):  # raw files are read with PIL; no processed PNG is needed
        frame = collect(meta, cfg, m)
        first = preprocess_gray(
            load_upload(repo_path(cfg["parity"]["raw_dir"]) / meta["rel_path"].iat[0]), m.preprocess_params
        )
        upright = frame[frame["transform"] == "identity"]
        assert len(upright) == cfg["parity"]["expected_n"] and set(upright["image_id"]) == set(meta["basename"])
        fw = false_warnings(upright, cfg)
        selection = choose_threshold(
            {float(t): v["rate"] for t, v in fw["table"].items()}, sc["max_false_warning"], sc["revisit_above"]
        )
        upright = upright.assign(missed_tumor=upright.apply(warned, axis=1, t=selection["chosen_t"]))
        metrics = {
            "fold": cfg["parity"]["fold"],
            "n_images": int(len(upright)),
            "inference_only": True,
            "device": m.device.type,
            "precision": m.precision,
            "batch": dict(m.batch),
            "models": {"classifier": m.info["classifier"]},
            "rule": RULE,
            "rotations": "clockwise rotations of the processed 256x256 input, np.rot90(k=-i), as P5 rotation_cf",
            "bootstrap": {
                "n_resamples": sc["n_resamples"],
                "seed": sc["seed"],
                "cluster_col": sc["cluster_col"],
                "level": 0.95,
            },
            "val_only_assert": "every image is a dev fold-0 row, on neither held-out list",
            "false_warning": fw,
            "selection": selection,
            "catch": catch_rates(frame, cfg),
            "restored_views": restored_views(first.processed, sc["catch_transforms"]),
            "p5_crosscheck": p5_crosscheck(frame, cfg, meta["basename"].tolist()),
            "upright_rates_by_true_class": {
                "orientation_sensitivity_note": by_class(upright, "orientation_sensitivity", cfg),
                "uncertain_notice": by_class(upright, "uncertain", cfg),
                "missed_tumor_warning_at_chosen_t": by_class(upright, "missed_tumor", cfg),
            },
            "uncertainty_threshold": cfg["guard"]["uncertainty"],
            "input_warnings_on_val": {
                "min_short_side": cfg["guard"]["min_short_side"],
                "small_input": int(upright["small_input"].sum()),
                "no_brain_region": int(upright["no_brain_region"].sum()),
            },
        }
    return metrics, frame


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/p6_inference.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    sc = cfg["guard_sweep"]
    metrics, frame = run(cfg)
    table = repo_path(sc["predictions"])
    frame.to_parquet(table, index=False)
    make_figure(metrics, cfg)
    write_metrics_json(
        repo_path(sc["metrics_json"]),
        run_id=sc["run_id"],
        phase=6,
        task="APP",
        cfg=cfg,
        metrics=metrics,
        artifacts=[sc["metrics_json"], sc["figure"], sc["predictions"]],
        split=f"dev fold-{cfg['parity']['fold']} validation",
    )
    for t, v in metrics["false_warning"]["table"].items():
        print(f"t={t}  FW {v['count']}/{v['n']} = {v['rate']:.4f} [{v['ci_lo']:.4f}, {v['ci_hi']:.4f}]")
    print("selection", metrics["selection"])
    if metrics["selection"]["d020_revisit"]:
        print("FW above 10% at the largest threshold: stop and ask (D-020)")
        sys.exit(2)


if __name__ == "__main__":
    main()
