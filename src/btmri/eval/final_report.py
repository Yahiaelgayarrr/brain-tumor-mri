"""P3.6 summary JSONs and the headline table, built from the run JSONs and prediction tables of the ``--final`` evaluations.

``python -m btmri.eval.final_report``

Nothing is scored here (no model is loaded, no image is opened). Panels of whole sets are copied from ``<run>_<split>.json``;
the extra rows the task asks for (official minus the exclusions, official with / without a train near-duplicate, the
official-vs-internal gap) are computed from the saved per-image predictions of those same runs. Restartable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from btmri.eval import comparison_report as cr
from btmri.eval import gate
from btmri.eval.bootstrap import cluster_bootstrap, cluster_bootstrap_difference
from btmri.eval.metrics import confusion_matrix, decide_argmax, decide_threshold, per_class_prf
from btmri.eval.runner import SPARSE_N_BIN, evaluate_rule
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import DOCS, METRICS, REPORTS

CLS_RUN, PLN_RUN = "P3-CLS-006", "P3-PLN-002"
SCALE_PROBE_RUN = "P3-BAS-003"
LADDER = (
    ("P3-BAS-001", "majority"),
    (SCALE_PROBE_RUN, "scale-only probe"),
    ("P3-BAS-005", "8x8 thumbnail probe"),
    ("P3-BAS-006", "logistic regression 32x32"),
    ("P3-BAS-007", "small CNN"),
)
SETS = gate.TEST_SPLITS
BASELINE_SETS = ("internal_test", "official")
EXPECTED_PAIRS = tuple(
    [(CLS_RUN, s) for s in SETS] + [(PLN_RUN, s) for s in SETS] + [(r, s) for r, _ in LADDER for s in BASELINE_SETS]
)
RULES = ("threshold", "argmax", "t_rule")
RULE_SHORT = {"threshold": "primary (A15, t = 0.5)", "argmax": "argmax", "t_rule": "t_rule 0.969 (pre-registered)"}
SET_NAME = {
    "internal_test": "internal-test (headline)",
    "official": "official (paper-comparable, leakage-affected)",
    "clean_t1": "clean-t1",
    "clean_t2": "clean-t2",
}
CORE = ("macro_f1", "balanced_accuracy", "accuracy", "tumor_sensitivity", "tumor_specificity")
GAP_KEYS = ("macro_f1", "accuracy", "balanced_accuracy")
CLASS_NAMES = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no tumor"}
FLIP_RED_FLAG = 0.20
OVERLAP_NAMES = {
    "in_model_training_rows": "among the model's training images",
    "else_in_fold0_val": "else, in fold-0 validation",
    "else_in_internal_test": "else, in internal-test (never trained on)",
    "else_only_excluded_or_dropped": "else, only among excluded or dropped images",
}
NO_PARTNER = "no_partner"
PARTNER_GROUPS = {
    "in_model_training_rows": "(a) partner among the model's training images",
    "else_in_fold0_val": "(b) partner in fold-0 validation only",
    "else_in_internal_test": "(c) partner in internal-test only",
    "else_only_excluded_or_dropped": "(d) partner excluded or dropped only (counts only)",
    NO_PARTNER: "(e) no train partner",
}
REP_IDS = {"internal_test": "P3-REP-015", "official": "P3-REP-016", "clean_t1": "P3-REP-017", "clean_t2": "P3-REP-018"}
LADDER_REP_ID, SHORTCUT_REP_ID = "P3-REP-019", "P3-REP-020"
TABLE_NAME = "p3_headline_table.md"
N_BOOT, SEED = 1000, 42


@dataclass(frozen=True)
class Paths:
    """Where the run outputs are read and the summaries written (the rehearsal on val rows redirects all of them)."""

    metrics: Path = METRICS
    predictions: Path = REPORTS / "predictions"
    experiments_md: Path = DOCS / "03_EXPERIMENTS.md"


def rel(path: Path) -> str:
    root = repo_path(".").resolve()
    p = Path(path).resolve()
    return str(p.relative_to(root)) if p.is_relative_to(root) else str(p)


def read(paths: Paths, name: str) -> dict:
    return json.loads((paths.metrics / name).read_text())


def run_json(paths: Paths, run_id: str, split: str) -> dict:
    return read(paths, f"{run_id}_{split}.json")


def predictions(paths: Paths, run_id: str, split: str) -> pd.DataFrame:
    return pd.read_parquet(paths.predictions / f"{run_id}_{split}.parquet")


def rule_predictions(df: pd.DataFrame, order: list[str], thresholds: dict[str, float]) -> dict[str, np.ndarray]:
    """Class index per image under argmax and every threshold rule, from the saved probabilities."""
    probs = df[[f"prob_{c}" for c in order]].to_numpy(float)
    out = {"argmax": decide_argmax(probs)}
    out.update({name: decide_threshold(probs, t, order.index("no")) for name, t in thresholds.items()})
    return out


def near_duplicate_flags() -> pd.Series:
    """basename -> has a tier-1 (P1, NCC >= 0.98) near-duplicate in the official train set. Audit information, nothing fitted."""
    meta = pd.read_parquet(
        repo_path("data/processed/metadata.parquet"), columns=["basename", "test_has_train_match_t1"]
    )
    return meta.dropna().set_index("basename")["test_has_train_match_t1"].astype(bool)


def leakage_reference() -> dict:
    """The P1 finding that labels every official row: share of official test with a train near-duplicate at NCC 0.98."""
    sweep = json.loads((METRICS / "p1_duplicates_near.json").read_text())["metrics"]["sweep"]
    row = next(s for s in sweep if s["threshold"] == 0.98)["test_with_train_match"]
    return {"json": "reports/metrics/p1_duplicates_near.json", "threshold": 0.98, **row}


def official_label(ref: dict) -> str:
    return f"paper-comparable, leakage-affected: {ref['pct']}% near-duplicates"


# ------------------------------------------------------------------ official-only rows
def subgroup_fn(order: list[str]) -> Callable[[pd.DataFrame], dict[str, float]]:
    """Metrics of one near-duplicate group. All no-tumor images have no train duplicate, so the 4-class macro-F1 of the "yes" group
    is undefined and the two groups are compared on the tumor classes as well."""
    no_idx = order.index("no")
    tumor = [i for i in range(len(order)) if i != no_idx]

    def fn(d: pd.DataFrame) -> dict[str, float]:
        y, pred = d["true_idx"].to_numpy(), d["_pred"].to_numpy()
        prf = per_class_prf(confusion_matrix(y, pred, len(order)))
        is_tumor = y != no_idx
        out = {
            "accuracy": float((y == pred).mean()),
            "macro_f1": float(prf["f1"].mean()),
            "accuracy_tumor_images": float((y == pred)[is_tumor].mean()) if is_tumor.any() else float("nan"),
            "macro_f1_tumor_classes": float(prf["f1"][tumor].mean()),
        }
        out.update({f"recall_{c}": float(prf["recall"][i]) for i, c in enumerate(order)})
        return out

    return fn


def by_near_duplicate(
    df: pd.DataFrame,
    preds: dict[str, np.ndarray],
    flags: pd.Series,
    order: list[str],
    cluster_col: str,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    has = flags.reindex(df["image_id"])
    if has.isna().any():
        raise ValueError("official images without a near-duplicate flag")
    has = has.to_numpy(bool)
    out = {}
    for group, mask in (("yes", has), ("no", ~has)):
        sub = df[mask]
        out[group] = {
            "n": int(mask.sum()),
            "n_per_class": {c: int((sub["true_idx"] == i).sum()) for i, c in enumerate(order)},
            "rules": {
                r: cluster_bootstrap(subgroup_fn(order), sub.assign(_pred=p[mask]), cluster_col, n_boot, seed)
                for r, p in preds.items()
            },
        }
    return out


def gap_fn(order: list[str]) -> Callable[[pd.DataFrame], dict[str, float]]:
    def fn(d: pd.DataFrame) -> dict[str, float]:
        y, pred = d["true_idx"].to_numpy(), d["_pred"].to_numpy()
        prf = per_class_prf(confusion_matrix(y, pred, len(order)))
        return {
            "macro_f1": float(prf["f1"].mean()),
            "accuracy": float((y == pred).mean()),
            "balanced_accuracy": float(prf["recall"].mean()),
        }

    return fn


def official_internal_gap(
    paths: Paths, order: list[str], thresholds: dict, n_boot: int = N_BOOT, seed: int = SEED
) -> dict:
    """official minus internal-test (positive = the leakage-affected set scores higher)."""
    off, internal = predictions(paths, CLS_RUN, "official"), predictions(paths, CLS_RUN, "internal_test")
    p_off, p_int = rule_predictions(off, order, thresholds), rule_predictions(internal, order, thresholds)
    return {
        "definition": "official minus internal-test; positive = higher on the leakage-affected official test",
        "bootstrap": {
            "method": "clusters of each set resampled independently",
            "cluster_cols": ["split_group_all", "split_group"],
            "n_resamples": n_boot,
            "seed": seed,
        },
        "caveat": "the two sets also differ in class mix and image sources, so the gap is not only the effect of leakage",
        "rules": {
            r: cluster_bootstrap_difference(
                gap_fn(order),
                off.assign(_pred=p_off[r]),
                "split_group_all",
                internal.assign(_pred=p_int[r]),
                "split_group",
                n_boot,
                seed,
            )
            for r in p_off
        },
    }


def partner_locations(ref: dict) -> tuple[pd.Series, int]:
    """(official basename -> where its tier-1 train partner sits, number of training rows of the final model).

    Images without a partner are absent. One place per image (an OVERLAP_NAMES key): the model's own training rows win over
    fold-0 val, which wins over internal-test, because contact with training is what could help the score.
    """
    meta = pd.read_parquet(
        repo_path("data/processed/metadata.parquet"), columns=["basename", "role", "fold"]
    ).set_index("basename")
    trained = set(meta.index[(meta["role"] == "dev") & (meta["fold"] != 0).fillna(False)])
    where = (
        ("in_model_training_rows", trained),
        ("else_in_fold0_val", set(meta.index[(meta["role"] == "dev") & (meta["fold"] == 0).fillna(False)])),
        ("else_in_internal_test", set(meta.index[meta["role"] == "internal_test"])),
    )
    pairs = pd.read_parquet(
        repo_path("data/processed/dup_pairs_t1.parquet"),
        columns=["basename_a", "basename_b", "split_a", "split_b", "ncc"],
    )
    pairs = pairs[(pairs["ncc"] >= ref["threshold"]) & (pairs["split_a"] != pairs["split_b"])]
    test_is_a = pairs["split_a"] == "test"
    partners = (
        pd.DataFrame(
            {
                "test": np.where(test_is_a, pairs["basename_a"], pairs["basename_b"]),
                "train": np.where(test_is_a, pairs["basename_b"], pairs["basename_a"]),
            }
        )
        .groupby("test")["train"]
        .agg(set)
    )
    if len(partners) != ref["n"]:
        raise ValueError(f"{len(partners)} official images with a train partner, P1 reports {ref['n']}")
    places = partners.map(
        lambda train: next((name for name, ids in where if train & ids), "else_only_excluded_or_dropped")
    )
    return places, len(trained)


def model_overlap(ref: dict) -> dict:
    """Where the train near-duplicates of the official test sit, relative to what the final model was trained on. Counts only.

    "Has a train near-duplicate" refers to the whole official train, but the model saw dev folds != 0 only (D-018): a copy of an
    internal-test or fold-0 image was never trained on. An overlap audit (L1): nothing is fitted by these groups.
    """
    places, n_trained = partner_locations(ref)
    counts = {name: int((places == name).sum()) for name in OVERLAP_NAMES}
    return {
        "definition": "each official test image with a tier-1 near-duplicate in official train, counted once, at the first place that holds one",
        "source": "data/processed/dup_pairs_t1.parquet and metadata.parquet (role, fold)",
        "model_run_id": CLS_RUN,
        "n_model_training_rows": n_trained,
        "n_official": ref["denominator"],
        "n_with_train_near_duplicate": int(len(places)),
        "counts": counts,
    }


def partner_group_fn(order: list[str]) -> Callable[[pd.DataFrame], dict[str, float]]:
    """Accuracy over all images and over tumor images only (no-tumor images never have a partner, so only the latter compares)."""
    no_idx = order.index("no")

    def fn(d: pd.DataFrame) -> dict[str, float]:
        y, pred = d["true_idx"].to_numpy(), d["_pred"].to_numpy()
        is_tumor = y != no_idx
        return {
            "accuracy": float((y == pred).mean()),
            "accuracy_tumor_images": float((y == pred)[is_tumor].mean()) if is_tumor.any() else float("nan"),
        }

    return fn


def by_partner_location(
    df: pd.DataFrame,
    preds: dict[str, np.ndarray],
    places: pd.Series,
    order: list[str],
    cluster_col: str,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Accuracy per partner location, from saved predictions. The excluded-or-dropped group is too small: counts only."""
    where = places.reindex(df["image_id"]).fillna(NO_PARTNER).to_numpy()
    groups = {}
    for group in PARTNER_GROUPS:
        mask = where == group
        sub = df[mask]
        n_no = int((sub["true_idx"] == order.index("no")).sum())
        rec = {
            "label": PARTNER_GROUPS[group],
            "n": int(mask.sum()),
            "n_tumor": int(mask.sum()) - n_no,
            "n_no_tumor": n_no,
            "n_clusters": int(sub[cluster_col].nunique()),
            "n_per_class": {c: int((sub["true_idx"] == i).sum()) for i, c in enumerate(order)},
        }
        if group != "else_only_excluded_or_dropped" and mask.any():
            rec["rules"] = {
                r: cluster_bootstrap(partner_group_fn(order), sub.assign(_pred=p[mask]), cluster_col, n_boot, seed)
                for r, p in preds.items()
            }
        groups[group] = rec
    if sum(g["n"] for g in groups.values()) != len(df):
        raise ValueError("partner groups do not add up to the set")
    return {
        "groups": groups,
        "comparison": partner_comparison(groups),
        "cluster_col": cluster_col,
        "bootstrap": {"n_resamples": n_boot, "seed": seed, "level": 0.95},
        "source": "saved predictions of the single official --final run; data/processed/dup_pairs_t1.parquet and metadata.parquet",
    }


def partner_comparison(groups: dict) -> dict:
    """(a) trained-on partner vs (e) no partner on tumor images: the closest available estimate of the memorization benefit.

    Overlapping intervals are read as "no clear evidence". The groups differ in class mix, so this is not a controlled test.
    """
    out = {"a": "in_model_training_rows", "e": NO_PARTNER, "metric": "accuracy_tumor_images", "rules": {}}
    if not all("rules" in groups[g] for g in (out["a"], out["e"])):
        return out
    for r in groups[out["a"]]["rules"]:
        a, e = (groups[out[k]]["rules"][r][out["metric"]] for k in ("a", "e"))
        overlap = a["lo"] <= e["hi"] and e["lo"] <= a["hi"]
        out["rules"][r] = {
            "difference_points": a["point"] - e["point"],
            "intervals_overlap": bool(overlap),
            "reading": "no clear evidence" if overlap else "intervals do not overlap",
        }
    return out


# ------------------------------------------------------------------ one summary per set
def eval_summary(paths: Paths, split: str, ref: dict, flags: pd.Series | None = None, n_boot: int = N_BOOT) -> dict:
    """p3_eval_<set>.json metrics: the classifier's run JSON plus, for the official set, the rows derived from its predictions."""
    rec = run_json(paths, CLS_RUN, split)
    m = rec["metrics"]
    order = m["class_order"]
    out = {
        "model_run_id": CLS_RUN,
        "set": split,
        "set_label": m["split_label"],
        "source_json": rel(paths.metrics / f"{CLS_RUN}_{split}.json"),
        "predictions": rel(paths.predictions / f"{CLS_RUN}_{split}.parquet"),
        "run_git_hash": rec["git_hash"],
        "run_git_dirty": rec["git_dirty"],
        "run_timestamp": rec["timestamp"],
        "checkpoint_sha256": m["checkpoint_sha256"],
        "class_order": order,
        "n": m["n"],
        "cluster_col": m["cluster_col"],
        "bootstrap": m["bootstrap"],
        "temperature": m["temperature"],
        "primary_rule": m["primary_rule"],
        "rule_labels": m["rule_labels"],
        "rule_thresholds": m["rule_thresholds"],
        "rules": m["rules"],
        "ece": m["ece"],
        "small_n_note": "classes listed in small_n_classes have n < 30: their per-class intervals are wide (small n)",
        "red_flag_accuracy_ge_99": m["red_flag_accuracy_ge_99"],
    }
    if split == "official":
        df = predictions(paths, CLS_RUN, split)
        preds = rule_predictions(df, order, m["rule_thresholds"])
        out["row_label"] = official_label(ref)
        out["leakage_reference"] = ref
        keep = ~df["is_excluded"].to_numpy(bool)
        out["minus_exclusions"] = {
            "label": f"official minus the {int((~keep).sum())} exclusions — {official_label(ref)}",
            "n_removed": int((~keep).sum()),
            "rules": {
                r: evaluate_rule(df[keep], p[keep], order, m["cluster_col"], "tumor4", n_boot, SEED)["overall"]
                for r, p in preds.items()
            },
        }
        out["by_train_near_duplicate"] = {
            "label": official_label(ref),
            "source": "metadata.parquet test_has_train_match_t1 (P1 tier-1)",
            **by_near_duplicate(df, preds, load_flags(flags), order, m["cluster_col"], n_boot),
        }
        out["gap_official_minus_internal"] = official_internal_gap(paths, order, m["rule_thresholds"], n_boot)
        out["near_duplicates_vs_model_training"] = model_overlap(ref)
        out["leakage_by_partner_location"] = {
            "label": official_label(ref),
            **by_partner_location(df, preds, partner_locations(ref)[0], order, m["cluster_col"], n_boot),
        }
    return out


def load_flags(flags: pd.Series | None) -> pd.Series:
    return near_duplicate_flags() if flags is None else flags


# ------------------------------------------------------------------ baseline vs final
def _core_row(rec: dict, rule: str) -> dict:
    o = rec["metrics"]["rules"][rule]["overall"]
    return {"n": o["n"], **{k: o["ci95"][k] for k in CORE}}


def baseline_vs_final(paths: Paths, val_a15_name: str = f"{CLS_RUN}_val_a15.json") -> dict:
    """Every ladder row and the final classifier (primary and argmax): fold-0 val, internal-test, official."""
    rows = []
    for run_id, rung in LADDER:
        files = {"val": f"{run_id}_val.json", **{s: f"{run_id}_{s}.json" for s in BASELINE_SETS}}
        rows.append(
            {
                "rung": rung,
                "run_id": run_id,
                "model": read(paths, files["val"])["config"]["model"]["name"],
                "rule": "argmax",
                "sets": {
                    s: {"json": rel(paths.metrics / f), **_core_row(read(paths, f), "argmax")} for s, f in files.items()
                },
            }
        )
    model = read(paths, f"{CLS_RUN}_val.json")["config"]["model"]["name"]
    for rule in ("threshold", "argmax"):
        files = {
            "val": val_a15_name if rule == "threshold" else f"{CLS_RUN}_val.json",
            **{s: f"{CLS_RUN}_{s}.json" for s in BASELINE_SETS},
        }
        rows.append(
            {
                "rung": f"final classifier, {RULE_SHORT[rule]}",
                "run_id": CLS_RUN,
                "model": model,
                "rule": rule,
                "sets": {
                    s: {"json": rel(paths.metrics / f), **_core_row(read(paths, f), rule)} for s, f in files.items()
                },
            }
        )
    refs = json.loads((METRICS / "p3_baselines.json").read_text())["metrics"]["reference_rows"]
    return {
        "rows": rows,
        "metrics_columns": list(CORE),
        "official_label": official_label(leakage_reference()),
        "reference_rows": [
            {**r, "note": "P2 dev CV, reference only"} for r in refs if r["label"].startswith("file-metadata")
        ],
    }


# ------------------------------------------------------------------ A12 shortcut checks
def shortcut_checks(paths: Paths) -> dict:
    """Everything from the single internal-test run of the classifier (plus the scale-only probe's own internal-test row)."""
    rec = run_json(paths, CLS_RUN, "internal_test")
    m = rec["metrics"]
    cf = m["counterfactual"]
    rules = {cf["rule"]: cf["variants"], **{r: v["variants"] for r, v in cf["other_rules"].items()}}
    flips = []
    for rule, variants in rules.items():
        for name, v in variants.items():
            block = v["non_identity"]
            groups = [("overall", block["overall"])] + [(f"class {k}", b) for k, b in block["per_class"].items()]
            groups += [(f"bin {k}", b) for k, b in block.get("per_scale_bin", {}).items()]
            for group, b in groups:
                if b.get("n"):
                    b["sparse"] = b["n"] < SPARSE_N_BIN
                    if b["flip_rate"]["point"] is not None:
                        flips.append((b["flip_rate"]["point"], rule, name, group, b["n"]))
    top = max(flips)
    pre = load_config(repo_path("configs/preprocess.yaml"))["data"]["resolution_reference"]
    scale = run_json(paths, SCALE_PROBE_RUN, "internal_test")
    return {
        "model_run_id": CLS_RUN,
        "source_json": rel(paths.metrics / f"{CLS_RUN}_internal_test.json"),
        "counterfactual": {
            **{k: cf[k] for k in ("target_side_px", "temperature", "definitions", "bootstrap")},
            "threshold_primary": cf["threshold"],
            "rules": {r: {"variants": v} for r, v in rules.items()},
        },
        "per_scale_bin": {
            "inner_edges_px": pre["scale_bin_inner_edges_px"],
            "sparse_below_n": SPARSE_N_BIN,
            "rules": {r: m["rules"][r]["per_scale_bin"] for r in m["rules"]},
        },
        "scale_only_probe_internal_test": {
            "run_id": SCALE_PROBE_RUN,
            "json": rel(paths.metrics / f"{SCALE_PROBE_RUN}_internal_test.json"),
            **_core_row(scale, "argmax"),
        },
        "cnn_internal_test": {r: _core_row(rec, r) for r in ("threshold", "argmax")},
        "red_flag": {
            "flip_rate_limit": FLIP_RED_FLAG,
            "max_flip_rate": top[0],
            "rule": top[1],
            "variant": top[2],
            "group": top[3],
            "n": top[4],
            "triggered": top[0] > FLIP_RED_FLAG,
            "scope": "non-identity images; overall, per class and per scale bin; both rules, both variants",
        },
    }


# ------------------------------------------------------------------ the headline table (markdown, generated)
def num(x: float | None) -> str:
    return "—" if x is None else f"{x:.4f}"


def ci(rec: dict, signed: bool = False) -> str:
    if rec["point"] is None:
        return "undefined"
    f = "{:+.4f}" if signed else "{:.4f}"
    return f"{f.format(rec['point'])} [{f.format(rec['lo'])}, {f.format(rec['hi'])}]"


def _table(marker: str, title: str, header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        f"<!-- table:{marker} -->",
        f"**{title}**",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *["| " + " | ".join(r) + " |" for r in rows],
        "",
    ]


def log_rows(experiments_md: Path) -> list[str]:
    """The test-set log rows of the (model, set) pairs of this task, in log order, copied verbatim."""
    out = []
    lines = experiments_md.read_text(encoding="utf-8").split("\n")
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if (
            ln.startswith("|")
            and len(cells) >= 4
            and cells[3]
            and (cells[1], cells[3].split()[0].replace("-", "_")) in EXPECTED_PAIRS
        ):
            out.append(ln)
    return out


def headline_table(paths: Paths) -> str:
    evals = {s: read(paths, f"p3_eval_{s}.json") for s in SETS}
    ladder, short, plane = (
        read(paths, "p3_baseline_vs_final.json")["metrics"],
        read(paths, "p3_shortcut_checks.json")["metrics"],
        read(paths, "p3_plane_eval.json")["metrics"],
    )
    off_label = evals["official"]["metrics"]["row_label"]
    lines = [
        "# P3 headline results",
        "",
        "Generated by `python -m btmri.eval.final_report` from the JSON files named in each table; do not edit. "
        "Brackets are 95% cluster-bootstrap intervals (1,000 resamples, seed 42). Tumor = glioma, meningioma or pituitary.",
        f"Every row marked official is **{off_label}**.",
        "",
    ]
    head = [
        "rule",
        "accuracy",
        "balanced acc.",
        "macro-F1",
        "tumor sens.",
        "tumor spec.",
        "macro ROC-AUC",
        "binary ROC-AUC",
        "binary PR-AUC",
        "ECE T-scaled (uncal.)",
    ]
    keys = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "tumor_sensitivity",
        "tumor_specificity",
        "macro_roc_auc_ovr",
        "tumor_roc_auc",
        "tumor_pr_auc",
    ]

    def rule_row(label: str, overall: dict, ece_cell: str) -> list[str]:
        return [label, *[ci(overall["ci95"][k]) for k in keys], ece_cell]

    for s in SETS:
        m = evals[s]["metrics"]
        ece_cell = f"{num(m['ece']['temperature_scaled'])} ({num(m['ece']['uncalibrated'])})"
        rows = [rule_row(RULE_SHORT[r], m["rules"][r]["overall"], ece_cell) for r in RULES]
        title = f"{SET_NAME[s]} — n = {m['n']} — `reports/metrics/p3_eval_{s}.json`"
        if s == "official":
            title = f"official, all {m['n']} as released ({off_label}) — `reports/metrics/p3_eval_official.json`"
            sub = m["minus_exclusions"]
            rows += [
                rule_row(f"{RULE_SHORT[r]}, minus {sub['n_removed']} exclusions", sub["rules"][r], "—") for r in RULES
            ]
        lines += _table(f"set:{s}", title, head, rows)

    degenerate = {
        s: max(v["n_degenerate"] for r in evals[s]["metrics"]["rules"].values() for v in r["overall"]["ci95"].values())
        for s in SETS
    }
    lines += [
        "Most degenerate bootstrap resamples (`n_degenerate`) of any overall interval above: "
        + ", ".join(f"{SET_NAME[s]} {degenerate[s]}" for s in SETS)
        + ".",
        "",
    ]

    rows = []
    for s in SETS:
        o = evals[s]["metrics"]["rules"]["threshold"]["overall"]
        for c in evals[s]["metrics"]["class_order"]:
            wide = " wide (small n)" if c in o["small_n_classes"] else ""
            rows.append(
                [
                    SET_NAME[s],
                    CLASS_NAMES[c] + wide,
                    str(o["panel"]["per_class"][c]["support"]),
                    *[ci(o["ci95"][f"{k}_{c}"]) for k in ("precision", "recall", "f1")],
                ]
            )
    lines += _table(
        "per_class",
        "Per class, primary rule — `reports/metrics/p3_eval_<set>.json`",
        ["set", "class", "n", "precision", "recall", "F1"],
        rows,
    )

    off = evals["official"]["metrics"]
    gap = off["gap_official_minus_internal"]
    lines += _table(
        "gap",
        "Official minus internal-test (positive = higher on the leakage-affected official test) — "
        "`reports/metrics/p3_eval_official.json`",
        ["rule", "Δ macro-F1", "Δ accuracy", "Δ balanced acc."],
        [[RULE_SHORT[r], *[ci(gap["rules"][r][k], signed=True) for k in GAP_KEYS]] for r in ("threshold", "argmax")],
    )
    dup = off["by_train_near_duplicate"]
    rows = []
    for g in ("yes", "no"):
        for r in ("threshold", "argmax"):
            v = dup[g]["rules"][r]
            rows.append(
                [
                    g,
                    RULE_SHORT[r],
                    str(dup[g]["n"]),
                    str(dup[g]["n_per_class"]["no"]),
                    *[ci(v[k]) for k in ("accuracy", "macro_f1", "accuracy_tumor_images", "macro_f1_tumor_classes")],
                ]
            )
    lines += _table(
        "near_duplicate",
        f"Official split by 'has a train near-duplicate (P1 tier-1)' ({off_label}) — "
        "`reports/metrics/p3_eval_official.json`",
        [
            "train near-duplicate",
            "rule",
            "n",
            "of which no tumor",
            "accuracy",
            "macro-F1 (4-class)",
            "accuracy, tumor images",
            "macro-F1, tumor classes",
        ],
        rows,
    )

    over = off["near_duplicates_vs_model_training"]
    lines += _table(
        "overlap",
        f"Where the train near-duplicates sit: of {over['n_official']} official images, {over['n_with_train_near_duplicate']} "
        f"have one in official train; {over['model_run_id']} was trained on {over['n_model_training_rows']} official-train images "
        "(counts only) — `reports/metrics/p3_eval_official.json`",
        ["near-duplicate partner", "official images"],
        [[OVERLAP_NAMES[k], str(v)] for k, v in over["counts"].items()],
    )

    part = off["leakage_by_partner_location"]
    rows = []
    for g in part["groups"].values():
        for r in RULES:
            v = g.get("rules", {}).get(r)
            rows.append(
                [
                    g["label"],
                    RULE_SHORT[r],
                    str(g["n"]),
                    str(g["n_no_tumor"]),
                    *([ci(v["accuracy"]), ci(v["accuracy_tumor_images"])] if v else ["counts only", "counts only"]),
                ]
            )
    lines += _table(
        "partner",
        f"Official accuracy by where the P1 tier-1 train partner sits ({off_label}) — "
        "`reports/metrics/p3_eval_official.json` → leakage_by_partner_location",
        ["partner location", "rule", "n", "of which no tumor", "accuracy", "accuracy, tumor images"],
        rows,
    )
    lines += [
        "(a) against (e), tumor images: "
        + "; ".join(
            f"{RULE_SHORT[r]} difference {v['difference_points']:+.4f}, {v['reading']}"
            for r, v in part["comparison"]["rules"].items()
        )
        + ". The groups differ in class mix.",
        "",
    ]

    rows = []
    for r in ladder["rows"]:
        for s in ("val", *BASELINE_SETS):
            v = r["sets"][s]
            name = {"val": "fold-0 val", "internal_test": "internal-test", "official": "official (leakage-affected)"}[s]
            rows.append([r["rung"], r["run_id"], name, *[ci(v[k]) for k in CORE]])
    lines += _table(
        "ladder",
        "Baseline vs final (baselines: argmax) — `reports/metrics/p3_baseline_vs_final.json`",
        ["model", "run ID", "set", "macro-F1", "balanced acc.", "accuracy", "tumor sens.", "tumor spec."],
        rows,
    )
    lines += _table(
        "reference",
        "P2 file-metadata probe — **P2 dev CV, reference only** — `reports/metrics/p3_baseline_vs_final.json`",
        ["probe", "macro-F1", "balanced acc.", "accuracy"],
        [
            [r["label"], *[num(r["mean"][k]) for k in ("macro_f1", "balanced_accuracy", "accuracy")]]
            for r in ladder["reference_rows"]
        ],
    )

    rows = []
    for rule in ("threshold", "argmax"):
        for name, v in short["counterfactual"]["rules"][rule]["variants"].items():
            block = v["non_identity"]
            groups = [("all tumor", block["overall"])] + [(CLASS_NAMES[k], b) for k, b in block["per_class"].items()]
            groups += [(f"scale bin {k}", b) for k, b in block.get("per_scale_bin", {}).items()]
            for group, b in groups:
                if not b.get("n"):
                    continue
                rows.append(
                    [
                        RULE_SHORT[rule],
                        name,
                        group + (" (sparse)" if b.get("sparse") else ""),
                        str(b["n"]),
                        ci(b["flip_rate"]),
                        ci(b["delta_p_no"], signed=True),
                    ]
                )
    first = next(iter(short["counterfactual"]["rules"]["threshold"]["variants"].values()))
    flag = short["red_flag"]
    lines += _table(
        "shortcut",
        f"Resolution counterfactual on internal-test tumor images (target {short['counterfactual']['target_side_px']} px; "
        f"non-identity images; n_tumor = {first['n_tumor']}, n_identity = {first['n_identity']}) — `reports/metrics/p3_shortcut_checks.json`",
        ["rule", "variant", "group", "n", "flip rate to no tumor", "mean ΔP(no tumor), T-scaled"],
        rows,
    )
    lines += [
        f"Largest flip rate {num(flag['max_flip_rate'])} ({flag['rule']}, {flag['variant']}, {flag['group']}); limit {flag['flip_rate_limit']:.2f}; "
        f"red flag: {'YES' if flag['triggered'] else 'no'}.",
        "",
    ]

    order = evals["internal_test"]["metrics"]["class_order"]
    rows = []
    for b, v in short["per_scale_bin"]["rules"]["threshold"].items():
        cells = []
        for c in order:
            pc = v["per_class"][c]
            cells.append(f"{num(pc['recall'])} (n={pc['n']}{', sparse' if pc['sparse'] else ''})")
        rows.append([b + (" (sparse)" if v["sparse"] else ""), str(v["n"]), num(v["accuracy"]), *cells])
    lines += _table(
        "scale_bins",
        f"Internal-test by original-scale bin, primary rule (dev quartile edges {short['per_scale_bin']['inner_edges_px']} px) — "
        "`reports/metrics/p3_shortcut_checks.json`",
        ["bin", "n", "accuracy", *[f"recall {CLASS_NAMES[c]}" for c in order]],
        rows,
    )
    probe = short["scale_only_probe_internal_test"]
    rows = [[f"scale-only probe ({probe['run_id']})", *[ci(probe[k]) for k in CORE]]]
    rows += [
        [f"CNN {RULE_SHORT[r]}", *[ci(short["cnn_internal_test"][r][k]) for k in CORE]] for r in ("threshold", "argmax")
    ]
    lines += _table(
        "scale_probe",
        "Scale-only probe beside the CNN, internal-test — `reports/metrics/p3_shortcut_checks.json`",
        ["model", "macro-F1", "balanced acc.", "accuracy", "tumor sens.", "tumor spec."],
        rows,
    )

    rows = []
    for s in SETS:
        sec = plane["sections"][s]
        rows.append(
            [
                SET_NAME[s],
                str(sec["n"]),
                ci(sec["ci95"]["accuracy"]),
                ci(sec["ci95"]["macro_f1"]),
                *[num(sec["per_plane"][p]["accuracy"]) if p in sec["per_plane"] else "—" for p in ("ax", "co", "sa")],
                str(sec["n_errors"]),
                str(sec["label_noisy"]["n"]),
            ]
        )
    lines += _table(
        "plane",
        f"Plane classifier {plane['model_run_id']} (official: {off_label}) — `reports/metrics/p3_plane_eval.json`",
        [
            "set",
            "n",
            "accuracy",
            "macro-F1",
            "axial",
            "coronal",
            "sagittal",
            "errors",
            "plane_label_noisy, listed apart",
        ],
        rows,
    )

    logged = log_rows(paths.experiments_md)
    lines += [
        "<!-- table:test_log -->",
        f"**Test-set evaluation log rows of P3.6 ({len(logged)}) — `docs/03_EXPERIMENTS.md`**",
        "",
        "| date-time | run ID | model run evaluated | test set | reason | metrics JSON | approved by |",
        "|---|---|---|---|---|---|---|",
        *logged,
        "",
    ]
    return "\n".join(lines)


def write_summaries(paths: Paths = Paths(), n_boot: int = N_BOOT, flags: pd.Series | None = None) -> None:
    """All summary JSONs (p3_plane_eval.json must already hold the test sections) and the headline table."""
    ref = leakage_reference()

    def write(name: str, rep_id: str, metrics: dict, artifacts: list[str], split: str, inputs: dict) -> None:
        path = paths.metrics / name
        write_metrics_json(
            path,
            run_id=rep_id,
            phase=3,
            task="REP",
            cfg=cr.comparison_config(inputs),
            metrics=metrics,
            artifacts=[rel(path), *artifacts],
            split=split,
        )
        print("->", rel(path))

    for s in SETS:
        m = eval_summary(paths, s, ref, flags, n_boot)
        write(
            f"p3_eval_{s}.json",
            REP_IDS[s],
            m,
            [m["source_json"], m["predictions"]],
            m["set_label"],
            {"report": "eval_summary", "run_id_model": CLS_RUN, "set": s},
        )
    ladder = baseline_vs_final(paths)
    write(
        "p3_baseline_vs_final.json",
        LADDER_REP_ID,
        ladder,
        sorted({v["json"] for r in ladder["rows"] for v in r["sets"].values()}),
        "dev fold 0 validation, internal_test, official",
        {"report": "baseline_vs_final", "runs": [r for r, _ in LADDER] + [CLS_RUN]},
    )
    short = shortcut_checks(paths)
    write(
        "p3_shortcut_checks.json",
        SHORTCUT_REP_ID,
        short,
        [short["source_json"], short["scale_only_probe_internal_test"]["json"]],
        "internal_test",
        {"report": "shortcut_checks", "run_id_model": CLS_RUN},
    )
    (paths.metrics / TABLE_NAME).write_text(headline_table(paths) + "\n", encoding="utf-8")
    print("->", rel(paths.metrics / TABLE_NAME))


def main() -> None:
    write_summaries()


if __name__ == "__main__":
    main()
