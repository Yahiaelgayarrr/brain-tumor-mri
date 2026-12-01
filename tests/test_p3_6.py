"""P3.6: rule files, the two-sample bootstrap, the official subgroup metrics, and the headline table against its JSON files."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from btmri.eval import apply_a15
from btmri.eval import final_report as F
from btmri.eval.bootstrap import cluster_bootstrap_difference
from btmri.eval.calibration import load_rule_set
from btmri.utils.paths import METRICS

ORDER = ["gl", "me", "pi", "no"]


def test_rule_set_needs_the_exact_pre_registered_value(tmp_path):
    assert load_rule_set(tmp_path) == {"labels": {"argmax": "plain argmax"}, "extra_thresholds": {}}
    rec = {
        "temperature": 1.0,
        "threshold": 0.5,
        "rule": "A15: x",
        "secondary_rules": ["argmax", "t_rule 0.969 (pre-registered)"],
    }
    (tmp_path / "threshold.json").write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="t_rule"):
        load_rule_set(tmp_path)
    (tmp_path / "threshold.json").write_text(json.dumps({**rec, "t_rule": 0.968970169241228}))
    assert load_rule_set(tmp_path)["extra_thresholds"] == {"t_rule": 0.968970169241228}
    (tmp_path / "threshold.json").write_text(json.dumps({**rec, "secondary_rules": ["best on test"]}))
    with pytest.raises(ValueError, match="unknown"):
        load_rule_set(tmp_path)


def test_a15_record_takes_t_rule_from_the_candidates_not_from_its_label():
    metrics = {"temperature": 0.7, "candidates": {"t_rule": {"threshold": 0.968970169241228}}}
    rec = apply_a15.threshold_record(metrics, 0.7)
    assert rec["threshold"] == 0.5 and rec["t_rule"] == 0.968970169241228 and rec["secondary_rules"][0] == "argmax"
    with pytest.raises(ValueError, match="temperature"):
        apply_a15.threshold_record(metrics, 0.8)


def test_difference_bootstrap_point_and_interval():
    a = pd.DataFrame({"x": [1.0, 1.0, 1.0, 1.0], "g": list("abcd")})
    b = pd.DataFrame({"x": [0.0, 1.0, 0.0, 1.0], "h": list("abcd")})
    out = cluster_bootstrap_difference(lambda d: {"mean": float(d["x"].mean())}, a, "g", b, "h", n=200, seed=1)["mean"]
    assert out["point"] == pytest.approx(0.5) and out["lo"] <= 0.5 <= out["hi"] and out["n_degenerate"] == 0
    assert 0.0 <= out["lo"] and out["hi"] <= 1.0
    with pytest.raises(ValueError):
        cluster_bootstrap_difference(lambda d: {"mean": 0.0}, a.assign(g=None), "g", b, "h", n=5)


def test_near_duplicate_groups_on_a_toy_example():
    # "yes" group: three tumor images, one missed; no no-tumor image, so the 4-class macro-F1 is undefined there
    out = F.subgroup_fn(ORDER)(pd.DataFrame({"true_idx": [0, 1, 2], "_pred": [0, 3, 2]}))
    assert out["accuracy"] == pytest.approx(2 / 3) and np.isnan(out["macro_f1"])
    assert out["macro_f1_tumor_classes"] == pytest.approx(2 / 3) and out["accuracy_tumor_images"] == pytest.approx(
        2 / 3
    )
    df = pd.DataFrame({"image_id": list("abcdef"), "true_idx": [0, 1, 2, 3, 0, 1], "g": list("abcdef")})
    flags = pd.Series([True, True, True, False, False, False], index=list("abcdef"))
    res = F.by_near_duplicate(df, {"argmax": np.array([0, 1, 2, 3, 0, 1])}, flags, ORDER, "g", n_boot=20)
    assert res["yes"]["n"] == 3 and res["yes"]["n_per_class"]["no"] == 0 and res["no"]["n_per_class"]["no"] == 1
    with pytest.raises(ValueError, match="flag"):
        F.by_near_duplicate(df, {"argmax": np.zeros(6, int)}, flags.drop("a"), ORDER, "g", n_boot=5)


def test_expected_pairs_are_the_18_evaluations():
    assert len(F.EXPECTED_PAIRS) == len(set(F.EXPECTED_PAIRS)) == 18
    assert (
        sum(r == F.CLS_RUN for r, _ in F.EXPECTED_PAIRS) == 4 and sum(r == F.PLN_RUN for r, _ in F.EXPECTED_PAIRS) == 4
    )
    assert {s for r, s in F.EXPECTED_PAIRS if r.startswith("P3-BAS")} == {"internal_test", "official"}


def test_partner_location_groups_on_a_toy_example():
    df = pd.DataFrame({"image_id": list("abcdef"), "true_idx": [0, 1, 2, 3, 3, 0], "g": list("abcdef")})
    places = pd.Series(
        {"a": "in_model_training_rows", "b": "in_model_training_rows", "c": "else_only_excluded_or_dropped"}
    )
    out = F.by_partner_location(df, {"argmax": np.array([0, 3, 2, 3, 0, 0])}, places, ORDER, "g", n_boot=20)
    g = out["groups"]
    assert (
        g["in_model_training_rows"]["n"] == 2
        and g["in_model_training_rows"]["rules"]["argmax"]["accuracy"]["point"] == 0.5
    )
    assert "rules" not in g["else_only_excluded_or_dropped"] and g["else_only_excluded_or_dropped"]["n"] == 1
    e = g[F.NO_PARTNER]
    assert (e["n"], e["n_no_tumor"]) == (3, 2)
    assert e["rules"]["argmax"]["accuracy"]["point"] == pytest.approx(2 / 3)
    assert e["rules"]["argmax"]["accuracy_tumor_images"]["point"] == 1.0
    assert out["comparison"]["rules"]["argmax"]["difference_points"] == pytest.approx(-0.5)


# ------------------------------------------------------------------ the generated headline table vs the JSON files
TABLE = METRICS / F.TABLE_NAME
SET_OF = {v: k for k, v in F.SET_NAME.items()}
RULE_OF = {v: k for k, v in F.RULE_SHORT.items()}
CLASS_OF = {v: k for k, v in F.CLASS_NAMES.items()}
NUMBER = re.compile(r"[-+]?\d+\.\d{4}")


def _json(name: str) -> dict:
    return json.loads((METRICS / name).read_text())["metrics"]


def _tables(text: str) -> dict[str, list[dict]]:
    out = {}
    for chunk in text.split("<!-- table:")[1:]:
        marker, body = chunk.split(" -->", 1)
        lines = [ln for ln in body.split("\n") if ln.startswith("|")]
        header = [c.strip() for c in lines[0].strip("|").split("|")]
        out[marker] = [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]
    return out


def _eq(cell: str, *values) -> int:
    """Every 4-decimal number of the cell equals the given JSON values, in order."""
    found = [float(x) for x in NUMBER.findall(cell)]
    want = [v for v in values if v is not None]
    assert len(found) == len(want), f"{cell!r} vs {want}"
    assert all(abs(f - w) <= 5.01e-5 for f, w in zip(found, want)), f"{cell!r} vs {want}"
    return len(want)


def _ci(cell: str, rec: dict) -> int:
    return _eq(cell, rec["point"], rec["lo"], rec["hi"])


@pytest.mark.skipif(not TABLE.exists(), reason="the headline table is generated after the --final runs")
def test_headline_table_numbers_equal_the_json_values():
    tables = _tables(TABLE.read_text())
    evals = {s: _json(f"p3_eval_{s}.json") for s in F.SETS}
    ladder, short, plane = (
        _json("p3_baseline_vs_final.json"),
        _json("p3_shortcut_checks.json"),
        _json("p3_plane_eval.json"),
    )
    n = 0
    cols = {
        "accuracy": "accuracy",
        "balanced acc.": "balanced_accuracy",
        "macro-F1": "macro_f1",
        "tumor sens.": "tumor_sensitivity",
        "tumor spec.": "tumor_specificity",
        "macro ROC-AUC": "macro_roc_auc_ovr",
        "binary ROC-AUC": "tumor_roc_auc",
        "binary PR-AUC": "tumor_pr_auc",
    }
    for s in F.SETS:
        rows = tables[f"set:{s}"]
        assert len(rows) == (6 if s == "official" else 3)  # incl. the t_rule row (A15)
        for row in rows:
            label, _, minus = row["rule"].partition(", minus ")
            rule = RULE_OF[label]
            block = evals[s]["minus_exclusions"]["rules"][rule] if minus else evals[s]["rules"][rule]["overall"]
            n += sum(_ci(row[c], block["ci95"][k]) for c, k in cols.items())
            if not minus:
                n += _eq(
                    row["ECE T-scaled (uncal.)"], evals[s]["ece"]["temperature_scaled"], evals[s]["ece"]["uncalibrated"]
                )
    assert len(tables["per_class"]) == 16
    for row in tables["per_class"]:
        s, code = SET_OF[row["set"]], CLASS_OF[row["class"].replace(" wide (small n)", "")]
        o = evals[s]["rules"]["threshold"]["overall"]
        assert int(row["n"]) == o["panel"]["per_class"][code]["support"]
        assert ("wide (small n)" in row["class"]) == (int(row["n"]) < 30)
        n += sum(
            _ci(row[c], o["ci95"][f"{k}_{code}"])
            for c, k in (("precision", "precision"), ("recall", "recall"), ("F1", "f1"))
        )
    for row in tables["gap"]:
        rec = evals["official"]["gap_official_minus_internal"]["rules"][RULE_OF[row["rule"]]]
        n += (
            _ci(row["Δ macro-F1"], rec["macro_f1"])
            + _ci(row["Δ accuracy"], rec["accuracy"])
            + _ci(row["Δ balanced acc."], rec["balanced_accuracy"])
        )
    for row in tables["near_duplicate"]:
        group = evals["official"]["by_train_near_duplicate"][row["train near-duplicate"]]
        rec = group["rules"][RULE_OF[row["rule"]]]
        assert int(row["n"]) == group["n"] and int(row["of which no tumor"]) == group["n_per_class"]["no"]
        for c, k in (
            ("accuracy", "accuracy"),
            ("macro-F1 (4-class)", "macro_f1"),
            ("accuracy, tumor images", "accuracy_tumor_images"),
            ("macro-F1, tumor classes", "macro_f1_tumor_classes"),
        ):
            n += _ci(row[c], rec[k]) if rec[k]["point"] is not None else int(row[c] != "undefined")
    over = evals["official"]["near_duplicates_vs_model_training"]
    for row, (key, count) in zip(tables["overlap"], over["counts"].items(), strict=True):
        assert row["near-duplicate partner"] == F.OVERLAP_NAMES[key] and int(row["official images"]) == count
    assert sum(over["counts"].values()) == over["n_with_train_near_duplicate"] == 566
    part = evals["official"]["leakage_by_partner_location"]["groups"]
    by_label = {g["label"]: g for g in part.values()}
    assert len(tables["partner"]) == 5 * 3 and sum(g["n"] for g in part.values()) == 1000
    for row in tables["partner"]:
        g = by_label[row["partner location"]]
        assert int(row["n"]) == g["n"] and int(row["of which no tumor"]) == g["n_no_tumor"]
        if "rules" not in g:
            assert row["accuracy"] == "counts only"
            continue
        rec = g["rules"][RULE_OF[row["rule"]]]
        n += _ci(row["accuracy"], rec["accuracy"]) + _ci(row["accuracy, tumor images"], rec["accuracy_tumor_images"])
    assert len(tables["ladder"]) == 7 * 3
    by_name = {r["rung"]: r for r in ladder["rows"]}
    set_of = {"fold-0 val": "val", "internal-test": "internal_test", "official (leakage-affected)": "official"}
    keys = (
        ("macro-F1", "macro_f1"),
        ("balanced acc.", "balanced_accuracy"),
        ("accuracy", "accuracy"),
        ("tumor sens.", "tumor_sensitivity"),
        ("tumor spec.", "tumor_specificity"),
    )
    for row in tables["ladder"]:
        rec = by_name[row["model"]]["sets"][set_of[row["set"]]]
        n += sum(_ci(row[c], rec[k]) for c, k in keys)
    for row, ref in zip(tables["reference"], ladder["reference_rows"], strict=True):
        n += sum(_eq(row[c], ref["mean"][k]) for c, k in keys[:3])
    for row in tables["shortcut"]:
        block = short["counterfactual"]["rules"][RULE_OF[row["rule"]]]["variants"][row["variant"]]["non_identity"]
        group = row["group"].replace(" (sparse)", "")
        if group == "all tumor":
            rec = block["overall"]
        elif group.startswith("scale bin "):
            rec = block["per_scale_bin"][group.removeprefix("scale bin ")]
        else:
            rec = block["per_class"][CLASS_OF[group]]
        assert int(row["n"]) == rec["n"]
        n += _ci(row["flip rate to no tumor"], rec["flip_rate"]) + _ci(
            row["mean ΔP(no tumor), T-scaled"], rec["delta_p_no"]
        )
    for row in tables["scale_bins"]:
        rec = short["per_scale_bin"]["rules"]["threshold"][row["bin"].replace(" (sparse)", "")]
        assert int(row["n"]) == rec["n"]
        n += _eq(row["accuracy"], rec["accuracy"])
        for code in ORDER:
            pc = rec["per_class"][code]
            n += _eq(row[f"recall {F.CLASS_NAMES[code]}"], pc["recall"])
            assert f"n={pc['n']}" in row[f"recall {F.CLASS_NAMES[code]}"]
    probe_rows = [
        short["scale_only_probe_internal_test"],
        short["cnn_internal_test"]["threshold"],
        short["cnn_internal_test"]["argmax"],
    ]
    for row, rec in zip(tables["scale_probe"], probe_rows, strict=True):
        n += sum(_ci(row[c], rec[k]) for c, k in keys)
    for row in tables["plane"]:
        sec = plane["sections"][SET_OF[row["set"]]]
        n += _ci(row["accuracy"], sec["ci95"]["accuracy"]) + _ci(row["macro-F1"], sec["ci95"]["macro_f1"])
        n += sum(
            _eq(row[c], sec["per_plane"][p]["accuracy"])
            for p, c in (("ax", "axial"), ("co", "coronal"), ("sa", "sagittal"))
        )
        assert int(row["n"]) == sec["n"] and int(row["errors"]) == sec["n_errors"]
    assert len(tables["test_log"]) == 18
    assert n > 500
