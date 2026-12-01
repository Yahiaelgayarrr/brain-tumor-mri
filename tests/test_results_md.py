"""P7.6: every value in docs/RESULTS.md equals its cited source, and the file is exactly what the generator produces."""

import json
import re

import pytest

from btmri.report.consolidate import (
    DERIVATIONS,
    RESULTS_MD,
    Sources,
    build,
    flatten,
    name_cue,
    quote_a20,
    render,
    resolve,
)
from btmri.utils.paths import DOCS, REPO_ROOT

NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")
ROW = re.compile(r"^\| (?P<label>.*?) \| (?P<value>.*?) \| `(?P<file>reports/metrics/[^`]+)` \| (?P<keys>`.*`) \|$")


def table_rows(text: str) -> list[dict]:
    rows, title = [], ""
    for line in text.splitlines():
        if line.startswith("### "):
            title = line[4:]
        elif m := ROW.match(line):
            rows.append({**m.groupdict(), "block": title, "pointers": re.findall(r"`([^`]*)`", m["keys"])})
    return rows


def mismatch(cell: str, atoms: list) -> bool:
    """True if the cell does not show exactly these source values, at the precision it shows them."""
    if all(isinstance(a, str) for a in atoms) or any(isinstance(a, bool) for a in atoms):
        return cell != " ".join(str(a) for a in atoms)
    shown = NUMBER.findall(cell)
    if len(shown) != len(atoms):
        return True
    for text, value in zip(shown, atoms):
        decimals = len(text.split(".")[1]) if "." in text and "e" not in text else 0
        if float(text) != round(float(value), decimals):
            return True
    return False


ROWS = table_rows(RESULTS_MD.read_text(encoding="utf-8"))


def test_every_table_row_is_parsed():
    lines = RESULTS_MD.read_text(encoding="utf-8").splitlines()
    data = [ln for ln in lines if ln.startswith("| ") and not ln.startswith("| quantity ")]
    assert len(ROWS) == len(data) > 100


def test_every_value_equals_its_cited_source():
    cache, bad = {}, []
    for row in ROWS:
        doc = cache.setdefault(row["file"], json.loads((REPO_ROOT / row["file"]).read_text()))
        if "(derived" in row["label"]:  # checked by test_derived_rows
            continue
        atoms = [a for p in row["pointers"] for a in flatten(resolve(doc, p))]
        if mismatch(row["value"].replace("\\|", "|"), atoms):
            bad.append((row["block"], row["label"], row["value"], atoms))
    assert not bad, bad[:10]


def test_derived_rows():
    """Recomputed here from the files, independently of the generator."""
    derived = {r["label"]: r for r in ROWS if "(derived" in r["label"]}
    assert len(derived) == 2
    flip, exact = (next(r for k, r in derived.items() if word in k) for word in ("flipped", "EXACT"))
    doc = json.loads((REPO_ROOT / flip["file"]).read_text())
    rate, n = resolve(doc, flip["pointers"][0])["point"], resolve(doc, flip["pointers"][1])
    assert abs(rate * n - round(rate * n)) <= 1e-9 and flip["value"] == f"{round(rate * n)} / {n}"
    metrics = json.loads((REPO_ROOT / exact["file"]).read_text())["metrics"]
    verdicts = [c["verdict"] for m in ("classifier", "plane", "segmenter", "gradcam") for c in metrics[m].values()]
    assert exact["value"] == f"{verdicts.count('EXACT')} / {len(verdicts)}"


def test_derivations_refuse_what_they_cannot_derive():
    assert DERIVATIONS["flip_count"]([{"point": 0.25}, 8, 8]) == "2 / 8"
    for values in ([{"point": 0.1}, 7, 7], [{"point": 0.0}, 7, 6]):
        with pytest.raises(ValueError):
            DERIVATIONS["flip_count"](values)
    assert DERIVATIONS["exact_count"]([{"a": {"verdict": "EXACT"}, "b": {"verdict": "FAIL"}}]) == "1 / 2"


def test_not_available_items_are_only_in_the_json():
    results = build()
    assert len(results["not_available"]) == 2
    assert "Not available" not in render(results)


def test_the_comparison_catches_a_wrong_digit():
    assert not mismatch("0.9712 [0.9582, 0.9831]", [0.97125, 0.95824, 0.98309])
    assert mismatch("0.9713 [0.9582, 0.9831]", [0.97121, 0.95824, 0.98309])
    assert mismatch("5 / 7", [5, 8]) and mismatch("EXACT", ["FAIL"]) and mismatch("True", [False])


def test_committed_file_is_the_generated_one():
    assert RESULTS_MD.read_text(encoding="utf-8") == render(build(Sources()))


def test_prose_has_no_numbers_without_a_source():
    """Block notes may quote only fixed definitions, never a measured value (no decimal other than a named constant)."""
    allowed = {"0.5", "0.33", "0.98", "56.6"}  # 56.6: part of the official set label, also a sourced row
    notes = [n for s in build()["sections"] for b in s["blocks"] for n in (b["note"], b["title"]) if n]
    assert {d for n in notes for d in re.findall(r"\d+\.\d+", n)} <= allowed


def test_official_label_and_val_test_separation():
    results = build()
    for section in results["sections"]:
        for block in section["blocks"]:
            for row in block["rows"]:
                val_source = "_val" in row["json"] or "/sections/val/" in " ".join(row["pointers"])
                if val_source:
                    assert block["kind"] == "val", (block["title"], row["label"])
                if block["kind"] == "val":
                    assert "internal_test" not in row["json"] and "p3_eval_" not in row["json"]
            if block["title"].startswith("official"):
                assert "leakage-affected" in block["title"] + block["note"]
    assert "paper-comparable, leakage-affected: 56.6% near-duplicates" in render(results)


def test_approved_wording_is_copied_from_the_decision_record():
    sentence = quote_a20((DOCS / "02_DECISIONS.md").read_text())
    assert sentence.startswith("Tumor-only measures")
    named = name_cue(sentence)
    assert named == (
        "Orientation cue: tumor-only measures (sensitivity, segmentation, location, Grad-CAM) are not expected to "
        "depend on it; no-tumor specificity and overall accuracy may be helped by it"
    )
    assert named in RESULTS_MD.read_text()
    with pytest.raises(ValueError):
        name_cue("another sentence")
    with pytest.raises(ValueError):
        quote_a20("no wording here")
