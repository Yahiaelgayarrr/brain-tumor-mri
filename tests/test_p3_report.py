"""P3.7: the generated Phase 3 documents agree with the JSON files they are built from."""

import json
import re

import pytest

from btmri.eval import final_report as F
from btmri.eval import phase_report as P
from btmri.utils.paths import DOCS, METRICS, REPORTS

# a measured value typed into a template would look like 0.9712; rule constants have at most three decimals
HAND_TYPED = re.compile(r"(?<![\w.])\d\.\d{4,}")


@pytest.mark.parametrize("template,document,marker", P.TARGETS, ids=lambda v: getattr(v, "name", str(v)))
def test_document_equals_a_fresh_rendering(template, document, marker):
    current = document.read_text(encoding="utf-8")
    body = P.render(template.read_text(encoding="utf-8"))
    assert P.merged(current, body, marker) == current, (
        f"{document.name} is stale or hand-edited: run python -m btmri.eval.phase_report --docs"
    )


@pytest.mark.parametrize("template", [t for t, _, _ in P.TARGETS], ids=lambda t: t.name)
def test_templates_hold_no_hand_typed_measurements(template):
    assert not HAND_TYPED.findall(template.read_text(encoding="utf-8"))


def test_placeholders_fail_loudly():
    with pytest.raises(KeyError):
        P.render("{{p3_calibration:no_such_key}}")
    assert P.render("{{p3_calibration:temperature|d3}}") == f"{P.lookup('p3_calibration', 'temperature'):.3f}"
    assert (
        P.merged("a<!-- m:begin -->\nold\n<!-- m:end -->z", "new\n", "m") == "a<!-- m:begin -->\nnew\n<!-- m:end -->z"
    )
    with pytest.raises(ValueError, match="marker"):
        P.merged("no markers", "new", "m")


def test_every_cited_p3_file_exists_and_every_figure_has_a_caption():
    text = P.REPORT.read_text(encoding="utf-8")
    for doc in (text, (DOCS / "DEFENSE.md").read_text(encoding="utf-8")):
        for name in re.findall(r"\b(p3_[a-z0-9_]+\.(?:json|png))\b", doc):
            assert (REPORTS / ("figures" if name.endswith("png") else "metrics") / name).exists(), name
    captioned = set(re.findall(r"`(p3_[a-z0-9_]+\.png)` — \*Caption:\*", text))
    assert set(re.findall(r"\b(p3_[a-z0-9_]+\.png)\b", text)) <= captioned
    assert captioned == {p.name for p in (REPORTS / "figures").glob("p3_*.png")}


def test_facts_agree_with_their_sources():
    facts = json.loads((METRICS / P.FACTS_NAME).read_text())["metrics"]
    shas = json.loads((METRICS / "p3_final_checks.json").read_text())["metrics"]["checkpoints_sha256"]
    best = {f["run_id"]: f["sha256"] for f in facts["bundle"] if f["file"].endswith("best.pt")}
    assert best == {r: shas[r] for r in P.BUNDLE_RUNS}
    assert facts["val_derived_binary_ge_99"] == P.val_binary_ge_limit()
    assert not {v["run_id"] for v in facts["val_derived_binary_ge_99"]} & set(P.VOID_RUNS)


def test_test_set_log_still_has_18_p3_rows():
    assert len(F.log_rows(DOCS / "03_EXPERIMENTS.md")) == 18


def test_a15_t_rule_row_is_on_all_four_sets():
    for s in F.SETS:
        m = json.loads((METRICS / f"p3_eval_{s}.json").read_text())["metrics"]
        assert m["rule_thresholds"]["t_rule"] == 0.968970169241228 and "t_rule" in m["rules"]
    table = (METRICS / F.TABLE_NAME).read_text()
    for s in F.SETS:
        block = table.split(f"<!-- table:set:{s} -->")[1].split("<!-- table:")[0]
        assert F.RULE_SHORT["t_rule"] in block
