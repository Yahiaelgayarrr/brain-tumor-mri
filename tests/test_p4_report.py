"""P4.6: the generated Phase 4 documents agree with the JSON files they are built from, and keep the required wording."""

import json
import re

import pytest

from btmri.eval import p4_report as P
from btmri.eval.phase_report import merged
from btmri.utils.paths import DOCS, METRICS, REPORTS

# measurements typed by hand would look like 0.8611, 97/160, 3.7 pp or 56.6%; rule constants have at most two decimals
HAND_TYPED = re.compile(r"(?<![\w.])\d+\.\d{3,}|(?<![\w./])\d+/\d{2,}|\d+(?:\.\d+)? pp\b|\d+\.\d+%")
VERBATIM = re.compile(r"<!-- verbatim:begin -->.*?<!-- verbatim:end -->", re.S)
REQUIRED = (
    "Dice + BCE was the pre-registered default; BCE alone scored 3.7 pp higher at seed 42 and was selected by the pre-registered "
    "rule; across seeds 42/0/1 the difference was +2.0 ± 1.9 pp and the rule outcome flips at seed 0.",
    "Adding no-tumor images with empty masks cut val false masks from 97/160 to 3/160 at no measurable tumor-Dice cost at seed 42 "
    "(mean cost 0.6 ± 0.7 pp over 3 seeds); the false-mask reduction held at every seed.",
    "omparable to or slightly above the BRISC U-Net (75.7) on the official test, under the caveats listed; not a like-for-like "
    "comparison and not a claim of outperforming it",
)
OFFICIAL_LABEL = "paper-comparable, leakage-affected: 56.6% near-duplicates"


def m(stem: str) -> dict:
    return json.loads((METRICS / f"{stem}.json").read_text())["metrics"]


def generated() -> list[str]:
    """The three generated texts: the whole report and the marked blocks of DEFENSE and the log."""
    out = []
    for _, document, marker in P.TARGETS:
        text = document.read_text(encoding="utf-8")
        out.append(
            text if marker is None else text.split(f"<!-- {marker}:begin -->")[1].split(f"<!-- {marker}:end -->")[0]
        )
    return out


@pytest.mark.parametrize("template,document,marker", P.TARGETS, ids=lambda v: getattr(v, "name", str(v)))
def test_document_equals_a_fresh_rendering(template, document, marker):
    current = document.read_text(encoding="utf-8")
    body = P.render(template.read_text(encoding="utf-8"))
    assert merged(current, body, marker) == current, (
        f"{document.name} is stale or hand-edited: run python -m btmri.eval.p4_report --docs"
    )


@pytest.mark.parametrize("template", [t for t, _, _ in P.TARGETS], ids=lambda t: t.name)
def test_templates_hold_no_hand_typed_measurements(template):
    assert not HAND_TYPED.findall(VERBATIM.sub("", template.read_text(encoding="utf-8")))


def test_headline_numbers_equal_the_source_json():
    report = P.REPORT.read_text(encoding="utf-8")
    r = m("p4_seg_metrics")["sets"]["internal_test"]["rows"]["primary"]
    c = r["ci95"]["mean_dice"]
    assert f"mean Dice {c['point']:.4f} [{c['lo']:.4f}, {c['hi']:.4f}]" in report
    assert f"no-tumor false masks {r['no_tumor']['n_fp']}/{r['no_tumor']['n']}" in report
    useful = m("p4_pipeline_metrics")["rows"]["primary_A15"]["tumor"]["overall"]["stats"]["useful_0.5"]
    assert f"useful localization {useful['point']:.4f}" in report
    assert m("p4_seg_eval_internal_test")["counterfactual"]["primary"]["overall"]["n_became_empty"] == 0


def test_required_wording_is_present():
    report, defense, _ = generated()
    for sentence in REQUIRED:
        assert sentence in report, sentence
        assert sentence in defense, sentence
    for text in generated():
        assert "best seed" not in text.lower()


def test_claims_in_words_hold_in_the_json():
    seeds = m("p4_seed_variance")
    assert seeds["comparisons"]["bce_minus_dice_bce"]["per_seed"]["0"]["rule_outcome"] == "dice_bce"
    assert seeds["comparisons"]["arm_a_minus_include_empty"]["per_seed"]["0"]["rule_outcome"] == "tumor_only"
    for seed in ("42", "0", "1"):
        runs = seeds["configs"]
        assert runs["P4-SEG-005"]["runs_by_seed"][seed]["n_fp"] < runs["P4-SEG-003"]["runs_by_seed"][seed]["n_fp"]
    sets = m("p4_seg_metrics")["sets"]
    for s in P.SETS:
        assert sets[s]["rows"]["primary"]["dice"]["mean"] < 0.95
        assert sets[s]["rows"]["primary"]["no_tumor"]["n_fp"] == sets[s]["rows"]["min_area_0"]["no_tumor"]["n_fp"]
        means = {
            c: m(f"p4_seg_eval_{s}")["rows"]["primary"]["ci95"]["tumor"]["per_class"][c]["mean_dice"]["point"]
            for c in P.CLASS
        }
        assert min(means, key=means.get) == "gl"
    brisc = m("p4_brisc_comparison")
    for s in ("clean_t1", "clean_t2"):
        assert all(
            brisc["sets"][s]["primary"][k]["point"] < brisc["reference"]["weighted_miou"]
            for k in ("per_image", "pooled_pixel")
        )


def test_verbatim_questions_agree_with_the_json():
    block = VERBATIM.search(P.REPORT.read_text(encoding="utf-8")).group(0)
    facts, post = m(P.FACTS_NAME.removesuffix(".json")), m("p4_postprocess")
    linked = m("p4_seg_exploratory")["internal_linked_through_split_group_all"]["sets"]["trained_on"]
    assert f"min_area {post['chosen_min_area']}:" in block
    assert f"{facts['min_area_tumor_predictions_emptied']['internal_test']} internal tumor predictions deleted" in block
    assert facts["min_area_false_masks_removed_total"] == 0
    assert f"{linked['n']} internal-test images" in block
    assert linked["n_with_official_test_on_shortest_path"] == linked["n"]
    assert linked["dice_tumor_unet_primary"]["difference_linked_minus_other"]["mean_dice"]["point"] < 0
    margin = m("p4_loss_ablation")["margin"]
    assert margin == 0.01


def test_official_rows_are_always_labelled():
    assert m("p4_seg_metrics")["sets"]["official"]["set_label"].endswith(OFFICIAL_LABEL)
    for text in generated():
        for line in text.split("\n"):
            has_value = re.search(r"\d\.\d{4}|(?<![\d.])7\d\.\d\d", line)
            if line.startswith("| official") or (has_value and re.search(r"\bofficial\b", line, re.I)):
                assert "leakage-affected" in line or "leaky" in line, line[:160]


def test_facts_agree_with_their_sources():
    facts = m(P.FACTS_NAME.removesuffix(".json"))
    sha = m("p4_seg_metrics")["model"]["sha256"]
    by_name = facts["bundle_by_name"]
    assert by_name["best_pt"]["sha256"] == sha["best_pt_sha256"]
    assert by_name["postprocess_json"]["sha256"] == sha["postprocess_json_sha256"]
    assert facts["val_derived_binary_ge_99"] == P.val_binary_ge_limit()
    assert facts["p4_test_log_rows"] == len(P.SETS)
    assert sum(facts["lost_tumor_by_class"].values()) == m("p4_pipeline_metrics")["lost_tumor_images"]["n"]


def test_cited_files_exist_and_every_figure_has_a_caption():
    report = P.REPORT.read_text(encoding="utf-8")
    for text in generated():
        for name in re.findall(r"\b(p[1-4]_[a-z0-9_]+\.(?:json|png))\b", text):
            assert (REPORTS / ("figures" if name.endswith("png") else "metrics") / name).exists(), name
    captioned = set(re.findall(r"`(p4_[a-z0-9_]+\.png)` — \*Caption:\*", report))
    assert captioned == {p.name for p in (REPORTS / "figures").glob("p4_*.png")}
    assert "<!-- p4-defense:begin -->" in (DOCS / "DEFENSE.md").read_text(encoding="utf-8")
