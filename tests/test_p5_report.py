"""P5.6: the generated Phase 5 documents agree with the JSON files they are built from, and keep the required wording."""

import json
import re

import pytest

from btmri.eval.phase_report import merged
from btmri.utils.paths import DOCS, METRICS, REPORTS
from btmri.xai import p5_report as P

# measurements typed by hand would look like 0.8611, 77/624 or 56.6%
HAND_TYPED = re.compile(r"(?<![\w.])\d+\.\d{3,}|(?<![\w./])\d+/\d{2,}|\d+(?:\.\d+)? pp\b|\d+\.\d+%")
# every other decimal in a template must be a rule constant fixed before the results (0.33 is the one-third reference)
RULE_CONSTANTS = {"0.05", "0.10", "0.15", "0.25", "0.33", "0.5", "1.0", "0.90", "0.95", "0.99"}
GUARD_ANGLES = "0/90/180/270°"  # the recommended app check, not a measured fraction
VERBATIM = re.compile(r"<!-- verbatim:begin -->.*?<!-- verbatim:end -->", re.S)
OPEN_QUESTIONS = """<!-- verbatim:begin -->
Q1 The A2 fp32/bf16 equivalence rule failed on val (argmax-within-15-px 0.864 < 0.95); bf16 maps (which reproduce the evaluated decisions) were made primary before any test scoring, fp32 reported as secondary (layer4 results close). Accept?
Q2 Pituitary: Grad-CAM points worse than the brain-centre baseline (strict −0.131 [−0.260, −0.017]); proposed framing "the centre baseline is unusually strong for pituitary because the sella lies near the slice centre; energy-in-mask still beats the Gaussian and uniform baselines". Accept?
Q3 Randomized-weights sanity check deferred to P8 (optional in the Brief). Accept?
<!-- verbatim:end -->"""
DIRECTOR = (
    "Orientation is a measured source cue the classifier uses (concentration 0.69–0.91 vs 0.33 uniform; hflip 0.004; no-tumor "
    "coronal/sagittal rotated 37/45 and 41/45, tumor 0/63). Tumor-only measures (sensitivity, "
    "segmentation, location, Grad-CAM) are not expected to depend on this cue; no-tumor specificity and overall accuracy may be "
    'helped by it. The "no tumor" decision on coronal/sagittal no-tumor images is partly orientation-driven, and a rotated '
    "tumor upload can be missed (rot90cw: 77/624 flipped to no-tumor on val). Grad-CAM cannot show a global cue such as orientation, "
    "so the no-tumor attention result does not rule the confound out."
)


def m(stem: str) -> dict:
    return json.loads((METRICS / f"{stem}.json").read_text())["metrics"]


def report() -> str:
    return P.REPORT.read_text(encoding="utf-8")


def defense() -> str:
    return (
        (DOCS / "DEFENSE.md")
        .read_text(encoding="utf-8")
        .split("<!-- p5-defense:begin -->")[1]
        .split("<!-- p5-defense:end -->")[0]
    )


@pytest.mark.parametrize("template,document,marker", P.TARGETS, ids=lambda v: getattr(v, "name", str(v)))
def test_document_equals_a_fresh_rendering(template, document, marker):
    current = document.read_text(encoding="utf-8")
    body = P.render(template.read_text(encoding="utf-8"))
    assert merged(current, body, marker) == current, (
        f"{document.name} is stale or hand-edited: run python -m btmri.xai.p5_report"
    )


@pytest.mark.parametrize("template", [t for t, _, _ in P.TARGETS], ids=lambda t: t.name)
def test_templates_hold_no_hand_typed_measurements(template):
    text = VERBATIM.sub("", template.read_text(encoding="utf-8"))
    text = re.sub(r"\{\{[^{}]+\}\}", "", text).replace(GUARD_ANGLES, "")
    assert not HAND_TYPED.findall(text)
    text = re.sub(r"(?m)^#+ \d+\.\d+|§\d+(?:\.\d+)?|\bP\d\.\d+", "", text)  # section and task numbers
    assert set(re.findall(r"(?<![\w.])\d+\.\d+", text)) <= RULE_CONSTANTS


def test_open_questions_are_verbatim_and_agree_with_the_json():
    assert OPEN_QUESTIONS in report()
    share = m("P5-XAI-002")["equivalence"]["layers"]["layer4"]["share_argmax_within"]
    assert f"argmax-within-15-px {share:.3f} < 0.95" in OPEN_QUESTIONS
    d = m("p5_gradcam_eval")["rows"]["layer4_bf16"]["per_class"]["pi"]["paired_difference_cam_minus"]
    r = d["centre_point"]["pointing_strict"]
    assert f"strict {r['point']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]".replace("-", "−") in OPEN_QUESTIONS
    assert d["gaussian_0.5r"]["energy"]["lo"] > 0 and d["uniform_brain"]["energy"]["lo"] > 0


def test_director_wording_is_present_and_followed_by_the_builder_note():
    block = report().split("<!-- director:begin -->")[1].split("<!-- director:end -->")[0].strip()
    assert block == DIRECTOR
    assert "**Builder note (not part of the Director wording)" in report().split("<!-- director:end -->")[1]


def test_headline_numbers_equal_the_source_json():
    text = report()
    t = m("p5_location_tests")
    assert f"passed {t['n_pass']}/{t['n_cases']}" in text
    side = m("p5_location_agreement")["rows"]["primary"]["overall"]["agreement"]["side"]["share"]
    assert f"side {side['point']:.4f} [{side['lo']:.4f}, {side['hi']:.4f}]" in text
    e = m("p5_gradcam_eval")["headline"]["groups"]["overall"]["cam"]["energy"]
    assert f"energy in the mask {e['point']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}]" in text
    assert m("p5_gradcam_eval")["precision_decision"]["text"] in text


def test_claims_in_words_hold_in_the_json():
    g = m("p5_gradcam_eval")
    row = g["rows"]["layer4_bf16"]
    assert g["flags"]["cam_vs_uniform_energy"]["raised"] is False
    assert row["per_class"]["pi"]["paired_difference_cam_minus"]["centre_point"]["pointing_strict"]["hi"] < 0
    assert row["per_class"]["me"]["paired_difference_cam_minus"]["centre_point"]["pointing_strict"]["lo"] > 0
    small = row["per_size_tertile"]["small"]["paired_difference_cam_minus"]["centre_point"]
    assert all(v["lo"] < 0 < v["hi"] for v in small.values() if "lo" in v)
    assert (
        g["rows"]["layer3_bf16"]["overall"]["cam"]["pointing_15px"]["point"]
        < row["overall"]["cam"]["pointing_15px"]["point"]
    )
    assert m("p5_notumor_attention")["flags"]["notumor_outside_interior"]["raised"] is False
    assert m("P5-XAI-002")["equivalence"]["rule"]["passed"] is False
    planes = m("p5_orientation_review")["summary"]["planes"]
    assert planes["coronal"]["tumor"]["n"] == planes["sagittal"]["tumor"]["n"] == 63
    assert planes["coronal"]["tumor"]["k"] == planes["sagittal"]["tumor"]["k"] == 0
    b = m("p5_location_agreement")["rows"]["primary"]["boundary"]["side"]
    assert b["share_disagree_near_cut"] > 0.5
    for name in P.ROTATIONS:
        block = m("p5_rotation_counterfactual_val")["transforms"][name]["tumor"]
        assert block["concentration"]["index"]["lo"] > 1 / 3


def test_every_figure_has_a_caption_and_cited_files_exist():
    for text in (report(), defense()):
        for name in re.findall(r"\b(p5_[a-z0-9_]+\.(?:json|png))\b", text):
            assert (REPORTS / ("figures" if name.endswith("png") else "metrics") / name).exists(), name
    captioned = set(re.findall(r"`(p5_[a-z0-9_]+\.png)` — \*Caption:\*", report()))
    assert captioned == {p.name for p in (REPORTS / "figures").glob("p5_*.png")}


def test_defense_has_eleven_questions():
    assert re.findall(r"(?m)^(\d+)\. \*\*[^*]+\?\*\*", defense()) == [str(i) for i in range(1, 12)]
