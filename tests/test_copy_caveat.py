"""P7.9-fix1: the exploratory copy-location result always carries the class-mix caveat, with counts from the official JSON."""
from btmri.report import public_docs as P
from btmri.report.consolidate import RESULTS_MD, class_mix_caveat
from btmri.utils.paths import DOCS, REPO_ROOT

EXPECTED = ("Caveat: the two groups differ in class mix (glioma 45 / 372 with a copy vs 185 / 294 without; "
            "meningioma 182 / 372 vs 28 / 294), so the gap is not an exact measure of memorization.")


def test_sentence_is_the_approved_one_and_is_read_from_the_json():
    assert class_mix_caveat(P.metric("p3_eval_official.json", "leakage_by_partner_location/groups")) == EXPECTED


def test_every_place_that_shows_the_result_shows_the_caveat():
    for path in (REPO_ROOT / "README.md", RESULTS_MD, DOCS / "phases" / "PHASE_7_REPORT.md"):
        text = path.read_text(encoding="utf-8")
        assert EXPECTED in text, path.name
        assert "not memorization alone" not in text, path.name
