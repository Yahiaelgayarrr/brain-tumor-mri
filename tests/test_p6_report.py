"""P6.5: the generated Phase 6 documents agree with the JSON / YAML they are built from, and cite only files that exist."""

import json
import re

import pytest
import yaml

from btmri.eval.phase_report import merged
from btmri.inference import p6_report as P
from btmri.inference.predict import DISCLAIMER
from btmri.utils.paths import DOCS, METRICS, REPO_ROOT

APP = DOCS / "APP.md"
PLACEHOLDERS = re.compile(r"\{\{[^{}]+\}\}")
# measurements typed by hand would look like 0.8611, 7/157 or 16.8%
HAND_TYPED = re.compile(r"(?<![\w.])\d+\.\d{3,}|(?<![\w./])\d+/\d{2,}|\d+\.\d+%")
NOT_MEASURED = ("0/90/180/270", "0/255")  # rotation angles and mask pixel values, not fractions
# every other decimal in a template must be a rule constant fixed before the results
RULE_CONSTANTS = {"0.20", "0.25", "0.5", "0.50", "0.6", "1.0"}
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:e-?\d+)?")
CITE = re.compile(r"`(reports/metrics/[\w-]+\.json|configs/models\.yaml)` → `([\w./-]+)`((?:, `[\w./-]+`)*)")
FILE = re.compile(r"`((?:reports|tests|configs|src|app|scripts|docs)/[\w./-]+\.\w+)`")


def text_of(name: str) -> str:
    if name == "report":
        return P.REPORT.read_text(encoding="utf-8")
    if name == "app":
        return APP.read_text(encoding="utf-8")
    return (
        (DOCS / "DEFENSE.md")
        .read_text(encoding="utf-8")
        .split("<!-- p6-defense:begin -->")[1]
        .split("<!-- p6-defense:end -->")[0]
    )


def m(stem: str) -> dict:
    return json.loads((METRICS / f"{stem}.json").read_text())["metrics"]


@pytest.mark.parametrize("template,document,marker", P.TARGETS, ids=lambda v: getattr(v, "name", str(v)))
def test_document_equals_a_fresh_rendering(template, document, marker):
    current = document.read_text(encoding="utf-8")
    body = P.render(template.read_text(encoding="utf-8"))
    assert merged(current, body, marker) == current, (
        f"{document.name} is stale or hand-edited: run python -m btmri.inference.p6_report"
    )
    assert "{{" not in current


@pytest.mark.parametrize("template", [t for t, _, _ in P.TARGETS], ids=lambda t: t.name)
def test_templates_hold_no_hand_typed_measurements(template):
    text = PLACEHOLDERS.sub("", template.read_text(encoding="utf-8"))
    for words in NOT_MEASURED:
        text = text.replace(words, "")
    assert not HAND_TYPED.findall(text)
    text = re.sub(r"(?m)^#+ \d+\.\d+|§\d+(?:\.\d+)?|\bP\d\.\d+", "", text)  # section and task numbers
    assert set(re.findall(r"(?<![\w.])\d+\.\d+", text)) <= RULE_CONSTANTS


def node(source: str, key: str):
    path = REPO_ROOT / source
    doc = yaml.safe_load(path.read_text()) if path.suffix == ".yaml" else json.loads(path.read_text())["metrics"]
    for part in key.split("/"):
        doc = doc[int(part)] if isinstance(doc, list) else doc[part]
    return doc


def leaves(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from leaves(v)
    elif isinstance(value, list):
        for v in value:
            yield from leaves(v)
    else:
        yield value


def renderings(value) -> set[str]:
    """Every way a saved value may be written in a table cell."""
    if isinstance(value, str):
        return set(NUMBER.findall(value)) | set(re.findall(r"\d+(?=c?cw)", value))
    if isinstance(value, bool):
        return set()
    out = {str(value), f"{value:,}"} | {f"{value:.{d}f}" for d in range(5)} | {f"{value:.2e}", f"{100 * value:.1f}"}
    return out


def cited_rows(text: str):
    """(value cells, cited nodes) of every table row that names a source."""
    for line in text.splitlines():
        if not line.startswith("|") or not CITE.search(line):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        if len(cells) < 3:
            continue
        nodes = []
        for source, first, more in CITE.findall(cells[-1]):
            nodes += [node(source, key) for key in [first, *re.findall(r"`([\w./-]+)`", more)]]
        if nodes:  # prose tables carry no source in their last cell
            yield cells[:-1], nodes


@pytest.mark.parametrize("name", ["report", "app"])
def test_every_number_in_a_sourced_table_row_is_in_the_cited_node(name):
    rows = list(cited_rows(text_of(name)))
    assert len(rows) >= (60 if name == "report" else 14)
    for cells, nodes in rows:
        allowed = set().union(*(renderings(v) for n in nodes for v in leaves(n)))
        allowed |= {
            str(n["n"] - n["n_decision_agree"]) for n in nodes if isinstance(n, dict) and "n_decision_agree" in n
        }
        # the first cell is the row label; backticked text is a name or a checksum (checked separately)
        shown = NUMBER.findall(re.sub(r"`[^`]*`", "", " ".join(cells[1:])))
        assert set(shown) <= allowed, (cells, sorted(set(shown) - allowed))


def test_release_rows_equal_models_yaml():
    text = text_of("report")
    manifest = yaml.safe_load((REPO_ROOT / P.MODELS_YAML).read_text())
    for model in manifest["models"]:
        for f in model["files"]:
            assert f"| {model['run_id']} | `{f['asset']}` | {f['size']:,} | `{f['sha256']}` |" in text


def test_headline_values_equal_the_json():
    report, app = text_of("report"), text_of("app")
    guard = m("p6_guard_threshold")
    chosen = guard["selection"]["chosen_t"]
    assert chosen == 0.30  # the templates name this row of the table
    row = guard["false_warning"]["table"]["0.30"]
    shown = (
        f"{row['count']}/{row['n']} = {100 * row['rate']:.1f}% [{100 * row['ci_lo']:.1f}%, {100 * row['ci_hi']:.1f}%]"
    )
    assert shown in report and shown in app and shown in text_of("defense")
    axial = row["by_plane"]["ax"]
    assert f"{axial['count']}/{axial['n']} axial" in report
    lat = m("p6_latency")["cpu_vs_gpu_information_only"]
    assert f"only {lat['n_masks_identical']}/{lat['n']} masks are pixel-identical" in report


def test_claims_in_words_hold_in_the_json():
    guard, parity = m("p6_guard_threshold"), m("p6_parity")
    at_t = guard["false_warning"]["table"]["0.30"]
    assert at_t["ci_hi"] > 0.05 >= at_t["rate"] and guard["selection"]["d020_revisit"] is False
    assert max(at_t["by_plane"], key=lambda p: at_t["by_plane"][p]["rate"]) == "ax"
    assert P.highest_note_class() == "meningioma"
    for model in ("classifier", "plane"):
        r = parity[model]["all_images_as_predict_runs"]
        assert r["n_argmax_agree"] == r["n"] and parity[model]["last_partial_batch"]["max_abs_dp"] == 0
    bins = parity["diagnostics"]["classifier"]["cpu_fp32_by_reference_confidence"]
    assert bins[0]["median_abs_dp"] > bins[1]["median_abs_dp"] > bins[2]["median_abs_dp"] > bins[3]["median_abs_dp"]
    assert parity["all_checks_pass"] and m("p6_latency")["release_check"]["pass"]


def test_required_wording():
    assert DISCLAIMER in text_of("app")
    report = text_of("report")
    assert "awaiting Director review" in report and "true by construction" in report
    assert "crop + stack only" in report
    assert re.search(r"made at 2026-11-30 \d\d:\d\d \(Cairo\)", report), "the commit time is still a blank"
    defense = text_of("defense")
    assert re.findall(r"(?m)^(\d+)\. \*\*[^*]+\?\*\*", defense) == [str(i) for i in range(1, 11)]


@pytest.mark.parametrize("name", ["report", "app", "defense"])
def test_cited_files_exist_and_none_is_held_out(name):
    text = text_of(name)
    cited = FILE.findall(text) + [
        f"reports/figures/{f}" for f in re.findall(r"\(\.\./\.\./reports/figures/([\w.]+)\)", text)
    ]
    missing = sorted({c for c in cited if not (REPO_ROOT / c).exists()})
    assert not missing
    assert not re.search(r"reports/predictions|data/(raw|processed)/\S*test|brisc2025_test", text)


def test_every_p6_figure_has_a_caption():
    captioned = set(re.findall(r"`(p6_[a-z0-9_]+\.png)` — \*Caption:\*", text_of("report")))
    assert captioned == {p.name for p in (REPO_ROOT / "reports" / "figures").glob("p6_*.png")}
