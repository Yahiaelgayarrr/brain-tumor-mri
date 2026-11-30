"""P7.7: README, model card and release-notes draft are exactly what the templates render from the committed files."""
import json
import re

import pytest

from btmri.inference import DISCLAIMER
from btmri.report import public_docs as P
from btmri.utils.metrics_io import load_config, repo_path

DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+")
# fixed in advance or names/versions, never a measurement
CONSTANTS = {"3.11", "13.2", "0.5", "2.0", "4.0", "1.0", "2506.14318", "10.34740", "10.6084"}


@pytest.mark.parametrize("template,document", P.TARGETS, ids=lambda p: p.name)
def test_document_equals_a_fresh_rendering(template, document):
    current = document.read_text(encoding="utf-8")
    assert current == P.render(template.read_text(encoding="utf-8")), f"{document.name} is stale: run make public-docs"
    assert "{{" not in current and DISCLAIMER in current


@pytest.mark.parametrize("template", [t for t, _ in P.TARGETS], ids=lambda t: t.name)
def test_templates_hold_no_hand_typed_measurements(template):
    prose = P.PLACEHOLDER.sub("", template.read_text(encoding="utf-8"))
    assert set(DECIMAL.findall(prose)) <= CONSTANTS
    assert not re.search(r"\d+ ?/ ?\d{2,}|\d%", prose.replace("95%", ""))          # 95% = the interval level, a rule


def test_readme_headline_cells_come_from_the_results_json():
    """Read back independently of the generator."""
    metrics = json.loads(repo_path("reports/metrics/p7_final_results.json").read_text())["metrics"]
    headline = next(s for s in metrics["sections"] if s["id"] == "headline")
    readme = repo_path("README.md").read_text(encoding="utf-8")
    for block in headline["blocks"]:
        if block["kind"] != "test":
            continue
        values = {r["label"]: r["value"] for r in block["rows"]}
        line = next(ln for ln in readme.splitlines() if ln.startswith(f"| {block['title']} | "))
        for _, label in P.HEADLINE_COLUMNS:
            assert values[f"primary (A15 rule): {label}"] in line
    assert "leakage-affected" in readme


def test_an_unknown_key_is_an_error():
    with pytest.raises(KeyError):
        P.render("{{r::headline::internal_test::no such row}}")
    with pytest.raises(KeyError):
        P.render("{{nonsense}}")


def test_model_card_lists_every_released_checksum():
    card = P.MODEL_CARD.read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: cc-by-4.0\n")
    for model in load_config(repo_path("configs/models.yaml"))["models"]:
        for item in model["files"]:
            assert item["sha256"] in card and item["asset"] in card
