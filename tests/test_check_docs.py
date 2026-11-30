"""P7.6: the docs consistency checker on small made-up repositories (missing path, bad status, missing run ID)."""
import json

import pytest

from btmri.report.check_docs import check, cited_paths, expand, status_ok

RUBRIC = """| Item | Evidence | Status |
|---|---|---|
| a | `p1_a.json`; `p1_b.json/.png`; p3_eval_<testset>.json | Done (abc123) |
"""
PHASES = "".join(f"### P{i} — x\ntext\n" for i in range(7)) + "### P7 — x\n_TBD_\n"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "docs").mkdir()
    metrics = tmp_path / "reports" / "metrics"
    metrics.mkdir(parents=True)
    for name in ("p1_a.json", "p1_b.json", "p1_b.png", *(f"p3_eval_{s}.json" for s in
                 ("internal_test", "official", "clean_t1", "clean_t2"))):
        (metrics / name).write_text("{}")
    (metrics / "p1_a.json").write_text(json.dumps({"run_id": "P1-AUD-001", "metrics": {}}))
    (tmp_path / "docs/06_RUBRIC_MAP.md").write_text(RUBRIC)
    (tmp_path / "docs/RESULTS.md").write_text("`reports/metrics/p1_a.json`\n")
    (tmp_path / "docs/03_EXPERIMENTS.md").write_text("| P1-AUD-001 |\n")
    (tmp_path / "docs/DEFENSE.md").write_text(PHASES)
    (tmp_path / "docs/GLOSSARY.md").write_text(PHASES)
    return tmp_path


def test_complete_repository_passes_with_p7_pending(repo):
    result = check(repo)
    assert result["pass"] and result["n_missing"] == 0
    assert result["pending"] == ["docs/DEFENSE.md: P7 pending P7.8", "docs/GLOSSARY.md: P7 pending P7.8"]


def test_missing_path_fails(repo):
    (repo / "reports/metrics/p1_b.png").unlink()
    result = check(repo)
    assert result["missing"]["paths"] == ["docs/06_RUBRIC_MAP.md: p1_b.png"] and not result["pass"]


def test_bad_status_fails(repo):
    (repo / "docs/06_RUBRIC_MAP.md").write_text(RUBRIC + "| b | `p1_a.json` | Planned |\n| c | x | N/A |\n")
    assert check(repo)["missing"]["rubric_status"] == ["b: Planned", "c: N/A"]


def test_missing_run_id_fails(repo):
    (repo / "reports/metrics/P4-SEG-009.json").write_text(json.dumps({"x": [{"run_id": "P4-REP-001"}]}))
    ids = check(repo)["missing"]["run_ids"]
    assert [i.split()[0] for i in ids] == ["P4-REP-001", "P4-SEG-009"]


def test_missing_phase_section_fails(repo):
    (repo / "docs/GLOSSARY.md").write_text("| Term | Meaning |\n")
    assert "docs/GLOSSARY.md: no section for P0" in check(repo)["missing"]["phase_sections"]


def test_status_rules():
    assert status_ok("Done (a; b)") and status_ok("N/A (no tabular data)")
    assert status_ok("P1 part (`x.json`): Done (c); P3 part (`y.json`): Done (d)")
    assert not status_ok("P1 part: Done (c); P3 part: Planned")
    assert not status_ok("Planned") and not status_ok("N/A") and not status_ok("")


def test_path_extraction():
    assert expand("a.json/.png") == ["a.json", "a.png"]
    got = cited_paths("see `data/raw`, p3_cv5_<model>.json and `make p2-reproduce`; metrics.zeroed.mean")
    assert got == ["data/raw", "p3_cv5_<model>.json"]
