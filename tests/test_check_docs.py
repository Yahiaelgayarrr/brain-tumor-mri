"""P7.6: the docs consistency checker on small made-up repositories (missing path, bad status, missing run ID)."""

import json
import os
import subprocess

import pytest

from btmri.report import check_docs
from btmri.report.check_docs import check, cited_paths, expand, status_ok
from btmri.utils.paths import REPO_ROOT

RECORD = "reports/metrics/p7_check_docs.json"

RUBRIC = """| Item | Evidence | Status |
|---|---|---|
| a | `p1_a.json`; `p1_b.json/.png`; p3_eval_<testset>.json | Done (abc123) |
"""
DEFENSE = (
    "### P0 — x\n_Concepts:_ _TBD_ · _Q&A:_ _TBD_\n"
    + "".join(f"### P{i} — x\n#### Q\ntext\n" for i in range(1, 7))
    + "### P7 — x\n_TBD_\n"
)
GLOSSARY = "# Glossary\n\n| Term | Meaning |\n|---|---|\n| Dice | Overlap of two masks. |\n| IoU | Intersection over union. |\n"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "docs").mkdir()
    metrics = tmp_path / "reports" / "metrics"
    metrics.mkdir(parents=True)
    for name in (
        "p1_a.json",
        "p1_b.json",
        "p1_b.png",
        *(f"p3_eval_{s}.json" for s in ("internal_test", "official", "clean_t1", "clean_t2")),
    ):
        (metrics / name).write_text("{}")
    (metrics / "p1_a.json").write_text(json.dumps({"run_id": "P1-AUD-001", "metrics": {}}))
    (tmp_path / "docs/06_RUBRIC_MAP.md").write_text(RUBRIC)
    (tmp_path / "docs/RESULTS.md").write_text("`reports/metrics/p1_a.json`\n")
    (tmp_path / "docs/03_EXPERIMENTS.md").write_text("| P1-AUD-001 |\n")
    (tmp_path / "docs/DEFENSE.md").write_text(DEFENSE)
    (tmp_path / "docs/GLOSSARY.md").write_text(GLOSSARY)
    return tmp_path


def test_default_mode_passes_with_p0_and_p7_pending_and_strict_fails(repo):
    result = check(repo)
    assert result["pass"] and result["n_missing"] == 0
    assert result["pending"] == ["docs/DEFENSE.md: P0 pending P7.8", "docs/DEFENSE.md: P7 pending P7.8"]
    assert not check(repo, strict=True)["pass"]
    (repo / "docs/DEFENSE.md").write_text(DEFENSE.replace("_TBD_", "written"))
    assert check(repo, strict=True)["pass"]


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


def test_placeholder_or_absent_defense_section_fails(repo):
    (repo / "docs/DEFENSE.md").write_text(
        DEFENSE.replace("### P2 — x\n#### Q\ntext\n", "### P2 — x\n_TBD_\n").replace("### P3 — x\n#### Q\ntext\n", "")
    )
    assert check(repo)["missing"]["defense_sections"] == [
        "docs/DEFENSE.md: P2 only a placeholder",
        "docs/DEFENSE.md: P3 no section",
    ]


@pytest.mark.parametrize(
    "extra, problem",
    [("| dice | Again. |", "duplicate term"), ("| NCC |  |", "without a term"), ("|  | No term. |", "without a term")],
)
def test_bad_glossary_entry_fails(repo, extra, problem):
    (repo / "docs/GLOSSARY.md").write_text(GLOSSARY + extra + "\n")
    found = check(repo)["missing"]["glossary"]
    assert len(found) == 1 and problem in found[0]


def test_empty_glossary_fails(repo):
    (repo / "docs/GLOSSARY.md").write_text("")
    assert check(repo)["missing"]["glossary"] == ["docs/GLOSSARY.md: no entries"]


def test_status_rules():
    assert status_ok("Done (a; b)") and status_ok("N/A (no tabular data)")
    assert status_ok("P1 part (`x.json`): Done (c); P3 part (`y.json`): Done (d)")
    assert not status_ok("P1 part: Done (c); P3 part: Planned")
    assert not status_ok("Planned") and not status_ok("N/A") and not status_ok("")


def test_path_extraction():
    assert expand("a.json/.png") == ["a.json", "a.png"]
    got = cited_paths("see `data/raw`, p3_cv5_<model>.json and `make p2-reproduce`; metrics.zeroed.mean")
    assert got == ["data/raw", "p3_cv5_<model>.json"]


@pytest.mark.parametrize(
    "argv, expected",
    [([], "reports/ci/check_docs.json"), (["--out", RECORD], RECORD)],
    ids=["default is git-ignored", "record only when named"],
)
def test_report_is_written_only_where_asked(monkeypatch, argv, expected):
    written = []
    monkeypatch.setattr(check_docs, "write_metrics_json", lambda path, **kw: written.append((path, kw["artifacts"])))
    check_docs.main(argv)
    assert written == [(REPO_ROOT / expected, [expected])]


@pytest.mark.parametrize("target, expected", [("check-docs", "reports/ci/check_docs.json"), ("reproduce", RECORD)])
def test_make_gives_the_tracked_record_to_reproduce_only(target, expected):
    """What the recipes see: a dry run prints check-docs; for reproduce the exported variable is read from its recipe shell."""
    if target == "check-docs":
        command = ["make", "-n", "--no-print-directory", "check-docs"]
    else:
        command = ["make", "-s", "--no-print-directory", "reproduce", "PY=sh -c 'echo $$CHECK_DOCS_OUT' --"]
    env = {k: v for k, v in os.environ.items() if k not in ("CHECK_DOCS_OUT", "MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES")}
    done = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True)
    assert expected in done.stdout
