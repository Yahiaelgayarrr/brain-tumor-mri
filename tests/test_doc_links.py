"""Every metrics JSON / figure PNG cited in the audit docs must exist (CLAUDE.md §7: a number or figure without its file is not evidence).

Scope: names starting with ``p0_``/``p1_``/``p2_`` (+ ``env_check``) are P0-P2 evidence and must exist. Names of later phases
(``p3_`` … ``p8_``) are listed as Planned in the docs and are skipped. Explicit ``reports/(metrics|figures)/<name>`` paths are
checked too unless the name is a later-phase or placeholder name.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [
    "docs/04_DATA_AUDIT.md",
    "docs/06_RUBRIC_MAP.md",
    "docs/phases/PHASE_1_REPORT.md",
    "docs/phases/PHASE_2_REPORT.md",
    "docs/phases/PHASE_2_LOG.md",
    "docs/DEFENSE.md",
    "docs/GLOSSARY.md",
]
BASENAME = re.compile(r"(?<![A-Za-z0-9_])((?:p[012]_|env_check)[A-Za-z0-9_]*)\.(json|png)(?![A-Za-z0-9_])")
FULL = re.compile(r"reports/(metrics|figures)/([A-Za-z0-9_]+)\.(json|png)")
FUTURE = re.compile(r"^p[3-8]_")


def cited(text: str) -> set[tuple[str, str]]:
    """(directory, file name) pairs cited in ``text``."""
    out = {("metrics" if ext == "json" else "figures", f"{stem}.{ext}") for stem, ext in BASENAME.findall(text)}
    out |= {(d, f"{stem}.{ext}") for d, stem, ext in FULL.findall(text) if not FUTURE.match(stem)}
    return out


@pytest.mark.parametrize("doc", DOCS)
def test_cited_reports_exist(doc: str) -> None:
    p = ROOT / doc
    if not p.exists():
        pytest.skip(f"{doc} not written yet")
    refs = cited(p.read_text())
    assert refs or doc.endswith(("GLOSSARY.md", "PHASE_2_LOG.md")), (
        f"{doc} cites no P0-P2 evidence files (regex broken?)"
    )
    missing = sorted(f"reports/{d}/{n}" for d, n in refs if not (ROOT / "reports" / d / n).exists())
    assert not missing, f"{doc} cites files that do not exist: {missing}"


def test_regex_examples() -> None:
    t = "see `reports/metrics/p1_x.json`, p1_y.png, p3_eval_<testset>.json and reports/figures/p4_z.png and env_check.json"
    assert cited(t) == {("metrics", "p1_x.json"), ("figures", "p1_y.png"), ("metrics", "env_check.json")}
