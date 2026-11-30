"""P7.6 (R6): documentation consistency check.  ``python -m btmri.report.check_docs``  (``make check-docs``)

Why: a rubric row or a results table that points at a file that is not there is not evidence. The script checks
(i) every file named in ``06_RUBRIC_MAP.md`` and ``RESULTS.md`` exists, (ii) every rubric Status is Done or N/A with a reason,
(iii) every run ID found in ``reports/metrics`` has an entry in ``03_EXPERIMENTS.md``, (iv) DEFENSE.md and GLOSSARY.md have a
section for each phase P0–P7 (P7 is written in P7.8 and is reported as pending). It writes
``reports/metrics/p7_check_docs.json`` and exits non-zero on any missing item.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import METRICS, REPO_ROOT

OUT = METRICS / "p7_check_docs.json"
PATH_DOCS = ("docs/06_RUBRIC_MAP.md", "docs/RESULTS.md")
EXTENSIONS = "json|png|md|csv|parquet|npz|yaml|py|txt"
FILE_TOKEN = re.compile(rf"(?<![\w<>./-])([\w<>./-]*[\w>]\.(?:{EXTENSIONS})(?:/\.(?:{EXTENSIONS}))?)(?![\w/])")
DIR_TOKEN = re.compile(r"`((?:data|reports|src|configs|docs|scripts|tests|models|app)/[\w./-]*)`")
#: bare names are looked up here; data/processed holds the clean lists the rubric names without a folder
SEARCH = ("reports/metrics", "reports/figures", ".", "data/processed")
PLACEHOLDERS = {"<testset>": ("internal_test", "official", "clean_t1", "clean_t2")}
RUN_ID = re.compile(r"P\d-[A-Z]{3}-\d{3}")
PHASES = tuple(f"P{i}" for i in range(8))
PENDING_PHASE = "P7"


# ------------------------------------------------------------------ (i) paths
def expand(token: str) -> list[str]:
    """``a.json/.png`` names two files; ``<testset>`` names the four test sets; other ``<x>`` stays a wildcard."""
    both = re.fullmatch(r"(.+)\.(\w+)/\.(\w+)", token)
    names = [f"{both[1]}.{both[2]}", f"{both[1]}.{both[3]}"] if both else [token]
    for mark, values in PLACEHOLDERS.items():
        names = [x for n in names for x in ([n.replace(mark, v) for v in values] if mark in n else [n])]
    return names


def cited_paths(text: str) -> list[str]:
    """Every file name or repository path a document mentions."""
    found = {n for t in FILE_TOKEN.findall(text) for n in expand(t)}
    found |= set(DIR_TOKEN.findall(text))
    return sorted(found)


def exists(name: str, root: Path) -> bool:
    pattern = re.sub(r"<[^>]*>", "*", name.rstrip("/"))
    bases = [root] if "/" in pattern else [root / d for d in SEARCH]
    return any(any(base.glob(pattern)) for base in bases)


def missing_paths(root: Path, docs: tuple[str, ...] = PATH_DOCS) -> tuple[list[str], int]:
    missing, n = [], 0
    for doc in docs:
        path = root / doc
        if not path.is_file():
            missing.append(f"{doc}: the document itself is missing")
            continue
        names = cited_paths(path.read_text(encoding="utf-8"))
        n += len(names)
        missing += [f"{doc}: {name}" for name in names if not exists(name, root)]
    return missing, n


# ------------------------------------------------------------------ (ii) rubric status
def split_top(text: str, sep: str = ";") -> list[str]:
    """Split at ``sep`` outside parentheses."""
    parts, depth, current = [], 0, ""
    for ch in text:
        depth += (ch == "(") - (ch == ")")
        if ch == sep and depth <= 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    return [p.strip() for p in [*parts, current] if p.strip()]


def status_ok(status: str) -> bool:
    """"Done…", "N/A (reason)", or several "<part>: Done…" entries that are all done."""
    status = status.strip()
    if status.startswith("Done"):
        return True
    if status.startswith("N/A"):
        return bool(re.sub(r"^N/A[\s:(—-]*", "", status).strip(") ."))
    parts = [re.sub(r"\([^()]*\)", "", p) for p in split_top(status)]
    return bool(parts) and all(re.match(r"[^:]*:\s*Done", p) for p in parts)


def rubric_rows(text: str) -> list[tuple[str, str]]:
    """(row name, status) for every table row under a header that has a Status column."""
    rows, in_table = [], False
    for line in text.splitlines():
        if not line.startswith("|"):
            in_table = False
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[-1] == "Status":
            in_table = True
        elif in_table and not set(line) <= set("|-: "):
            name = cells[1] if cells[0].isdigit() else cells[0]
            rows.append((name, cells[-1]))
    return rows


def bad_statuses(root: Path) -> tuple[list[str], int]:
    rows = rubric_rows((root / "docs/06_RUBRIC_MAP.md").read_text(encoding="utf-8"))
    bad = [f"{name}: {status}" for name, status in rows if not status_ok(status)]
    return bad if rows else ["no rubric rows found"], len(rows)


# ------------------------------------------------------------------ (iii) run IDs
def _run_id_fields(node: object) -> list[str]:
    if isinstance(node, dict):
        own = RUN_ID.findall(node["run_id"]) if isinstance(node.get("run_id"), str) else []
        return own + [x for v in node.values() for x in _run_id_fields(v)]
    if isinstance(node, list):
        return [x for v in node for x in _run_id_fields(v)]
    return []


def run_ids(metrics_dir: Path) -> dict[str, str]:
    """``run ID -> one file it was found in`` (file names and ``run_id`` fields)."""
    found: dict[str, str] = {}
    for path in sorted(metrics_dir.glob("*")):
        ids = RUN_ID.findall(path.name)
        if path.suffix == ".json":
            ids += _run_id_fields(json.loads(path.read_text(encoding="utf-8")))
        for run_id in ids:
            found.setdefault(run_id, path.name)
    return found


def missing_run_ids(root: Path) -> tuple[list[str], int]:
    listed = set(RUN_ID.findall((root / "docs/03_EXPERIMENTS.md").read_text(encoding="utf-8")))
    found = run_ids(root / "reports/metrics")
    return [f"{k} (in {v})" for k, v in sorted(found.items()) if k not in listed], len(found)


# ------------------------------------------------------------------ (iv) phase sections
def phase_sections(text: str) -> dict[str, bool]:
    """``phase -> has body`` for every heading that starts with a phase name."""
    out: dict[str, bool] = {}
    blocks = re.split(r"^(?=#{1,6} )", text, flags=re.M)
    for block in blocks:
        head, _, body = block.partition("\n")
        m = re.match(r"#{1,6} (P\d)\b", head)
        if m:
            out[m[1]] = body.strip() not in ("", "_TBD_")
    return out


def phase_coverage(root: Path) -> tuple[list[str], list[str], list[str]]:
    """(missing, pending, notes) for DEFENSE.md and GLOSSARY.md."""
    missing, pending, notes = [], [], []
    for doc in ("docs/DEFENSE.md", "docs/GLOSSARY.md"):
        path = root / doc
        if not path.is_file():
            missing.append(f"{doc}: file missing")
            continue
        sections = phase_sections(path.read_text(encoding="utf-8"))
        for phase in PHASES:
            if phase == PENDING_PHASE and not sections.get(phase):
                pending.append(f"{doc}: {phase} pending P7.8")
            elif phase not in sections:
                missing.append(f"{doc}: no section for {phase}")
            elif not sections[phase]:
                notes.append(f"{doc}: section {phase} exists but is empty or TBD")
    return missing, pending, notes


# ------------------------------------------------------------------ run
def check(root: Path = REPO_ROOT) -> dict:
    paths, n_paths = missing_paths(root)
    statuses, n_rows = bad_statuses(root)
    ids, n_ids = missing_run_ids(root)
    sections, pending, notes = phase_coverage(root)
    missing = {"paths": paths, "rubric_status": statuses, "run_ids": ids, "phase_sections": sections}
    n_missing = sum(len(v) for v in missing.values())
    return {"checked": {"paths": n_paths, "rubric_rows": n_rows, "run_ids": n_ids, "phases": list(PHASES)},
            "missing": missing, "n_missing_by_check": {k: len(v) for k, v in missing.items()}, "n_missing": n_missing,
            "pending": pending, "notes": notes, "pass": n_missing == 0}


def main() -> int:
    result = check()
    write_metrics_json(OUT, run_id="p7_check_docs", phase=7, task="REP", cfg=load_config(repo_path("configs/audit.yaml")),
                       metrics=result, artifacts=[str(OUT.relative_to(REPO_ROOT))])
    for name, items in result["missing"].items():
        print(f"{name}: {len(items)} missing")
        for item in items:
            print(f"  - {item}")
    for item in result["pending"]:
        print(f"pending: {item}")
    for item in result["notes"]:
        print(f"note: {item}")
    print(f"checked {result['checked']}; total missing {result['n_missing']} -> {'PASS' if result['pass'] else 'FAIL'}")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
