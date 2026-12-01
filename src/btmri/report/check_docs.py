"""P7.6 (R6): documentation consistency check.  ``python -m btmri.report.check_docs``  (``make check-docs``)

Why: a rubric row or a results table that points at a file that is not there is not evidence. The script checks
(i) every file named in ``06_RUBRIC_MAP.md`` and ``RESULTS.md`` exists, (ii) every rubric Status is Done or N/A with a reason,
(iii) every run ID found in ``reports/metrics`` has an entry in ``03_EXPERIMENTS.md``, (iv) DEFENSE.md and GLOSSARY.md have a
DEFENSE.md has a non-empty section per phase P0–P7 and GLOSSARY.md is a table of unique terms, each with a definition. It
writes its report to ``--out`` and exits non-zero on any missing item. P0 and P7 of DEFENSE.md are written in
P7.8: they are listed as pending, which passes by default and fails with ``--strict`` (``make check-docs STRICT=1``).

The default report, ``reports/ci/check_docs.json``, is git-ignored: a check must not change the tree it checks. The tracked
P7 record ``reports/metrics/p7_check_docs.json`` is written only when named, which ``make reproduce`` does.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import REPO_ROOT

DEFAULT_OUT = "reports/ci/check_docs.json"
PATH_DOCS = ("docs/06_RUBRIC_MAP.md", "docs/RESULTS.md")
EXTENSIONS = "json|png|md|csv|parquet|npz|yaml|py|txt"
FILE_TOKEN = re.compile(rf"(?<![\w<>./-])([\w<>./-]*[\w>]\.(?:{EXTENSIONS})(?:/\.(?:{EXTENSIONS}))?)(?![\w/])")
DIR_TOKEN = re.compile(r"`((?:data|reports|src|configs|docs|scripts|tests|models|app)/[\w./-]*)`")
#: bare names are looked up here; data/processed holds the clean lists the rubric names without a folder
SEARCH = ("reports/metrics", "reports/figures", ".", "data/processed")
PLACEHOLDERS = {"<testset>": ("internal_test", "official", "clean_t1", "clean_t2")}
RUN_ID = re.compile(r"P\d-[A-Z]{3}-\d{3}")
PHASES = tuple(f"P{i}" for i in range(8))
PENDING_PHASES = ("P0", "P7")  # DEFENSE.md sections that P7.8 writes
PLACEHOLDER = re.compile(r"<!--.*?-->|_[\w &/]+:_|(?<![A-Za-z])(?:TBD|TODO)(?![A-Za-z])", re.S | re.I)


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
    """ "Done…", "N/A (reason)", or several "<part>: Done…" entries that are all done."""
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


# ------------------------------------------------------------------ (iv) DEFENSE.md phase sections, GLOSSARY.md entries
def has_content(body: str) -> bool:
    """False if only placeholders are left: TBD / TODO, italic labels such as "_Concepts:_", comments and punctuation."""
    return bool(re.search(r"[^\W_]", PLACEHOLDER.sub("", body)))


def phase_sections(text: str) -> dict[str, bool]:
    """``phase -> has content`` for every heading that starts with a phase name; subsections belong to their phase."""
    headings = list(re.finditer(r"^(#{1,6}) (.*)$", text, flags=re.M))
    out: dict[str, bool] = {}
    for i, head in enumerate(headings):
        name = re.match(r"(P\d)\b", head[2])
        if name:
            end = next((h.start() for h in headings[i + 1 :] if len(h[1]) <= len(head[1])), len(text))
            out[name[1]] = has_content(re.sub(r"^#.*$", "", text[head.end() : end], flags=re.M))
    return out


def defense_coverage(root: Path) -> tuple[list[str], list[str]]:
    """(missing, pending) phase sections of DEFENSE.md."""
    path = root / "docs/DEFENSE.md"
    if not path.is_file():
        return ["docs/DEFENSE.md: file missing"], []
    sections = phase_sections(path.read_text(encoding="utf-8"))
    missing, pending = [], []
    for phase in PHASES:
        if sections.get(phase):
            continue
        if phase in PENDING_PHASES:
            pending.append(f"docs/DEFENSE.md: {phase} pending P7.8")
        else:
            what = "only a placeholder" if phase in sections else "no section"
            missing.append(f"docs/DEFENSE.md: {phase} {what}")
    return missing, pending


def glossary_problems(root: Path) -> tuple[list[str], int]:
    """(problems, number of entries): every entry needs a term and a definition, and no term appears twice."""
    path = root / "docs/GLOSSARY.md"
    if not path.is_file():
        return ["docs/GLOSSARY.md: file missing"], 0
    problems, seen, n = [], set(), 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if cells == ["Term", "Meaning"]:
            continue
        n += 1
        if len(cells) != 2 or not cells[0] or not has_content(cells[1]):
            problems.append(f"docs/GLOSSARY.md: entry without a term and a definition: {line[:80]}")
        elif cells[0].casefold() in seen:
            problems.append(f"docs/GLOSSARY.md: duplicate term {cells[0]}")
        seen.add(cells[0].casefold())
    return problems if n else ["docs/GLOSSARY.md: no entries"], n


# ------------------------------------------------------------------ run
def check(root: Path = REPO_ROOT, strict: bool = False) -> dict:
    """All four checks; ``strict`` also requires that nothing is pending."""
    paths, n_paths = missing_paths(root)
    statuses, n_rows = bad_statuses(root)
    ids, n_ids = missing_run_ids(root)
    sections, pending = defense_coverage(root)
    glossary, n_terms = glossary_problems(root)
    missing = {
        "paths": paths,
        "rubric_status": statuses,
        "run_ids": ids,
        "defense_sections": sections,
        "glossary": glossary,
    }
    n_missing = sum(len(v) for v in missing.values())
    return {
        "strict": strict,
        "checked": {
            "paths": n_paths,
            "rubric_rows": n_rows,
            "run_ids": n_ids,
            "phases": list(PHASES),
            "glossary_entries": n_terms,
        },
        "missing": missing,
        "n_missing_by_check": {k: len(v) for k, v in missing.items()},
        "n_missing": n_missing,
        "pending": pending,
        "n_pending": len(pending),
        "pass": n_missing == 0 and not (strict and pending),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true", help="pending items fail too")
    ap.add_argument(
        "--out", default=DEFAULT_OUT, help=f"report file, from the repository root (default: {DEFAULT_OUT})"
    )
    args = ap.parse_args(argv)
    result = check(strict=args.strict)
    out = repo_path(args.out)
    write_metrics_json(
        out,
        run_id="p7_check_docs",
        phase=7,
        task="REP",
        cfg=load_config(repo_path("configs/audit.yaml")),
        metrics=result,
        artifacts=[str(out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out)],
    )
    for name, items in result["missing"].items():
        print(f"{name}: {len(items)} missing")
        for item in items:
            print(f"  - {item}")
    for item in result["pending"]:
        print(f"pending: {item}")
    mode = "strict" if args.strict else "default"
    print(
        f"checked {result['checked']}; mode {mode}; missing {result['n_missing']}, pending {result['n_pending']} -> "
        f"{'PASS' if result['pass'] else 'FAIL'}"
    )
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
