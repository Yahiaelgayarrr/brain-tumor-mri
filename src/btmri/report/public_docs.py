"""P7.7: README.md, the model card, the release notes and (P8a.7) ENGINEERING.md.  ``python -m btmri.report.public_docs``

Why: these are the pages strangers read first, so none of their numbers may be typed by hand. Each template holds prose and
placeholders; every placeholder is filled from a committed file and a missing key is an error.

Placeholders (``{{kind::arg::...}}``):
  ``r::section::block::label[::fmt]``   a row of p7_final_results.json (``block`` = start of the block title)
  ``j::file::a/b/c[::fmt]``             a value under ``metrics`` of reports/metrics/<file> (``env/...`` = the record's env)
  ``c::key``                            configs/models_hf.yaml
  ``table::name``                       headline | segmentation | checksums
  ``a20`` / ``disclaimer``              the approved D-015 A20 sentence, cue named / the app's disclaimer
  ``version``                           the ``version`` of pyproject.toml
  ``loopback``                          the host address compose.yaml publishes the app on
  ``caveat``                            the class-mix caveat of the exploratory copy-location result
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import yaml

from btmri.report.consolidate import DECISIONS, RESULTS_JSON, TEST_SETS, class_mix_caveat, name_cue, quote_a20
from btmri.utils.paths import CONFIGS, DOCS, METRICS, REPO_ROOT

TEMPLATES = DOCS / "templates"
MODEL_CARD = DOCS / "release" / "MODEL_CARD.md"
TARGETS = (
    (TEMPLATES / "README.md.tmpl", REPO_ROOT / "README.md"),
    (TEMPLATES / "MODEL_CARD.md.tmpl", MODEL_CARD),
    (TEMPLATES / "RELEASE_NOTES_v1.0.md.tmpl", DOCS / "release" / "RELEASE_NOTES_v1.0.md"),
    (TEMPLATES / "ENGINEERING.md.tmpl", DOCS / "ENGINEERING.md"),
    (TEMPLATES / "RELEASE_NOTES_v1.1.0.md.tmpl", DOCS / "release" / "RELEASE_NOTES_v1.1.0.md"),
)
PLACEHOLDER = re.compile(r"\{\{(.+?)\}\}")
HEADLINE_COLUMNS = (
    ("macro-F1", "macro-F1 (4-class)"),
    ("balanced accuracy", "balanced accuracy"),
    ("accuracy", "accuracy"),
    ("tumor sensitivity", "tumor sensitivity"),
    ("tumor specificity", "tumor specificity"),
)
SEG_COLUMNS = (
    ("tumor images", "tumor images"),
    ("Dice mean", "Dice mean"),
    ("Dice median", "Dice median"),
    ("IoU mean", "IoU mean"),
    ("no-tumor images with a false mask", "no-tumor images with a false mask"),
)


def results() -> dict:
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["metrics"]


def find_row(res: dict, section: str, block: str, label: str) -> dict:
    """The single row of section ``section`` whose block title starts with ``block`` and whose label is ``label``."""
    rows = [
        r
        for s in res["sections"]
        if s["id"] == section
        for b in s["blocks"]
        if b["title"].startswith(block)
        for r in b["rows"]
        if r["label"] == label
    ]
    if len(rows) != 1:
        raise KeyError(f"{len(rows)} rows for {section} / {block} / {label}")
    return rows[0]


def _block_title(res: dict, section: str, start: str) -> str:
    titles = [
        b["title"] for s in res["sections"] if s["id"] == section for b in s["blocks"] if b["title"].startswith(start)
    ]
    if len(titles) != 1:
        raise KeyError(f"{len(titles)} blocks for {section} / {start}")
    return titles[0]


def metric(file: str, key: str):
    record = json.loads((METRICS / file).read_text(encoding="utf-8"))
    node = record if key.startswith("env/") else record["metrics"]
    for part in key.split("/"):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def _result_table(res: dict, section: str, columns: tuple[tuple[str, str], ...], prefix: str) -> str:
    lines = ["| evaluation set | " + " | ".join(head for head, _ in columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for name in TEST_SETS:
        title = _block_title(res, section, name)
        cells = [find_row(res, section, name, prefix + label)["value"] for _, label in columns]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def checksum_table(manifest: dict) -> str:
    rows = [
        f"| {m['run_id']} | {m['role']} | `{f['asset']}` | {f['size']} | `{f['sha256']}` |"
        for m in manifest["models"]
        for f in m["files"]
    ]
    return "\n".join(["| run ID | role | file | bytes | sha256 |", "|---|---|---|---|---|", *rows])


def table(res: dict, name: str) -> str:
    if name == "headline":
        return _result_table(res, "headline", HEADLINE_COLUMNS, "primary (A15 rule): ")
    if name == "segmentation":
        return _result_table(res, "segmentation", SEG_COLUMNS, "")
    if name == "checksums":
        return checksum_table(yaml.safe_load((CONFIGS / "models.yaml").read_text()))
    raise KeyError(name)


def resolve(token: str, res: dict) -> str:
    kind, *args = token.split("::")
    if kind == "r":
        row = find_row(res, *args[:3])
        return format(row["raw"][0], args[3]) if len(args) > 3 else row["value"]
    if kind == "j":
        value = metric(args[0], args[1])
        return format(value, args[2]) if len(args) > 2 else str(value)
    if kind == "c":
        return str(yaml.safe_load((CONFIGS / "models_hf.yaml").read_text())[args[0]])
    if kind == "table":
        return table(res, args[0])
    if kind == "a20":
        return name_cue(quote_a20(DECISIONS.read_text(encoding="utf-8")))
    if kind == "caveat":
        return class_mix_caveat(metric("p3_eval_official.json", "leakage_by_partner_location/groups"))
    if kind == "version":
        return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    if kind == "loopback":  # one source: the README's `docker run -p` must publish where compose.yaml does
        compose = yaml.safe_load((REPO_ROOT / "compose.yaml").read_text(encoding="utf-8"))
        return compose["services"]["app"]["ports"][0].split(":")[0]
    if kind == "disclaimer":
        from btmri.inference import DISCLAIMER

        return DISCLAIMER
    raise KeyError(f"unknown placeholder {token!r}")


def render(template: str, res: dict | None = None) -> str:
    res = results() if res is None else res
    return PLACEHOLDER.sub(lambda m: resolve(m.group(1), res), template)


def render_file(template: Path, document: Path) -> Path:
    document.parent.mkdir(parents=True, exist_ok=True)
    document.write_text(render(template.read_text(encoding="utf-8")), encoding="utf-8")
    return document


def main() -> None:
    for template, document in TARGETS:
        print("->", render_file(template, document).relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
