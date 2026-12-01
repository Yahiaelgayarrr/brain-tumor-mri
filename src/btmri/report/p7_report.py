"""P7.9: the Phase 7 report.  ``python -m btmri.report.p7_report``  (``--junit`` records the pytest counts of both clones)

Why: the report repeats many numbers of the reproduction records; filling a template from the files means none is typed by
hand. Placeholders are those of ``public_docs`` plus ``count::name``, ``short::file::key`` and the P7 tables.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from btmri.report import public_docs as P
from btmri.report.repro_final import STAGES
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json
from btmri.utils.paths import DOCS, METRICS

TEMPLATE = DOCS / "templates" / "PHASE_7_REPORT.md.tmpl"
REPORT = DOCS / "phases" / "PHASE_7_REPORT.md"
LOG = DOCS / "phases" / "PHASE_7_LOG.md"
EXPERIMENTS = DOCS / "03_EXPERIMENTS.md"
PYTEST_JSON = METRICS / "p7_pytest_clones.json"
HEADING = re.compile(r"^## (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) — (.+)$", re.M)


def junit_counts(path: Path) -> dict:
    """Totals of a ``pytest --junitxml`` file."""
    suites = ET.parse(path).getroot().iter("testsuite")
    total = {k: 0 for k in ("tests", "failures", "errors", "skipped")}
    for suite in suites:
        for key in total:
            total[key] += int(suite.get(key, 0))
    return {**total, "passed": total["tests"] - total["failures"] - total["errors"] - total["skipped"]}


def record_pytest(clones: list[tuple[str, Path, Path]]) -> None:
    """``clones`` = (name, clone folder, junit file); the commit and tree state are read from each clone."""
    metrics = {}
    for name, folder, xml in clones:
        git = lambda *a: (
            subprocess.run(["git", "-C", str(folder), *a], capture_output=True, text=True, check=True).stdout
        )
        metrics[name] = {
            **junit_counts(xml),
            "commit": git("rev-parse", "--short", "HEAD").strip(),
            "tree_dirty": bool(git("status", "--porcelain").strip()),
        }
    write_metrics_json(
        PYTEST_JSON,
        run_id="p7_pytest_clones",
        phase=7,
        task="REP",
        cfg=load_config(repo_path("configs/audit.yaml")),
        metrics=metrics,
        artifacts=[],
    )


def _json(name: str) -> dict:
    return json.loads((METRICS / name).read_text(encoding="utf-8"))["metrics"]


def _table(head: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def tables(name: str) -> str:
    if name == "retrain":
        rows = [
            [
                r["quantity"],
                f"{r['original']:.4f}",
                f"{r['reproduced']:.4f}",
                f"{r['difference']:g}",
                f"±{r['tolerance']:g}",
                r["verdict"],
            ]
            for r in _json("p7_repro_retrain.json")["tolerance_table"]
        ]
        return _table(["quantity", "original", "retrain", "difference", "tolerance", "verdict"], rows)
    if name == "weights":
        w = _json("p7_repro_weights.json")
        rows = [
            [model, key, v["n"], v["verdict"]]
            for model in ("classifier", "plane", "segmenter", "gradcam")
            for key, v in w[model].items()
        ]
        return _table(["model", "set", "n", "verdict"], rows)
    if name == "stages":
        m = _json("p7_repro_final.json")
        rows = [[f"`{s}`", m["stages"][s]["exit_code"], m["stages"][s]["wall_s"]] for s in STAGES]
        return _table(["stage", "exit code", "wall time (s)"], rows + [["**total**", "all passed", m["total_wall_s"]]])
    if name == "exceptions":
        rows = [
            [f"`{Path(rel).name}`", f"`{d['key']}`", d["reason"]]
            for rel, f in _json("p7_repro_final.json")["files"].items()
            for d in f["named_exceptions"]
        ]
        return _table(["file", "key", "why it may differ"], rows)
    if name == "redflag":
        values = _json("p7_repro_retrain.json")["red_flag"]["accuracies"]
        rows = [
            [k, f"{v:.4f}", "yes" if v >= 0.99 else "no", "`reports/metrics/p7_repro_retrain.json`"]
            for k, v in values.items()
        ]
        return _table(["val accuracy (retrain)", "value", "≥ 0.99", "source"], rows)
    if name == "pytest":
        rows = [
            [clone, f"`{v['commit']}`", v["passed"], v["failures"] + v["errors"], v["skipped"]]
            for clone, v in _json(PYTEST_JSON.name).items()
        ]
        return _table(
            ["clone", "commit (tree before this task's commit)", "passed", "failed or errors", "skipped"], rows
        )
    if name == "timeline":
        return _table(
            ["time (Cairo)", "log entry"], [list(m) for m in HEADING.findall(LOG.read_text(encoding="utf-8"))]
        )
    raise KeyError(name)


def count(name: str) -> int:
    if name == "reproduction_rows":
        return EXPERIMENTS.read_text(encoding="utf-8").count("reproduction (E-P7): saved")
    final = _json("p7_final_results.json")
    return {
        "result_rows": lambda: sum(len(b["rows"]) for s in final["sections"] for b in s["blocks"]),
        "result_files": lambda: len(final["source_files"]),
        "not_available": lambda: len(final["not_available"]),
    }[name]()


def render(template: str) -> str:
    res = P.results()

    def resolve(match: re.Match) -> str:
        kind, *args = match.group(1).split("::")
        if kind == "table":
            return tables(args[0])
        if kind == "count":
            return str(count(args[0]))
        if kind == "short":
            return str(P.metric(args[0], args[1]))[:7]
        return P.resolve(match.group(1), res)

    return P.PLACEHOLDER.sub(resolve, template)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--junit", nargs=3, action="append", metavar=("NAME", "CLONE", "XML"), help="record pytest counts first"
    )
    a = ap.parse_args()
    if a.junit:
        record_pytest([(name, Path(folder), Path(xml)) for name, folder, xml in a.junit])
    REPORT.write_text(render(TEMPLATE.read_text(encoding="utf-8")), encoding="utf-8")
    print("->", REPORT.name)


if __name__ == "__main__":
    main()
