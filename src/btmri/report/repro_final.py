"""P7.9 (R8): record the single end-to-end ``make reproduce`` run.  ``python -m btmri.report.repro_final``

Why: the run overwrote the committed P7 records. This reads its log (stages, exit codes, wall times) and compares every
rewritten JSON with the version at the commit the run started from, so "the same values came out again" is checked by code.
Nothing is recomputed, scored or chosen. It writes ``reports/metrics/p7_repro_final.json`` only if every check passes, so a
later call on an edited tree cannot replace the record of the run.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess

from btmri.audit.repro_check import IGNORE_KEY
from btmri.report.repro_data import VOLATILE_KEYS, strip_volatile
from btmri.utils.metrics_io import load_config, repo_path, sha256_file, write_metrics_json
from btmri.utils.paths import METRICS, REPO_ROOT

RUN_ID = "P7-REP-005"
LOG = "logs/p7_reproduce_final.log"
OUT = METRICS / "p7_repro_final.json"
EXPERIMENTS = "docs/03_EXPERIMENTS.md"
RESULTS_MD = "docs/RESULTS.md"
STAGES = ("raw", "models", "repro-data", "repro-retrain", "repro-weights", "results", "check-docs STRICT=1")
N_TEST_ROWS = 13  # E-P7: rows one repro-weights pass appends to the test-set log
END = re.compile(r"^=== (.+?): end \S+\s+wall=([\d.]+)s\s+exit=(\d+)\s*$", re.M)
TOTAL = re.compile(r"^reproduce end \S+\s+wall=([\d.]+)s\s+(.+?)\s*$", re.M)

# Differences outside the shared volatile keys. Each is run bookkeeping, named one by one so nothing else can hide behind it.
_REBUILD = "metrics.rebuild."
_LINES = f"metrics.evidence_json_comparison.other.{EXPERIMENTS}."
EXPECTED = {
    "reports/metrics/P7-SEG-001.json": {
        "metrics.timing.projected_minutes_30_epochs": "projection from wall time",
        "metrics.timing.projected_minutes_60_epochs": "projection from wall time",
    },
    "reports/metrics/p7_repro_data.json": {
        _REBUILD + "started": "start time",
        _REBUILD + "forced_previous_moved_to": "folder name holding a time stamp",
        _LINES + "n_lines_head": "line count of the experiments log at the starting commit",
        _LINES + "n_lines_new": "line count of the experiments log at the starting commit",
        "metrics.processed.semantic_diff": "empty diagnostic, written only when ORIGINAL= is passed (not in this run)",
    },
    "reports/metrics/p7_repro_weights.json": {"metrics.git_at_start.hash": "git hash"},
}
MISSING = "<absent>"


def parse_log(text: str) -> dict:
    """Stage outcomes and the total of the outer chain (``repro-data`` prints inner chains of its own, which are skipped)."""
    ends = {
        name: {"wall_s": float(wall), "exit_code": int(code)}
        for name, wall, code in END.findall(text)
        if name in STAGES
    }
    totals = TOTAL.findall(text)
    if list(ends) != list(STAGES) or not totals:
        raise ValueError(f"stages found {list(ends)}, expected {list(STAGES)} and a final 'reproduce end' line")
    wall, verdict = totals[-1]
    return {
        "stages": ends,
        "total_wall_s": float(wall),
        "verdict": verdict,
        "all_exit_0": all(s["exit_code"] == 0 for s in ends.values()) and verdict == "all stages passed",
    }


def differences(a: object, b: object, path: str = "") -> list[tuple[str, object, object]]:
    """``(key path, old, new)`` wherever two records differ, after the shared volatile keys are dropped."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if key in VOLATILE_KEYS or IGNORE_KEY.search(str(key)):
                continue
            p = f"{path}.{key}" if path else str(key)
            if key in a and key in b:
                out += differences(a[key], b[key], p)
            else:
                out.append((p, a.get(key, MISSING), b.get(key, MISSING)))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]")]
    return [] if strip_volatile(a) == strip_volatile(b) else [(path, a, b)]


def classify(rel: str, old: object, new: object) -> dict:
    """Split the differences of one file into named bookkeeping ones and value changes."""
    known, changed = [], []
    for key, before, after in differences(old, new):
        reason = EXPECTED.get(rel, {}).get(key)
        if key == "metrics.processed.semantic_diff" and (before, after) != ({}, MISSING):
            reason = None
        entry = {"key": key, "head": before, "run": after}
        known.append({**entry, "reason": reason}) if reason else changed.append(entry)
    return {
        "equal": not changed,
        "equal_without_named_exceptions": not (known or changed),
        "named_exceptions": known,
        "value_changes": changed,
    }


def check_test_rows(old: str, new: str) -> dict:
    """The run may only append one more set of E-P7 rows, equal to earlier rows apart from the time stamp."""
    before, after = old.splitlines(), new.splitlines()
    added = [ln for ln in after if ln not in before and not ln.startswith(f"| {RUN_ID} |")]
    untimed = {ln.split("|", 2)[2] for ln in before if ln.count("|") > 2}
    return {
        "n_added": len(added),
        "n_removed": sum(1 for ln in before if ln not in after),
        "n_reproduction": sum("reproduction (E-P7)" in ln for ln in added),
        "n_equal_to_an_earlier_row": sum(ln.count("|") > 2 and ln.split("|", 2)[2] in untimed for ln in added),
    }


def rows_ok(rows: dict) -> bool:
    return (
        rows["n_removed"] == 0
        and rows["n_added"] == rows["n_reproduction"] == rows["n_equal_to_an_earlier_row"] == N_TEST_ROWS
    )


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout


def _metrics(name: str) -> dict:
    return json.loads((METRICS / name).read_text())["metrics"]


def retrain_summary(metrics: dict) -> dict:
    """The two facts behind "bit-identical": largest tolerance-table difference and number of unequal weight tensors."""
    exact = [v for v in metrics["exact_match"].values() if isinstance(v, dict) and "n_tensors_unequal" in v]
    return {
        "n_checks": len(metrics["tolerance_table"]),
        "n_pass": metrics["n_pass"],
        "max_abs_difference": max(abs(r["difference"]) for r in metrics["tolerance_table"]),
        "n_models": len(exact),
        "n_tensors": sum(v["n_tensors"] for v in exact),
        "n_tensors_unequal": sum(v["n_tensors_unequal"] for v in exact),
    }


def collect(ref: str) -> dict:
    run = parse_log(repo_path(LOG).read_text(encoding="utf-8", errors="replace"))
    out_rel = str(OUT.relative_to(REPO_ROOT))
    changed = [p for p in _git("diff", "--name-only", ref).split() if p != out_rel]
    jsons = [p for p in changed if p.startswith("reports/metrics/") and p.endswith(".json")]
    files = {
        p: {
            **classify(p, json.loads(_git("show", f"{ref}:{p}")), json.loads(repo_path(p).read_text())),
            "sha256": sha256_file(repo_path(p)),
        }
        for p in jsons
    }
    return {
        **run,
        "log": LOG,
        "compared_against": ref,
        "ignored": {"keys": sorted(VOLATILE_KEYS), "key_pattern": IGNORE_KEY.pattern},
        "files": files,
        "n_files_compared": len(files),
        "n_files_equal": sum(f["equal"] for f in files.values()),
        "n_files_equal_without_named_exceptions": sum(f["equal_without_named_exceptions"] for f in files.values()),
        "other_changed_files": [p for p in changed if p not in jsons],
        "results_md": {"identical": RESULTS_MD not in changed, "sha256": sha256_file(repo_path(RESULTS_MD))},
        "test_log": check_test_rows(
            _git("show", f"{ref}:{EXPERIMENTS}"), repo_path(EXPERIMENTS).read_text(encoding="utf-8")
        ),
        "retrain": retrain_summary(_metrics("p7_repro_retrain.json")),
    }


def passed(m: dict) -> bool:
    return (
        m["all_exit_0"]
        and m["n_files_compared"] > 0
        and m["n_files_equal"] == m["n_files_compared"]
        and m["results_md"]["identical"]
        and rows_ok(m["test_log"])
        and m["other_changed_files"] == [EXPERIMENTS]
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", help="commit the run started from (default: the one recorded by repro-weights)")
    a = ap.parse_args()
    ref = a.ref or _metrics("p7_repro_weights.json")["git_at_start"]["hash"]
    metrics = collect(ref)
    metrics["pass"] = passed(metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("files", "ignored")}, indent=1))
    for rel, f in metrics["files"].items():
        print(f"{'EQUAL' if f['equal'] else 'CHANGED'}  {rel}  named exceptions {len(f['named_exceptions'])}")
        for d in f["value_changes"]:
            print("    ", d)
    if not metrics["pass"]:
        print("FAIL: nothing written")
        return 1
    write_metrics_json(
        OUT,
        run_id=RUN_ID,
        phase=7,
        task="REP",
        cfg=load_config(repo_path("configs/audit.yaml")),
        metrics=metrics,
        artifacts=[LOG, EXPERIMENTS, RESULTS_MD],
        split="reproduction record (nothing scored)",
    )
    print(f"wrote {OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
