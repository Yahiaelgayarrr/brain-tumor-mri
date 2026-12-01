"""P7.2 (R2): rebuild ``data/processed`` from raw and compare it with the committed reference.

``python -m btmri.report.repro_data reference --original <dir>``  write ``p7_processed_reference.json`` from the original build
``python -m btmri.report.repro_data run [--force] [--original <dir>]``  rebuild, compare, write ``p7_repro_data.json``
``python -m btmri.report.repro_data diff --original <dir>``  add the semantic diff to the result without rebuilding
``python -m btmri.report.repro_data add-columns --original <dir>``  add the canonical metadata column list to the reference
``python -m btmri.report.repro_data verify``  re-compare the current ``data/processed`` only (writes nothing)

Why: "the splits and crops can be rebuilt" must be a per-file sha256 comparison, not a claim. The reference is committed, so a
stranger can compare without the original clone. The rebuild runs the committed P1 and P2 chains; the P1-P6 evidence files they
rewrite are copied to ``logs/p7_rebuild_reports/``, compared, and restored from git.

Comparison classes: A must be byte-identical (anything not listed is A); B is compared and reported; C is excluded, with a reason.
Exit code is non-zero on a chain failure, any class-A difference or a failed CT-screen check.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from btmri.audit.repro_check import IGNORE_KEY, diff
from btmri.report.reproduce import run_stages
from btmri.utils.code_hash import compute_code_hash
from btmri.utils.metrics_io import json_safe, load_config, repo_path, sha256_file
from btmri.utils.paths import LOGS, METRICS, REPO_ROOT
from btmri.utils.run_meta import build_run_record, save_run_record

RUN_ID = "P7-REP-002"
PROCESSED = REPO_ROOT / "data" / "processed"
REFERENCE_JSON = METRICS / "p7_processed_reference.json"
DATA_JSON = METRICS / "p7_repro_data.json"
LOG_PATH = LOGS / "p7_repro_data.log"
REPORTS_COPY = LOGS / "p7_rebuild_reports"
CHAIN = ["p1-reproduce", "ct-scores", "p2-reproduce"]
ETA_MINUTES = 40
LIST_CAP = 50
#: files `make data` leaves in data/processed before the rebuild (P7.1); everything else blocks a run without FORCE
ALLOWED_BEFORE = (".gitkeep", "manifest.csv", "download_info.json")
CLASS_C = {
    "download_info.json": "holds the download timestamp",
    "p2_hashes_before.json": "snapshot taken at the start of the chain",
    ".gitkeep": "empty placeholder",
}
CLASS_B = (
    "ct_scores.parquet",
    "dup_*.parquet",
    "dup_*.npy",
    "tier2_feats_resnet50.*",
    "thumb8.npy",
    "thumb8.names.txt",
    "probe_features_p2*.parquet",
)
EXPECTED_CLOSURE = [(1, 54, 45), (2, 105, 18), (3, 160, 0)]
VOLATILE_KEYS = {"timestamp", "git_hash", "git_dirty", "code_hash", "env"}
MODEL_RUNS = ("P3-CLS-006", "P3-PLN-002", "P4-SEG-005")


# ------------------------------------------------------------------ hashing and comparison
def classify(rel: str) -> str:
    """Comparison class of a path relative to data/processed; anything not listed is A."""
    if rel in CLASS_C:
        return "C"
    return "B" if any(fnmatch.fnmatchcase(rel, p) for p in CLASS_B) else "A"


def hash_tree(root: Path) -> dict[str, str]:
    """``relpath -> sha256`` for every file under ``root``."""
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def folder_manifest_hash(files: dict[str, str]) -> str:
    """sha256 of the sorted ``relpath<TAB>sha256`` lines: one number for a folder of images."""
    return hashlib.sha256("".join(f"{k}\t{files[k]}\n" for k in sorted(files)).encode()).hexdigest()


def compare_hashes(reference: dict[str, str], current: dict[str, str]) -> dict[str, list[str]]:
    """Split the union of both file sets into equal / different / missing (reference only) / extra (current only)."""
    shared = reference.keys() & current.keys()
    return {
        "equal": sorted(k for k in shared if reference[k] == current[k]),
        "different": sorted(k for k in shared if reference[k] != current[k]),
        "missing": sorted(reference.keys() - current.keys()),
        "extra": sorted(current.keys() - reference.keys()),
    }


def summarize_comparison(reference: dict[str, str], current: dict[str, str]) -> dict:
    """Per top-level file and per image folder; ``class_a_identical`` is the pass condition of R2."""
    res = compare_hashes(reference, current)
    status = {k: s for s, names in res.items() for k in names}
    files: dict[str, dict] = {}
    folders: dict[str, dict] = {}
    for rel, st in sorted(status.items()):
        cls = classify(rel)
        if "/" not in rel:
            files[rel] = {"class": cls, "status": st, "equal": st == "equal"}
            continue
        d = folders.setdefault(rel.rsplit("/", 1)[0], {"names": []})
        d["names"].append(rel)
    for name, d in folders.items():
        names = d.pop("names")
        ref = {n: reference[n] for n in names if n in reference}
        cur = {n: current[n] for n in names if n in current}
        bad = [n for n in names if status[n] != "equal"]
        d.update(
            {
                "class": classify(name + "/x"),
                "n_total": len(ref),
                "n_current": len(cur),
                "n_equal": len(names) - len(bad),
                "manifest_sha256_reference": folder_manifest_hash(ref),
                "manifest_sha256_current": folder_manifest_hash(cur),
                "manifest_equal": folder_manifest_hash(ref) == folder_manifest_hash(cur),
                "not_equal": {n: status[n] for n in bad[:LIST_CAP]},
            }
        )
        d["equal"] = d["manifest_equal"]
    bad_a = sorted(k for k, s in status.items() if s != "equal" and classify(k) == "A")
    entries = [*files.values(), *folders.values()]
    counts = {
        c: {
            "n_entries": sum(e["class"] == c for e in entries),
            "n_equal": sum(e["class"] == c and e["equal"] for e in entries),
        }
        for c in ("A", "B")
    }
    return {
        "files": files,
        "folders": folders,
        "per_class": counts,
        "n_files_reference": len(reference),
        "n_files_equal": len(res["equal"]),
        "n_class_a_files": sum(classify(k) == "A" for k in status),
        "n_class_a_not_identical": len(bad_a),
        "class_a_not_identical": bad_a[:LIST_CAP],
        "class_a_identical": not bad_a,
        "class_c_excluded": CLASS_C,
        "generated_empty_mask_folders": "none on disk (D-013 empty masks are made by the loader)",
    }


# ------------------------------------------------------------------ semantic diff (needs the original folder)
def column_order_diagnostic(a: Path, b: Path) -> dict:
    """For two parquet tables with the same columns: is column order the WHOLE difference? Reorders a temporary copy only."""
    x, y = pd.read_parquet(a), pd.read_parquet(b)
    if set(x.columns) != set(y.columns) or list(x.columns) == list(y.columns):
        return {}
    r = y[list(x.columns)]
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "reordered.parquet"
        r.to_parquet(copy, index=False)
        sha = sha256_file(copy)
    return {
        "frames_equal_after_reorder": bool(x.equals(r)),
        "sha256_reference": sha256_file(a),
        "sha256_current": sha256_file(b),
        "sha256_of_reordered_copy": sha,
        "reordered_copy_equals_reference": sha == sha256_file(a),
        "n_positions_differing": sum(i != j for i, j in zip(x.columns, y.columns)),
        "order_reference": list(x.columns),
        "order_current": list(y.columns),
    }


def _table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def table_diff(a: Path, b: Path) -> dict:
    """Which columns differ, on how many rows, and by how much (rows matched by position)."""
    x, y = _table(a), _table(b)
    out: dict = {
        "shape_reference": list(x.shape),
        "shape_current": list(y.shape),
        "columns_only_in_reference": sorted(set(x) - set(y)),
        "columns_only_in_current": sorted(set(y) - set(x)),
        "column_order_equal": list(x.columns) == list(y.columns),
        "dtypes_differ": {c: [str(x[c].dtype), str(y[c].dtype)] for c in x if c in y and x[c].dtype != y[c].dtype},
    }
    if len(x) != len(y):
        return out
    cols, any_row = {}, np.zeros(len(x), bool)
    for c in (c for c in x if c in y):
        u, v = x[c].astype(object).to_numpy(), y[c].astype(object).to_numpy()
        ne = np.array(
            [
                not (
                    (pd.isna(i) and pd.isna(j))
                    if (pd.api.types.is_scalar(i) and pd.isna(i)) or (pd.api.types.is_scalar(j) and pd.isna(j))
                    else i == j
                )
                for i, j in zip(u, v)
            ],
            bool,
        )
        if ne.any():
            any_row |= ne
            rec = {"n_rows": int(ne.sum())}
            if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
                rec["max_abs_delta"] = float(np.nanmax(np.abs(x[c].to_numpy(float)[ne] - y[c].to_numpy(float)[ne])))
            cols[c] = rec
    out.update(
        columns_differing=cols,
        n_rows_differing=int(any_row.sum()),
        only_file_or_schema_metadata=bool(not cols and out["column_order_equal"] and not out["dtypes_differ"]),
    )
    return out


def semantic_diff(comparison: dict, original: Path, current: Path) -> dict:
    """Describe every non-identical class A / B entry against the original files."""
    out: dict = {}
    for name, e in comparison["files"].items():
        a, b = original / name, current / name
        if e["equal"] or e["class"] == "C" or not (a.is_file() and b.is_file()):
            continue
        if a.suffix in (".parquet", ".csv"):
            out[name] = table_diff(a, b)
            if a.suffix == ".parquet" and not out[name]["column_order_equal"]:
                out[name]["column_order"] = column_order_diagnostic(a, b)
        elif a.suffix == ".npy":
            x, y = np.load(a), np.load(b)
            if x.shape != y.shape:
                out[name] = {"shape_reference": list(x.shape), "shape_current": list(y.shape)}
                continue
            d = np.abs(x.astype(float) - y.astype(float)).reshape(len(x), -1)
            out[name] = {"max_abs_delta": float(d.max()), "n_rows_differing": int((d > 0).any(axis=1).sum())}
        else:
            u, v = a.read_text().splitlines(), b.read_text().splitlines()
            out[name] = {"n_lines_differing": sum(i != j for i, j in zip(u, v)) + abs(len(u) - len(v))}
    for name, e in comparison["folders"].items():
        if e["equal"]:
            continue
        n, worst = 0, 0
        for p in sorted((current / name).glob("*.png")):
            q = original / name / p.name
            if not q.is_file() or sha256_file(p) == sha256_file(q):
                continue
            x, y = cv2.imread(str(p), cv2.IMREAD_UNCHANGED), cv2.imread(str(q), cv2.IMREAD_UNCHANGED)
            n += 1
            worst = max(worst, 255 if x.shape != y.shape else int(np.abs(x.astype(int) - y.astype(int)).max()))
        out[name] = {"n_png_differing": n, "max_pixel_diff": worst}
    return out


# ------------------------------------------------------------------ reference
def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _splits_cfg() -> dict:
    return load_config(repo_path("configs/splits.yaml"))


def confirmed_ct_ids() -> list[str]:
    """The recorded verdicts: ct (rounds 1-3) + the c00260 references."""
    rev = yaml.safe_load(repo_path("configs/ct_review.yaml").read_text())["reviews"]
    return sorted(r["basename"] for r in rev if r["verdict"] in ("ct", "ref_excluded"))


def recorded_hash_checks(hashes: dict[str, str]) -> dict:
    """Every sha256 of a processed file that an earlier phase committed, against the original files as they are now."""
    rep = _json(METRICS / "p2_reproducibility_check.json")["metrics"]["split_and_exclusion_files"]
    splits = _json(METRICS / "p2_splits.json")["metrics"]["output_sha256"]
    loc = _json(METRICS / "p5_location_agreement.json")

    def find(o: object, key: str) -> str | None:
        if isinstance(o, dict):
            if isinstance(o.get(key), str):
                return o[key]
            return next((r for v in o.values() if (r := find(v, key))), None)
        if isinstance(o, list):
            return next((r for v in o if (r := find(v, key))), None)
        return None

    rows = [
        {"file": n, "source": "p2_reproducibility_check.json", "recorded": rep[n]["after"]}
        for n in rep
        if n.endswith(".csv")
    ]
    rows += [{"file": n, "source": "p2_splits.json output_sha256", "recorded": h} for n, h in splits.items()]
    rows += [
        {
            "file": n,
            "source": f"p5_location_agreement.json ({loc['run_id']}, {loc['timestamp']})",
            "recorded": find(loc, f"data/processed/{n}"),
        }
        for n in ("metadata.parquet", "internal_test.csv")
    ]
    runs = {r: _json(METRICS / f"{r}.json") for r in MODEL_RUNS}
    rows += [
        {
            "file": "manifest.csv",
            "source": f"{r}.json data_manifest_hash ({j['timestamp']})",
            "recorded": j["data_manifest_hash"],
        }
        for r, j in runs.items()
    ]
    for row in rows:
        row["equal"] = hashes.get(row["file"]) == row["recorded"]
    return {
        "checks": rows,
        "all_equal": all(r["equal"] for r in rows),
        "data_manifest_hash_equals_model_runs": all(
            j["data_manifest_hash"] == hashes.get("manifest.csv") for j in runs.values()
        ),
    }


def write_reference(original: Path, out: Path = REFERENCE_JSON) -> int:
    """Hash the original ``data/processed`` (read only). Must run before any rebuild."""
    hashes = hash_tree(original)
    files = {
        k: {
            "class": classify(k),
            "sha256": v,
            "bytes": (original / k).stat().st_size,
            "mtime": datetime.fromtimestamp((original / k).stat().st_mtime, ZoneInfo("Africa/Cairo")).isoformat(
                timespec="seconds"
            ),
        }
        for k, v in hashes.items()
        if "/" not in k
    }
    folders: dict[str, dict] = {}
    for k, v in hashes.items():
        if "/" in k:
            folders.setdefault(k.rsplit("/", 1)[0], {})[k] = v
    folders_out = {
        d: {
            "class": classify(d + "/x"),
            "count": len(f),
            "manifest_sha256": folder_manifest_hash(f),
            "files": {k.rsplit("/", 1)[1]: v for k, v in f.items()},
        }
        for d, f in sorted(folders.items())
    }
    sc = pd.read_parquet(original / "ct_scores.parquet")
    metrics = {
        "source": "original clone data/processed, read only",
        "n_files": len(hashes),
        "manifest_hash_definition": "sha256 of the sorted lines 'relpath<TAB>sha256<LF>', relpath from data/processed",
        "classes": {"A": "must be byte-identical (default)", "B": list(CLASS_B), "C": CLASS_C},
        "metadata_columns": list(pd.read_parquet(original / "metadata.parquet").columns),
        "files": files,
        "folders": folders_out,
        "recorded_hash_checks": recorded_hash_checks(hashes),
        "confirmed_ct_ids": confirmed_ct_ids(),
        "ct_scores": {r.basename: [float(r.ring), float(r.max_cos_confirmed)] for r in sc.itertuples()},
    }
    rec = build_run_record(
        RUN_ID,
        7,
        "REP",
        {"paths": {"processed_dir": "data/processed"}},
        42,
        json_safe(metrics),
        [str(out.relative_to(REPO_ROOT))],
    )
    rec["data_manifest_hash"] = hashes["manifest.csv"]
    rec["code_hash"] = compute_code_hash()
    save_run_record(rec, out)
    chk = metrics["recorded_hash_checks"]
    print(
        f"reference: {len(hashes)} files; recorded-hash checks all equal: {chk['all_equal']} ({len(chk['checks'])} checks)"
    )
    return 0 if chk["all_equal"] else 1


def add_reference_columns(original: Path, out: Path = REFERENCE_JSON) -> int:
    """Add the canonical metadata column list to an existing reference; only if the original file still has the recorded hash."""
    rec = _json(out)
    path = original / "metadata.parquet"
    if sha256_file(path) != rec["metrics"]["files"]["metadata.parquet"]["sha256"]:
        raise SystemExit("original metadata.parquet no longer matches the reference")
    rec["metrics"]["metadata_columns"] = list(pd.read_parquet(path).columns)
    rec["metrics"]["metadata_columns_added"] = {
        "timestamp": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(timespec="seconds"),
        "code_hash": compute_code_hash(),
    }
    save_run_record(rec, out)
    print(f"added {len(rec['metrics']['metadata_columns'])} metadata columns to {out.name}")
    return 0


def reference_hashes(rec: dict) -> dict[str, str]:
    """Flatten the reference JSON back to ``relpath -> sha256``."""
    m = rec["metrics"]
    out = {k: v["sha256"] for k, v in m["files"].items()}
    out.update({f"{d}/{n}": h for d, f in m["folders"].items() for n, h in f["files"].items()})
    return out


# ------------------------------------------------------------------ CT screen
def score_comparison(reference: dict[str, list[float]], current: pd.DataFrame) -> dict:
    """Recomputed ring score and cosine against the recorded ones: same images, max |delta|, same rank order, Spearman."""
    cur = current.set_index("basename")
    same_set = set(reference) == set(cur.index)
    names = sorted(set(reference) & set(cur.index))
    out: dict = {"n_reference": len(reference), "n_current": len(cur), "same_image_set": same_set}
    for i, col in enumerate(("ring", "max_cos_confirmed")):
        a = np.array([reference[n][i] for n in names])
        b = cur.loc[names, col].to_numpy(float)
        bn = np.array(names)
        out[col] = {
            "max_abs_delta": float(np.abs(a - b).max()),
            "n_differing": int((a != b).sum()),
            "identical_rank_order": bool(np.array_equal(np.lexsort((bn, -a)), np.lexsort((bn, -b)))),
            "spearman": float(spearmanr(a, b).statistic),
        }
    return out


def ct_checks(reference: dict, processed: Path, closure: dict | None) -> dict:
    """Confirmed CT set, exclusion counts and the A11 closure table, from the rebuilt files."""
    cfg = _splits_cfg()["ct_screen"]
    excl = pd.read_csv(processed / "exclusions.csv")
    ct = excl[excl["reason"] == "non_mri_ct"]
    by = {f"{s}/{c}": int(v) for (s, c), v in ct.groupby(["split", "class_code"]).size().items()}
    ids = sorted(ct["basename"])
    table = [(t["round"], t["n_reviewed"], t["n_new_ct"]) for t in closure["yield_table"]] if closure else []
    out = {
        "scores_vs_reference": score_comparison(
            reference["metrics"]["ct_scores"], pd.read_parquet(processed / "ct_scores.parquet")
        ),
        "n_exclusion_rows": len(excl),
        "n_confirmed_ct": len(ids),
        "by_split_class": by,
        "ids_equal_reference": ids == reference["metrics"]["confirmed_ct_ids"],
        "ids_equal_verdicts": ids == confirmed_ct_ids(),
        "counts_equal_expected": by == cfg["cumulative_expected_by_split_class_incl_ref"],
        "closure_table_round_reviewed_new_ct": table,
        "closure_closed": bool(closure and closure["closed"]),
        "final_round_new_ct": table[-1][2] if table else None,
        "rounds_1_to_3_replayed": False,
        "verdict_source": "configs/ct_review.yaml (dated interactive record)",
    }
    out["pass"] = bool(
        len(excl) == 73
        and len(ids) == 67
        and out["ids_equal_reference"]
        and out["ids_equal_verdicts"]
        and out["counts_equal_expected"]
        and table == EXPECTED_CLOSURE
        and out["closure_closed"]
        and out["scores_vs_reference"]["same_image_set"]
    )
    return out


# ------------------------------------------------------------------ guard and evidence protection
def guard_processed(processed: Path, force: bool) -> Path | None:
    """Refuse to rebuild over existing data. With ``force`` the folder is moved aside (never deleted); returns its new path."""
    processed.mkdir(parents=True, exist_ok=True)
    present = sorted(p.name for p in processed.iterdir() if p.name not in ALLOWED_BEFORE)
    if not present:
        return None
    if not force:
        raise SystemExit(
            f"REFUSED: {processed} is not empty ({len(present)} entries, e.g. {present[:3]}). "
            "Use FORCE=1 to move it to data/processed_prev_<timestamp>/ and rebuild."
        )
    moved = processed.with_name(
        f"{processed.name}_prev_{datetime.now(ZoneInfo('Africa/Cairo')).strftime('%Y%m%d_%H%M%S')}"
    )
    processed.rename(moved)
    processed.mkdir()
    for name in (".gitkeep", "download_info.json"):
        if (moved / name).is_file():
            shutil.copy2(moved / name, processed / name)
    return moved


def dirty_paths() -> dict[str, str]:
    """``path -> porcelain status`` for changed or untracked files under reports/, docs/ and configs/."""
    out = subprocess.run(
        ["git", "status", "--porcelain", "-z", "--untracked-files=all", "--", "reports", "docs", "configs"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {e[3:]: e[:2] for e in out.split("\0") if e}


def strip_volatile(obj: object) -> object:
    """Drop run-specific keys (time, git state, code hash, environment, wall times) at any depth."""
    if isinstance(obj, dict):
        return {
            k: strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_KEYS and not IGNORE_KEY.search(str(k))
        }
    return [strip_volatile(v) for v in obj] if isinstance(obj, list) else obj


def protect_evidence(before: dict[str, str]) -> dict:
    """Copy every file the chain changed to ``logs/p7_rebuild_reports/``, compare it with git HEAD, then restore it."""
    changed = {p: s for p, s in dirty_paths().items() if p not in before}
    shutil.rmtree(REPORTS_COPY, ignore_errors=True)
    result: dict = {"json": {}, "other": {}, "figures_restored": [], "new_untracked_moved": []}
    for rel, status in sorted(changed.items()):
        src, dst = REPO_ROOT / rel, REPORTS_COPY / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if status == "??":
            shutil.move(src, dst)
            result["new_untracked_moved"].append(rel)
            continue
        shutil.copy2(src, dst)
        old = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=REPO_ROOT, capture_output=True, check=True).stdout
        if rel.startswith("reports/figures/"):
            result["figures_restored"].append(rel)
        elif rel.endswith(".json"):
            keys = diff(strip_volatile(json.loads(old)), strip_volatile(_json(src)))
            result["json"][rel] = {"equal": not keys, "n_differing_keys": len(keys), "differing_keys": keys[:LIST_CAP]}
        elif rel.endswith(".parquet"):
            tmp = dst.with_suffix(".head.parquet")
            tmp.write_bytes(old)
            result["other"][rel] = table_diff(tmp, src)
        else:
            a, b = old.decode(errors="replace").splitlines(), src.read_text(errors="replace").splitlines()
            result["other"][rel] = {
                "n_lines_head": len(a),
                "n_lines_new": len(b),
                "n_lines_only_one_side": len(set(a) ^ set(b)),
            }
    tracked = [p for p, s in changed.items() if s != "??"]
    if tracked:
        subprocess.run(["git", "checkout", "--", *tracked], cwd=REPO_ROOT, check=True)
    result["n_json"] = len(result["json"])
    result["n_json_equal"] = sum(v["equal"] for v in result["json"].values())
    return result


def chain_verdicts() -> dict:
    """The verdicts of the chains' own checks (``repro-check`` for P1, ``p2-compare`` for P2), read before restoring."""
    p1 = _json(METRICS / "p1_reproducibility_check.json")
    p2 = _json(METRICS / "p2_reproducibility_check.json")
    keep1 = ("n_files", "n_compared", "n_identical", "all_identical")
    keep2 = (
        "all_split_and_exclusion_files_identical",
        "n_files",
        "n_compared",
        "n_identical",
        "all_compared_identical",
    )
    return {
        "p1_repro_check": {
            "timestamp": p1["timestamp"],
            **{k: p1["metrics"][k] for k in keep1},
            "differing": {
                n: r["differing_keys"][:10] for n, r in p1["metrics"]["files"].items() if r["identical"] is False
            },
        },
        "p2_compare": {
            "timestamp": p2["timestamp"],
            **{k: p2["metrics"][k] for k in keep2},
            "differing": {
                n: r["differing_keys"][:10] for n, r in p2["metrics"]["files"].items() if r["identical"] is False
            },
        },
    }


# ------------------------------------------------------------------ run
def write_result(section: dict) -> None:
    """Merge the P7.2 sections into ``p7_repro_data.json``; the raw section keeps its P7-REP-001 provenance."""
    old = _json(DATA_JSON) if DATA_JSON.exists() else {"metrics": {}}
    raw = old["metrics"].get("raw")
    if raw is not None and "provenance" not in raw:
        raw["provenance"] = {k: old.get(k) for k in ("run_id", "timestamp", "git_hash", "git_dirty", "code_hash")}
    metrics = {**({"raw": raw} if raw is not None else {}), **json_safe(section)}
    cfg = {name: load_config(repo_path(f"configs/{name}.yaml")) for name in ("audit", "preprocess", "splits")}
    rec = build_run_record(
        RUN_ID,
        7,
        "REP",
        cfg,
        42,
        metrics,
        [str(p.relative_to(REPO_ROOT)) for p in (DATA_JSON, REFERENCE_JSON, LOG_PATH)],
    )
    manifest = PROCESSED / "manifest.csv"
    rec["data_manifest_hash"] = sha256_file(manifest) if manifest.exists() else None
    rec["code_hash"] = compute_code_hash()
    save_run_record(rec, DATA_JSON)


def run(force: bool, original: Path | None) -> int:
    reference = _json(REFERENCE_JSON)
    pre = dirty_paths()
    unsafe = [p for p in pre if "p7" not in p.lower() and "PHASE_7" not in p and not p.startswith("docs/0")]
    if unsafe:
        raise SystemExit(f"REFUSED: uncommitted changes the rebuild could overwrite: {unsafe[:5]}")
    moved = guard_processed(PROCESSED, force)
    started = datetime.now(ZoneInfo("Africa/Cairo")).isoformat(timespec="seconds")
    print(
        f"rebuild start {started}; chain {' -> '.join(CHAIN)}; ETA about {ETA_MINUTES} min; log {LOG_PATH.relative_to(REPO_ROOT)}"
    )
    walls: dict[str, float] = {}
    t0 = time.monotonic()
    closure = verdicts = None
    try:
        code = run_stages(CHAIN, LOG_PATH, walls=walls)
        if code == 0:
            closure = _json(METRICS / "p2_ct_candidates.json")["metrics"].get("closure")
            verdicts = chain_verdicts()
    finally:
        evidence = protect_evidence(pre)
    section: dict = {
        "rebuild": {
            "started": started,
            "chain": CHAIN,
            "exit_code": code,
            "wall_s": walls,
            "total_wall_s": round(time.monotonic() - t0, 1),
            "forced_previous_moved_to": str(moved.name) if moved else None,
        },
        "evidence_json_comparison": {**evidence, "chain_checks": verdicts},
    }
    if code == 0:
        comparison = summarize_comparison(reference_hashes(reference), hash_tree(PROCESSED))
        section["processed"] = {"reference": str(REFERENCE_JSON.relative_to(REPO_ROOT)), **comparison}
        if original is not None:
            section["processed"]["semantic_diff"] = semantic_diff(comparison, original, PROCESSED)
        section["ct_screen"] = ct_checks(reference, PROCESSED, closure)
        ok = comparison["class_a_identical"] and section["ct_screen"]["pass"]
    else:
        ok = False
    section["pass"] = ok
    write_result(section)
    _print_summary(section)
    return 0 if ok else 1


def _print_summary(section: dict) -> None:
    p = section.get("processed")
    if p:
        for name, e in {**p["files"], **p["folders"]}.items():
            extra = f"  {e['n_equal']}/{e['n_total']}" if "n_total" in e else ""
            print(f"  [{e['class']}] {'equal    ' if e['equal'] else 'DIFFERENT'} {name}{extra}")
        print(f"class A identical: {p['class_a_identical']}; files equal {p['n_files_equal']}/{p['n_files_reference']}")
    if "ct_screen" in section:
        c = section["ct_screen"]
        print(
            f"CT screen pass: {c['pass']}; confirmed {c['n_confirmed_ct']}; closure {c['closure_table_round_reviewed_new_ct']}"
        )
    ev = section["evidence_json_comparison"]
    print(f"evidence JSONs regenerated {ev['n_json']}, equal {ev['n_json_equal']}; PASS: {section['pass']}")


def add_semantic_diff(original: Path) -> int:
    """Recompute the comparison and semantic diff of the current build and merge them into the result (no rebuild)."""
    rec = _json(DATA_JSON)
    comparison = summarize_comparison(reference_hashes(_json(REFERENCE_JSON)), hash_tree(PROCESSED))
    if comparison["n_files_equal"] != rec["metrics"]["processed"]["n_files_equal"]:
        raise SystemExit("data/processed changed since the recorded rebuild: rebuild instead")
    rec["metrics"]["processed"]["semantic_diff"] = json_safe(semantic_diff(comparison, original, PROCESSED))
    rec["metrics"]["processed"]["semantic_diff_provenance"] = {
        "timestamp": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(timespec="seconds"),
        "code_hash": compute_code_hash(),
    }
    save_run_record(rec, DATA_JSON)
    print(
        json.dumps(
            {
                k: {i: v[i] for i in v if i != "column_order"}
                | {"column_order": {i: j for i, j in v.get("column_order", {}).items() if not i.startswith("order_")}}
                for k, v in rec["metrics"]["processed"]["semantic_diff"].items()
            },
            indent=1,
        )
    )
    return 0


def verify() -> int:
    comparison = summarize_comparison(reference_hashes(_json(REFERENCE_JSON)), hash_tree(PROCESSED))
    print(
        json.dumps(
            {
                k: comparison[k]
                for k in (
                    "per_class",
                    "n_files_reference",
                    "n_files_equal",
                    "class_a_identical",
                    "class_a_not_identical",
                )
            },
            indent=1,
        )
    )
    return 0 if comparison["class_a_identical"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ref = sub.add_parser("reference")
    ref.add_argument("--original", type=Path, required=True, help="original data/processed (read only)")
    r = sub.add_parser("run")
    r.add_argument("--force", action="store_true")
    r.add_argument(
        "--original", type=Path, help="optional original data/processed, for a semantic diff of any difference"
    )
    sub.add_parser("verify")
    c = sub.add_parser("add-columns")
    c.add_argument("--original", type=Path, required=True)
    d = sub.add_parser("diff")
    d.add_argument("--original", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "reference":
        return write_reference(a.original.resolve())
    if a.cmd == "run":
        return run(a.force, a.original.resolve() if a.original else None)
    if a.cmd == "add-columns":
        return add_reference_columns(a.original.resolve())
    if a.cmd == "diff":
        return add_semantic_diff(a.original.resolve())
    return verify()


if __name__ == "__main__":
    sys.exit(main())
