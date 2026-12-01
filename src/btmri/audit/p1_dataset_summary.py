"""P1.1 dataset summary (run P1-AUD-001): layout, release-manifest check, counts vs paper.
``python -m btmri.audit.p1_dataset_summary --config configs/audit.yaml`` -> reports/metrics/p1_dataset_summary.json

Why: proves the download is the dataset the paper describes (D-001). Every difference is listed, nothing is
silently fixed (CLAUDE.md §5). The JSON is written first; only then does the >1% gate set a non-zero exit code.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from btmri.data.labels import CLASS_CODES, FOLDER_TO_CODE, PLANE_CODES, SPLITS
from btmri.utils.metrics_io import load_config, manifest_hash, repo_path, sha256_file, write_metrics_json

RUN_ID = "P1-AUD-001"


def layout_tree(raw: Path, max_depth: int = 4) -> list[dict]:
    """Directories only (depth <= max_depth below ``raw``) with file count and extension counts per leaf dir."""
    out = []
    for d in sorted(p for p in [raw, *raw.rglob("*")] if p.is_dir()):
        depth = len(d.relative_to(raw).parts)
        if depth > max_depth:
            continue
        files = [f for f in d.iterdir() if f.is_file()]
        subdirs = [s for s in d.iterdir() if s.is_dir()]
        out.append(
            {
                "dir": d.relative_to(raw).as_posix() or ".",
                "depth": depth,
                "is_leaf": not subdirs,
                "n_files": len(files),
                "extensions": dict(Counter(f.suffix.lower() for f in files)),
            }
        )
    return out


def verify_release_manifest(cfg: dict, df: pd.DataFrame) -> dict:
    """Compare the release ``manifest.csv`` / ``manifest.json`` with our own scan (sha256, size, dims, label fields)."""
    rm = cfg["release_manifest"]
    base = repo_path(cfg["paths"]["raw_dir"]) / rm["subdir"]
    csv_p, json_p = base / rm["csv"], base / rm["json"]
    if not csv_p.exists():
        return {"found": False, "note": "no release manifest in Kaggle download; own manifest used"}
    rel = pd.read_csv(csv_p, dtype={"index": str})
    rel["key"] = rel["relative_path"].str.replace("\\", "/", regex=False)
    own = df[df["rel_path"].str.startswith(rm["subdir"] + "/")].copy()
    own["key"] = own["rel_path"].str[len(rm["subdir"]) + 1 :]
    own_media = own[own["role"].isin(["image", "mask"])].set_index("key")
    rel_i = rel.set_index("key")
    both = rel_i.index.intersection(own_media.index)
    sha_bad = [k for k in both if rel_i.at[k, "sha256"] != own_media.at[k, "sha256"]]
    dim_bad = [
        k
        for k in both
        if (rel_i.at[k, "width"], rel_i.at[k, "height"]) != (own_media.at[k, "width"], own_media.at[k, "height"])
    ]
    size_bad = [k for k in both if rel_i.at[k, "file_size_bytes"] != own_media.at[k, "bytes"]]
    # label fields in the release manifest vs our filename parse
    lab_bad = [
        k
        for k in both
        if (rel_i.at[k, "split"], rel_i.at[k, "tumor_code"], rel_i.at[k, "plane_code"])
        != (own_media.at[k, "split"], own_media.at[k, "class_code"], own_media.at[k, "plane_code"])
    ]
    res = {
        "found": True,
        "csv_rows": len(rel),
        "files_on_disk_images_masks": len(own_media),
        "listed_but_missing_on_disk": sorted(set(rel_i.index) - set(own_media.index))[:50],
        "n_listed_but_missing_on_disk": len(set(rel_i.index) - set(own_media.index)),
        "on_disk_but_not_listed": sorted(set(own_media.index) - set(rel_i.index))[:50],
        "n_on_disk_but_not_listed": len(set(own_media.index) - set(rel_i.index)),
        "n_verified_pairs": len(both),
        "n_sha256_mismatch": len(sha_bad),
        "sha256_mismatch": sha_bad[:50],
        "n_dimension_mismatch": len(dim_bad),
        "dimension_mismatch": dim_bad[:50],
        "n_filesize_mismatch": len(size_bad),
        "n_label_field_mismatch": len(lab_bad),
        "csv_file_sha256_matches_sidecar": None,
        "json_file_sha256_matches_sidecar": None,
        "json_rows": None,
        "json_csv_sha256_agree": None,
    }
    for name, p in (("csv", csv_p), ("json", json_p)):
        side = Path(str(p) + ".sha256")
        if side.exists():
            res[f"{name}_file_sha256_matches_sidecar"] = side.read_text().split()[0] == sha256_file(p)
    if json_p.exists():
        j = pd.DataFrame(json.loads(json_p.read_text()))
        res["json_rows"] = len(j)
        a = dict(zip(j["relative_path"].str.replace("\\", "/", regex=False), j["sha256"]))
        res["json_csv_sha256_agree"] = a == dict(zip(rel["key"], rel["sha256"]))
    return res


def assert_expected_consistent(exp: dict) -> None:
    """Fail loudly if the paper's class x plane table does not sum to its own class and plane totals."""
    for s in SPLITS:
        for c in CLASS_CODES:
            got = sum(exp["class_plane"][s][c].values())
            assert got == exp["cls_class"][s][c], f"class_plane {s}/{c} sums to {got} != {exp['cls_class'][s][c]}"
        for p in PLANE_CODES:
            got = sum(exp["class_plane"][s][c][p] for c in CLASS_CODES)
            assert got == exp["cls_plane"][s][p], f"class_plane {s}/{p} sums to {got} != {exp['cls_plane'][s][p]}"


def class_plane_comparison(cls: pd.DataFrame, exp: dict) -> dict:
    """Observed vs paper for every split x class x plane cell, with per-split summaries and net plane shift per class."""
    assert_expected_consistent(exp)
    cells, summary, shift = [], {}, {}
    for s in SPLITS:
        sub = cls[cls["split"] == s]
        diffs, pcts = [], []
        for c in CLASS_CODES:
            parts = []
            for p in PLANE_CODES:
                o = int(((sub["class_code"] == c) & (sub["plane_code"] == p)).sum())
                e = exp["class_plane"][s][c][p]
                d = o - e
                pct = 100.0 * d / e
                cells.append(
                    {"split": s, "class": c, "plane": p, "observed": o, "expected": e, "diff": d, "pct_diff": pct}
                )
                diffs.append(d)
                pcts.append(abs(pct))
                if d:
                    parts.append(f"{d:+d} {p}")
            shift[f"{c} {s}"] = ", ".join(parts) if parts else "none"
        summary[s] = {
            "n_cells": len(diffs),
            "n_cells_differing": sum(d != 0 for d in diffs),
            "sum_abs_diff": sum(abs(d) for d in diffs),
            "max_abs_pct_diff": max(pcts),
            "net_diff": sum(diffs),
        }
    return {
        "cells": cells,
        "per_split": summary,
        "net_plane_shift_per_class": shift,
        "source": "arXiv 2506.14318v5 class x plane table",
    }


def count_tables(df: pd.DataFrame, cfg: dict) -> dict:
    """Classification counts split x class x plane vs the paper (marginals), and segmentation counts."""
    exp = cfg["expected"]
    cls = df[(df["task"] == "classification") & (df["role"] == "image")]
    out: dict = {"cls_total_images": len(cls), "tables": {}, "cells": [], "max_abs_pct_diff": 0.0}

    def cell(label: str, observed: int, expected: int) -> dict:
        diff = observed - expected
        pct = 100.0 * diff / expected if expected else None
        return {"cell": label, "observed": observed, "expected": expected, "diff": diff, "pct_diff": pct}

    cells = []
    for s in SPLITS:
        sub = cls[cls["split"] == s]
        for c in CLASS_CODES:
            cells.append(cell(f"cls:{s}:{c}", int((sub["class_code"] == c).sum()), exp["cls_class"][s][c]))
        for p in PLANE_CODES:
            cells.append(cell(f"plane:{s}:{p}", int((sub["plane_code"] == p).sum()), exp["cls_plane"][s][p]))
        cells.append(cell(f"total:{s}", len(sub), exp["cls_total"][s]))
    cells.append(cell("total:all", len(cls), sum(exp["cls_total"].values())))
    out["cells"] = cells
    out["max_abs_pct_diff"] = max(abs(c["pct_diff"]) for c in cells if c["pct_diff"] is not None)
    out["n_cells_differing"] = sum(c["diff"] != 0 for c in cells)

    out["class_plane"] = class_plane_comparison(cls, exp)
    cp_ok = all(
        sum(c["observed"] for c in out["class_plane"]["cells"] if c["split"] == s) == int((cls["split"] == s).sum())
        for s in SPLITS
    )
    out["class_plane_observed_sums_to_split_totals"] = cp_ok
    out["gate"] = {
        "class_counts": "match"
        if all(c["diff"] == 0 for c in cells if c["cell"].startswith(("cls:", "total:")))
        else "DIFFER",
        "plane_counts": "match"
        if all(c["diff"] == 0 for c in cells if c["cell"].startswith("plane:"))
        else "differ (listed)",
        "max_abs_pct_diff": out["max_abs_pct_diff"],
        "escalation": "E-1 (Director, phase end)",
    }

    # full observed cross-tab (the paper gives only the marginals)
    ct = {}
    for s in SPLITS:
        for c in CLASS_CODES:
            for p in PLANE_CODES:
                ct[f"{s}/{c}/{p}"] = int(
                    ((cls["split"] == s) & (cls["class_code"] == c) & (cls["plane_code"] == p)).sum()
                )
    out["tables"]["cls_split_class_plane_observed"] = ct
    out["sums_consistent"] = all(
        sum(ct[f"{s}/{c}/{p}"] for c in CLASS_CODES for p in PLANE_CODES) == int((cls["split"] == s).sum())
        and sum(int(((cls["split"] == s) & (cls["class_code"] == c)).sum()) for c in CLASS_CODES)
        == int((cls["split"] == s).sum())
        and sum(int(((cls["split"] == s) & (cls["plane_code"] == p)).sum()) for p in PLANE_CODES)
        == int((cls["split"] == s).sum())
        for s in SPLITS
    )

    # folder label vs filename code, folder split vs filename split
    cls_disagree = cls[cls["folder_label"].map(FOLDER_TO_CODE) != cls["class_code"]]
    split_disagree = cls[cls["folder_split"] != cls["split"]]
    out["cls_folder_vs_filename_class_disagreements"] = {
        "n": len(cls_disagree),
        "paths": cls_disagree["rel_path"].tolist()[:50],
    }
    out["cls_folder_vs_filename_split_disagreements"] = {
        "n": len(split_disagree),
        "paths": split_disagree["rel_path"].tolist()[:50],
    }

    seg = df[df["task"] == "segmentation"]
    simg, smask = seg[seg["role"] == "image"], seg[seg["role"] == "mask"]
    seg_out: dict = {
        "n_images": len(simg),
        "n_masks": len(smask),
        "expected_total": exp["seg_tumor_total"],
        "per_split": {},
    }
    for s in SPLITS:
        im, mk = simg[simg["split"] == s], smask[smask["split"] == s]
        seg_out["per_split"][s] = {
            "images": len(im),
            "masks": len(mk),
            "expected_sum_of_tumor_classes": sum(v for k, v in exp["cls_class"][s].items() if k != "no"),
            "per_class": {c: int((im["class_code"] == c).sum()) for c in CLASS_CODES},
            "per_class_masks": {c: int((mk["class_code"] == c).sum()) for c in CLASS_CODES},
            "per_plane": {p: int((im["plane_code"] == p).sum()) for p in PLANE_CODES},
            "per_class_plane": {
                f"{c}/{p}": int(((im["class_code"] == c) & (im["plane_code"] == p)).sum())
                for c in CLASS_CODES
                for p in PLANE_CODES
            },
        }
    # pairing image <-> mask by stem, inside split
    stem = lambda d: set(d["rel_path"].str.rsplit("/", n=1).str[-1].str.rsplit(".", n=1).str[0])  # noqa: E731
    si, sm = stem(simg), stem(smask)
    seg_out["unmatched_images_no_mask"] = sorted(si - sm)[:50]
    seg_out["n_unmatched_images_no_mask"] = len(si - sm)
    seg_out["unmatched_masks_no_image"] = sorted(sm - si)[:50]
    seg_out["n_unmatched_masks_no_image"] = len(sm - si)
    seg_out["seg_images_equal_sum_of_tumor_classes_per_split"] = all(
        seg_out["per_split"][s]["images"] == seg_out["per_split"][s]["expected_sum_of_tumor_classes"] for s in SPLITS
    )
    seg_out["seg_folder_vs_filename_split_disagreements"] = int((seg["folder_split"] != seg["split"]).sum())
    out["segmentation"] = seg_out
    seg_total_diff = len(simg) - exp["seg_tumor_total"]
    out["seg_total_pct_diff"] = 100.0 * seg_total_diff / exp["seg_tumor_total"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    df = pd.read_csv(
        repo_path(cfg["paths"]["manifest_csv"]), dtype={"index": "Int64"}, keep_default_na=False, na_values=[""]
    )
    raw = repo_path(cfg["paths"]["raw_dir"])
    info = json.loads(repo_path(cfg["paths"]["download_info"]).read_text())

    media = df[df["role"].isin(["image", "mask"])]
    unreadable = media[media["readable"] == False]  # noqa: E712
    fails = df[(df["role"].isin(["image", "mask"])) & (df["parse_ok"] == False)]  # noqa: E712
    counts = count_tables(df, cfg)
    metrics = {
        "source": {
            "slug": info["slug"],
            "lastUpdated": info["kaggle_list_row"]["lastUpdated"],
            "kaggle_size_bytes": info["kaggle_list_row"]["size"],
            "version_note": info["version_note"],
            "licenses": info["kaggle_metadata_info"].get("licenses"),
            "zip_name": info["zip_name"],
            "zip_bytes": info["zip_bytes"],
            "zip_sha256": info["zip_sha256"],
            "zip_entries": info.get("zip_entries"),
        },
        "layout_tree": layout_tree(raw),
        "files_total": len(df),
        "files_by_task_role": {f"{k[0]}/{k[1]}": int(v) for k, v in df.groupby(["task", "role"]).size().items()},
        "other_files": df[df["role"] == "other"]["rel_path"].tolist(),
        "release_manifest": verify_release_manifest(cfg, df),
        "counts_vs_paper": counts,
        "unreadable_files": {
            "n": len(unreadable),
            "paths": unreadable["rel_path"].tolist()[:50],
            "errors": unreadable["read_error"].tolist()[:50],
        },
        "parse_failures": {"n": len(fails), "paths": fails["rel_path"].tolist()[:20]},
        "no_tumor_code_in_files": "no (project docs say nt)",
        "image_formats": {
            f"{k[0]}/{k[1]}/{k[2]}": int(v) for k, v in media.groupby(["task", "role", "pil_format"]).size().items()
        },
        "image_sizes": {
            f"{int(k[0])}x{int(k[1])}": int(v) for k, v in media.groupby(["width", "height"]).size().items()
        },
        "pil_modes": {f"{k[0]}/{k[1]}": int(v) for k, v in media.groupby(["role", "pil_mode"]).size().items()},
        "raw_dir_read_only_at_run_time": not os.access(
            raw, os.W_OK
        ),  # False on the first run, True after `make data` chmod
        "data_manifest_hash": manifest_hash(cfg),
        "gate": {
            "tolerance_pct": cfg["tolerance_pct"],
            "max_abs_pct_diff_cls": counts["max_abs_pct_diff"],
            "seg_total_pct_diff": counts["seg_total_pct_diff"],
        },
    }
    out = repo_path(cfg["paths"]["metrics_dir"]) / "p1_dataset_summary.json"
    write_metrics_json(
        out,
        run_id=RUN_ID,
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        artifacts=[str(cfg["paths"]["manifest_csv"]), str(cfg["paths"]["download_info"])],
    )
    print("wrote", out)
    tol = cfg["tolerance_pct"]
    non_plane = [
        abs(c["pct_diff"]) for c in counts["cells"] if not c["cell"].startswith("plane:") and c["pct_diff"] is not None
    ]
    if (
        max(non_plane) > tol
        or abs(counts["seg_total_pct_diff"]) > tol
        or len(fails)
        or len(unreadable)
        or counts["gate"]["class_counts"] != "match"
    ):
        print(
            "GATE: class/total/seg count difference > tolerance, parse failures or unreadable files -> STOP and ask",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
