"""P4.4 pre-flight: everything that must hold BEFORE the first ``--final`` segmentation run. No test pixel or prediction is read.

``python -m btmri.eval.seg_preflight``

a. code committed (``git_dirty`` false) and the model files fingerprinted;
b. rehearsal through the exact evaluation code path on fold-0 val (with the counterfactual): it must reproduce
   ``p4_postprocess.json`` exactly;
c. row counts of the four test lists, from the list files / metadata only, and presence of the files each row needs
   (existence is checked, nothing is opened), so a ``--final`` run cannot die half-way on a missing file;
d. size-risk check on dev only: share of tumor masks smaller than the min_area candidates;
e. the report and figure code run end to end on copies of the val rehearsal outputs, in a temporary folder, so no code has to
   change after test access.

Writes ``reports/metrics/p4_preflight.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from btmri.data.datasets import MASK_THRESHOLD, load_folds
from btmri.eval import seg_final, seg_final_figures
from btmri.eval.seg_runner import run_seg_eval
from btmri.utils.metrics_io import repo_path, write_metrics_json
from btmri.utils.paths import METRICS, MODELS, REPORTS
from btmri.utils.run_meta import git_state

RUN = seg_final.RUN
TAG = "rehearsal"
EXPECTED_MIN_AREA = 42
EXPECTED_COUNTS = {"internal_test": (779, 200), "official": (860, 140), "clean_t1": (290, 134), "clean_t2": (189, 105)}
SMALL_AREAS = (13, 27, 42)
COMPARE = (
    "mean_dice",
    "median_dice",
    "mean_iou",
    "n_tumor",
    "n_fp",
    "n_no_tumor",
    "n_tumor_empty",
    "mean_false_area_px_all",
)


def rehearsal_values(metrics: dict, row: str) -> dict:
    """The run's numbers under the names p4_postprocess.json uses."""
    t, h = metrics[row]["tumor"]["overall"], metrics[row]["no_tumor"]["overall"]
    return {
        "mean_dice": t["dice"]["mean"],
        "median_dice": t["dice"]["median"],
        "mean_iou": t["iou"]["mean"],
        "n_tumor": t["n"],
        "n_fp": h["n_fp"],
        "n_no_tumor": h["n"],
        "n_tumor_empty": t["n_empty_prediction"],
        "mean_false_area_px_all": h["mean_false_area_px_all"],
    }


def rehearse() -> dict:
    path, metrics = run_seg_eval(RUN, "val", counterfactual=True, tag=TAG)
    rec = json.loads(path.read_text())
    ref = json.loads((METRICS / "p4_postprocess.json").read_text())["metrics"]
    if rec["metrics"]["min_area"] != EXPECTED_MIN_AREA:
        raise RuntimeError(f"STOP: min_area in use is {rec['metrics']['min_area']}, expected {EXPECTED_MIN_AREA}")
    out = {"json": seg_final.rel(path), "git_dirty": rec["git_dirty"], "min_area": rec["metrics"]["min_area"]}
    for row, key in (("post_processed", "at_chosen"), ("raw", "at_min_area_0")):
        got, want = rehearsal_values(rec["metrics"], row), {k: ref[key][k] for k in COMPARE}
        diff = {k: (got[k], want[k]) for k in COMPARE if got[k] != want[k]}
        if diff:
            raise RuntimeError(f"STOP: rehearsal does not reproduce p4_postprocess.json {key}: {diff}")
        out[key] = got
    out["reproduced_exactly"] = True
    return out


def list_rows() -> dict[str, pd.DataFrame]:
    """basename + class_code of the four test sets, from the list files and metadata only."""
    proc = repo_path("data/processed")
    meta = pd.read_parquet(proc / "metadata.parquet", columns=["basename", "class_code", "split"])
    excluded = set(pd.read_csv(proc / "exclusions.csv")["basename"])
    out = {"official": meta.loc[meta["split"] == "test", ["basename", "class_code"]]}  # as released, exclusions kept
    for name, file in (
        ("internal_test", "internal_test.csv"),
        ("clean_t1", "clean_test_t1.csv"),
        ("clean_t2", "clean_test_t2.csv"),
    ):
        d = pd.read_csv(proc / file, usecols=["basename", "class_code"])
        out[name] = d[~d["basename"].isin(excluded)]
    return out


def count_check(rows: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for name, (n_tumor, n_healthy) in EXPECTED_COUNTS.items():
        got = (int((rows[name]["class_code"] != "no").sum()), int((rows[name]["class_code"] == "no").sum()))
        if got != (n_tumor, n_healthy):
            raise RuntimeError(f"STOP: {name} lists {got} tumor / no-tumor, expected {(n_tumor, n_healthy)}")
        out[name] = {"n_tumor": got[0], "n_no_tumor": got[1]}
    return out


def readiness(rows: dict[str, pd.DataFrame]) -> dict:
    """Every file and metadata field a run needs exists (paths are tested, no file is opened)."""
    meta = pd.read_parquet(repo_path("data/processed/metadata.parquet")).set_index("basename")
    raw = repo_path(yaml.safe_load(repo_path("configs/preprocess.yaml").read_text())["paths"]["raw_dir"])
    out = {}
    for name, d in rows.items():
        m = meta.loc[d["basename"]]
        cluster = "split_group" if name == "internal_test" else "split_group_all"
        need = ["class_code", "plane_code", "orig_crop_side_px", "processed_z_path", "zeroed_px_frac", cluster]
        if m[need].isna().any().any():
            raise RuntimeError(f"STOP: {name} has missing metadata in {need}")
        files = [repo_path(p) for p in m["processed_z_path"]]
        files += [repo_path(p) for p in m.loc[m["class_code"] != "no", "mask_path"]]
        if name == "internal_test":  # the counterfactual renders from the raw files
            need_cf = [
                "rel_path",
                "crop_x0",
                "crop_y0",
                "crop_x1",
                "crop_y1",
                "pad_top",
                "pad_bottom",
                "pad_left",
                "pad_right",
            ]
            if m[need_cf].isna().any().any():
                raise RuntimeError("STOP: missing crop metadata for the counterfactual")
            files += [raw / p for p in m["rel_path"]]
        missing = [str(f) for f in files if not Path(f).is_file()]
        if missing:
            raise RuntimeError(f"STOP: {name}: {len(missing)} files missing, e.g. {missing[0]}")
        out[name] = {"n_files_present": len(files)}
    return out


def small_mask_share(areas: np.ndarray) -> dict:
    a = np.asarray(areas)
    return {
        "n_tumor_masks": int(len(a)),
        "min_area_px": int(a.min()),
        **{f"below_{t}px": {"n": int((a < t).sum()), "share": float((a < t).mean())} for t in SMALL_AREAS},
    }


def dev_small_mask_share() -> dict:
    """Dev only (fold-0 train and val): how many true tumors are smaller than the filter, so a correct mask could be deleted."""
    folds = load_folds()
    meta = pd.read_parquet(repo_path("data/processed/metadata.parquet"), columns=["basename", "mask_path"]).set_index(
        "basename"
    )
    tumor = folds[folds["class_code"] != "no"]
    out = {"definition": "processed 256x256 mask area (pixels > 127), dev tumor images only"}
    for name, sub in (("fold0_train", tumor[tumor["fold"] != 0]), ("fold0_val", tumor[tumor["fold"] == 0])):
        areas = [
            int((cv2.imread(str(repo_path(meta.at[n, "mask_path"])), cv2.IMREAD_GRAYSCALE) > MASK_THRESHOLD).sum())
            for n in sub["basename"]
        ]
        out[name] = small_mask_share(np.array(areas))
    return out


def rehearse_reports(cfg: dict, hashes: dict, dev_share: dict) -> dict:
    """Run the whole report + figure code on the val rehearsal outputs, copied under the four set names in a temporary folder."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = seg_final.Paths(
            metrics=Path(tmp) / "metrics", predictions=Path(tmp) / "pred", models=MODELS, figures=Path(tmp) / "fig"
        )
        for d in (paths.metrics, paths.predictions, paths.figures):
            d.mkdir()
        rec = json.loads((METRICS / f"{RUN}_val_{TAG}_seg.json").read_text())
        df = pd.read_parquet(REPORTS / "predictions" / f"{RUN}_val_{TAG}_seg.parquet")
        masks = REPORTS / "predictions" / f"{RUN}_val_{TAG}_seg_masks.npz"
        for split in seg_final.SETS:
            copy, table = json.loads(json.dumps(rec)), df.copy()
            copy["metrics"]["split_label"] = f"REHEARSAL on fold-0 val ({split} code path)"
            if split == "official":
                table["is_excluded"] = [i % 97 == 0 for i in range(len(table))]  # invented flags: code path only
            if split != "internal_test":
                copy["metrics"].pop("counterfactual")
                table = table.drop(columns=[c for c in table.columns if c.startswith("cf_")])
            (paths.metrics / f"{RUN}_{split}_seg.json").write_text(json.dumps(copy))
            table.to_parquet(paths.predictions / f"{RUN}_{split}_seg.parquet", index=False)
            shutil.copy(masks, paths.predictions / f"{RUN}_{split}_seg_masks.npz")
        total = seg_final.build(paths, cfg, hashes, dev_share, force_partner=True)
        figures = seg_final_figures.make_figures(paths)
        written = sorted(p.name for p in paths.metrics.iterdir())
        n_lines = len((paths.metrics / seg_final.TABLE_NAME).read_text().splitlines())
        assert set(total["sets"]) == set(seg_final.SETS)
        return {
            "ok": True,
            "files_written": written,
            "figures": [Path(f).name for f in figures],
            "table_lines": n_lines,
            "note": "same code and 1,000 resamples as the real report; outputs discarded",
        }


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    git_hash, dirty = git_state()
    if dirty:
        raise SystemExit("STOP: commit the code first, so every --final JSON carries git_dirty = false")
    hashes = seg_final.model_hashes()
    cfg = yaml.safe_load((MODELS / RUN / "config.yaml").read_text())
    rehearsal = rehearse()
    print("rehearsal reproduces val:", rehearsal["at_chosen"], "| min_area 0:", rehearsal["at_min_area_0"])
    rows = list_rows()
    counts, ready = count_check(rows), readiness(rows)
    print("list counts:", counts)
    share = dev_small_mask_share()
    print("dev small-mask share:", share)
    reports = rehearse_reports(cfg, hashes, share)
    print("report/figure rehearsal:", reports["figures"], reports["table_lines"], "table lines")
    write_metrics_json(
        METRICS / seg_final.PREFLIGHT,
        run_id="P4-REP-008",
        phase=4,
        task="REP",
        cfg=cfg,
        split="dev fold 0 validation",
        metrics={
            "model_run_id": RUN,
            "model_sha256": hashes,
            "code_commit": git_hash,
            "rehearsal": rehearsal,
            "test_list_counts": counts,
            "files_present": ready,
            "dev_small_mask_share": share,
            "report_code_rehearsal": reports,
        },
        artifacts=[f"reports/metrics/{seg_final.PREFLIGHT}", rehearsal["json"]],
    )
    print("pre-flight passed ->", f"reports/metrics/{seg_final.PREFLIGHT}")


if __name__ == "__main__":
    main()
