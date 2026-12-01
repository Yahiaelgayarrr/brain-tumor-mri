"""P1.7: why do the header probes call part of the official-test meningioma "no tumor"?
``python -m btmri.audit.probe_error_analysis --config configs/audit.yaml`` -> ``reports/metrics/p1_probe_error_analysis.json``.

Intuition: a header-only classifier learns "this JPEG setting means no-tumor". If a tumor image carries a setting that
in train appears only on no-tumor images, the probe is fooled. The check below uses ONLY ``metadata.parquet`` (file
properties, no pixels) and the already-saved ``p1_probe_test_audit.json`` (confusion matrices / per-class recall).
Nothing is fitted and no test image is scored: CLAUDE.md L5 (one official-test evaluation per configuration) stays intact.

Limit, stated in the JSON: the E2 audit saved aggregate counts, not per-image predictions. The set of the 115 errors can
therefore be compared with the set of 4:4:4 test-meningioma images by COUNT (they are equal, and all errors are meningioma),
not image by image. Getting the image-level overlap would need a second scoring of the official test, which L5 forbids
without asking.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P1-AUD-018"
TEST_AUDIT = "p1_probe_test_audit.json"
SUBSAMPLING = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0", -1: "grayscale (n/a)"}


def _sub(df: pd.DataFrame) -> pd.Series:
    """jpeg_subsampling as plain int with -1 for 'unknown' (grayscale JPEGs)."""
    return df["jpeg_subsampling"].fillna(-1).astype(int)


def subsampling_table(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Counts of images per chroma-subsampling label for each class_code."""
    out: dict[str, dict[str, int]] = {}
    for cls, g in df.groupby("class_code"):
        out[str(cls)] = {SUBSAMPLING[k]: int(v) for k, v in _sub(g).value_counts().sort_index().items()}
    return out


def binary_header_errors(audit: dict) -> list[dict]:
    """False-negative counts of the binary header probes (feature sets a, b) from the saved audit (no re-scoring)."""
    rows = []
    for r in audit["metrics"]["runs"]:
        if r["task"] != "binary" or r["feature_set"] not in ("a", "b"):
            continue
        (tn, fp), (fn, tp) = r["confusion_matrix"]["rows_true_cols_pred"]
        miss = {
            c: round((1 - r["per_source_class_recall"][c]) * r["per_source_class_n"][c])
            for c in r["per_source_class_n"]
        }
        rows.append(
            {
                "config": r["config"],
                "run_id": r["run_id"],
                "tumor_called_no_tumor": int(fn),
                "no_tumor_called_tumor": int(fp),
                "errors_per_source_class": miss,
            }
        )
    return rows


def run(cfg: dict) -> dict:
    """Compute the error analysis, write the JSON, return the metrics dict."""
    mdir = repo_path(cfg["paths"]["metrics_dir"])
    df = pd.read_parquet(repo_path(cfg["metadata"]["parquet"]))
    audit = json.loads((mdir / TEST_AUDIT).read_text())
    train, test = df[df.split == "train"], df[df.split == "test"]
    me_test = test[test.class_code == "me"]
    s444_test_me = me_test[_sub(me_test) == 0]
    errs = binary_header_errors(audit)
    n_err = sorted({e["tumor_called_no_tumor"] for e in errs})
    only_me = all(e["errors_per_source_class"].get(c, 0) == 0 for e in errs for c in ("gl", "pi", "no"))
    train_444 = train[_sub(train) == 0]
    metrics = {
        "question": "Which official-test meningioma images do the binary header probes call 'no tumor', and what do they have in common?",
        "train_subsampling_by_class": subsampling_table(train),
        "test_subsampling_by_class": subsampling_table(test),
        "train_images_with_444": {
            "n": int(len(train_444)),
            "classes": {str(k): int(v) for k, v in train_444.class_code.value_counts().items()},
        },
        "test_images_with_444": {
            "n": int((_sub(test) == 0).sum()),
            "classes": {str(k): int(v) for k, v in test[_sub(test) == 0].class_code.value_counts().items()},
        },
        "test_meningioma": {
            "n": int(len(me_test)),
            "with_444": int(len(s444_test_me)),
            "with_444_and_leaked_t1": int(s444_test_me["test_has_train_match_t1"].fillna(False).astype(bool).sum()),
            "with_444_pil_mode": {str(k): int(v) for k, v in s444_test_me.pil_mode.value_counts().items()},
            "with_444_jpeg_qt_chroma_mean": {
                str(k): int(v) for k, v in s444_test_me.jpeg_qt_chroma_mean.value_counts().items()
            },
        },
        "saved_probe_errors": errs,
        "tumor_called_no_tumor_counts_distinct": n_err,
        "all_errors_are_meningioma": bool(only_me),
        "count_match_444_vs_errors": bool(len(n_err) == 1 and n_err[0] == len(s444_test_me)),
        "no_tumor_444_share_train": {
            "n_444": int((train[train.class_code == "no"].pipe(_sub) == 0).sum()),
            "n": int((train.class_code == "no").sum()),
        },
        "verified": {
            "444_in_train_only_on_no_tumor": bool(set(train_444.class_code) <= {"no"}),
            "all_binary_header_errors_are_meningioma": bool(only_me),
            "n_444_test_meningioma_equals_n_errors": bool(len(n_err) == 1 and n_err[0] == len(s444_test_me)),
            "image_level_overlap_computed": False,
        },
        "limit": (
            "Per-image predictions were not saved by the E2 audit, so the image-level overlap between the errors and the 4:4:4 "
            "meningioma images is not computed; the statement is a count identity (115 errors, all meningioma; 115 meningioma "
            "with 4:4:4). A second scoring of the official test is forbidden by CLAUDE.md L5 without asking."
        ),
        "no_refit_no_new_test_evaluation": True,
    }
    write_metrics_json(
        mdir / "p1_probe_error_analysis.json",
        run_id=RUN_ID,
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        artifacts=[cfg["metadata"]["parquet"], f"reports/metrics/{TEST_AUDIT}"],
        split="official test (read-only analysis of saved audit)",
    )
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    m = run(load_config(ap.parse_args().config))
    print(
        json.dumps(m["verified"], indent=1),
        "test-me 4:4:4:",
        m["test_meningioma"]["with_444"],
        "errors:",
        m["tumor_called_no_tumor_counts_distinct"],
    )


if __name__ == "__main__":
    main()
