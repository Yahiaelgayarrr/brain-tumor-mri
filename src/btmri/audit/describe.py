"""P1.2 summary statistics of the metadata table (run P1-AUD-003).
``python -m btmri.audit.describe`` -> reports/metrics/p1_metadata_describe.json

Why (rubric step 1, "shape / types / summary stats"): one place that states how big the table is, what each column's
type is, how many values are missing, and the distribution of every numeric column overall, per split and per
split x class (so class-dependent differences in e.g. file size or brain area are visible early).
"""
from __future__ import annotations

import argparse

import pandas as pd

from btmri.utils.metrics_io import load_config, repo_path, sha256_file, write_metrics_json

RUN_ID = "P1-AUD-003"
CATEGORICAL = ["split", "class_code", "plane_code", "pil_mode", "pil_format", "n_channels", "ext",
               "jpeg_subsampling", "jpeg_n_qtables"]


def describe_dict(sub: pd.DataFrame, cols: list[str]) -> dict:
    """{column: {count, mean, std, min, 25%, 50%, 75%, max}} for numeric columns."""
    d = sub[cols].astype("float64").describe().T
    return {c: {k: d.loc[c, k] for k in d.columns} for c in cols}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    pq = repo_path(cfg["metadata"]["parquet"])
    df = pd.read_parquet(pq)
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    metrics = {
        "shape": {"rows": len(df), "columns": df.shape[1]},
        "metadata_parquet_sha256": sha256_file(pq),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "nan_count_per_column": {c: int(df[c].isna().sum()) for c in df.columns},
        "numeric_columns": num,
        "describe_overall": describe_dict(df, num),
        "describe_by_split": {s: describe_dict(g, num) for s, g in df.groupby("split")},
        "describe_by_split_class": {f"{s}/{c}": describe_dict(g, num) for (s, c), g in df.groupby(["split", "class_code"])},
        "value_counts": {c: {str(k): int(v) for k, v in df[c].value_counts(dropna=False).items()} for c in CATEGORICAL},
        "jpeg_qt_hash_top10": {str(k): int(v) for k, v in df["jpeg_qt_hash"].value_counts().head(10).items()},
        "jpeg_qt_hash_n_distinct": int(df["jpeg_qt_hash"].nunique()),
        "brain_frac_below_0.20": int((df["brain_frac"] < 0.20).sum()),
        "rows_per_split_class": {f"{s}/{c}": int(n) for (s, c), n in df.groupby(["split", "class_code"]).size().items()},
    }
    out = repo_path(cfg["paths"]["metrics_dir"]) / "p1_metadata_describe.json"
    write_metrics_json(out, run_id=RUN_ID, phase=1, task="AUD", cfg=cfg, metrics=metrics, artifacts=[cfg["metadata"]["parquet"]])
    print("wrote", out)


if __name__ == "__main__":
    main()
