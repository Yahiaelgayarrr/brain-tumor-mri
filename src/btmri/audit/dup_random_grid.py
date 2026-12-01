"""D-018 item 8: an UNSELECTED sample of leaked test images. ``python -m btmri.audit.dup_random_grid``
-> reports/figures/p1_dup_pairs_random.png and reports/metrics/p1_dup_pairs_random.json (run P1-AUD-010)

Why: the boundary and reference sheets were chosen by hand to inform the threshold; they cannot show how a typical leaked pair
looks. Here 24 test images are drawn uniformly at random (seed 42, no stratification) from the test images whose nearest TRAIN
image has NCC >= 0.98 (566 of 1,000), each shown with that best train match.

Per pair: test image as stored | train image as stored (NOT transformed, so mirroring is visible) | |z(test) - z(T(train))|,
the difference after aligning the train image with the recorded transform (z = zero mean, unit variance, the NCC
normalisation; fixed 0-2 SD scale, near-black = identical content, 64x64 base images).
Also saved: for ALL leaked test images, the cause of their best train match (same categories as p1_dup_causes.json, applied
per image), overall and per class.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from btmri.audit.dup_figures import _z, caption_check
from btmri.audit.ncc import apply_np
from btmri.data.labels import CLASS_CODES
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

RUN_ID = "P1-AUD-010"
CAUSES = (
    "exact_byte_copy",
    "pixel_identical_reencode",
    "mirrored_or_rotated_copy",
    "same_pixels_different_file_properties",
    "near_identical_identity_transform",
)


def best_matches(meta: pd.DataFrame, nn: pd.DataFrame, pairs: pd.DataFrame, t: float) -> pd.DataFrame:
    """One row per LEAKED test image (nearest train NCC >= t) with its best train match and the match's cause category."""
    test = meta.index[(meta["split"] == "test") & (meta["test_has_train_match_t1"] == True)]  # noqa: E712
    pos = {b: i for i, b in enumerate(meta["basename"])}
    rows = []
    for i in test:
        j = pos[nn["nn_basename_train"].iat[i]]
        rows.append(
            {
                "idx_test": int(i),
                "idx_train": j,
                "ncc": float(nn["nn_ncc_train"].iat[i]),
                "transform": nn["nn_transform_train"].iat[i],
            }
        )
    df = pd.DataFrame(rows)
    key = pairs.assign(lo=pairs[["idx_a", "idx_b"]].min(axis=1), hi=pairs[["idx_a", "idx_b"]].max(axis=1)).set_index(
        ["lo", "hi"]
    )
    lo, hi = df[["idx_test", "idx_train"]].min(axis=1), df[["idx_test", "idx_train"]].max(axis=1)
    info = key.loc[
        list(zip(lo, hi)), ["sha_equal", "pixel_equal", "same_size", "same_mode", "same_qt_hash"]
    ].reset_index(drop=True)
    df = pd.concat([df, info], axis=1)
    meta_differs = ~(df["same_size"] & df["same_mode"] & df["same_qt_hash"])
    cause = np.select(
        [df["sha_equal"], df["pixel_equal"], df["transform"] != "id", (df["ncc"] >= 0.995) & meta_differs],
        [CAUSES[0], CAUSES[1], CAUSES[2], CAUSES[3]],
        CAUSES[4],
    )
    return df.assign(cause=cause)


def sheet(rows: list[dict], small: np.ndarray, meta: pd.DataFrame, raw, out, per_row: int = 2) -> None:
    nrows = int(np.ceil(len(rows) / per_row))
    h = 3.15 * nrows + 0.7
    fig = plt.figure(figsize=(18, h), dpi=150)
    outer = fig.add_gridspec(
        nrows, per_row, hspace=0.28, wspace=0.07, top=1 - 0.55 / h, bottom=0.01, left=0.01, right=0.99
    )
    short = lambda i: meta["basename"].iat[i].replace("brisc2025_", "").replace("_t1.jpg", "")  # noqa: E731

    def desc(i):
        return f"{meta['class_code'].iat[i]}/{meta['plane_code'].iat[i]}, {meta['width'].iat[i]}x{meta['height'].iat[i]}, {meta['pil_mode'].iat[i]}"

    for k, r in enumerate(rows):
        inner = outer[k // per_row, k % per_row].subgridspec(2, 3, height_ratios=[0.95, 2], wspace=0.05, hspace=0.05)
        a, b = r["idx_test"], r["idx_train"]
        diff = np.abs(_z(small[a]) - _z(apply_np(small[b], r["transform"])))
        cap = fig.add_subplot(inner[0, :])
        cap.axis("off")
        cap.text(
            0,
            1.0,
            f"#{k + 1}   NCC {r['ncc']:.4f}   T(train) = {r['transform']}   cause: {r['cause'].replace('_', ' ')}",
            fontsize=8.5,
            fontweight="bold",
            va="top",
        )
        cap.text(0, 0.62, f"test {short(a)} ({desc(a)})", fontsize=7.2, va="top")
        cap.text(0, 0.28, f"train {short(b)} ({desc(b)})", fontsize=7.2, va="top")
        for c, (img, ttl, kw) in enumerate(
            [
                (None, "test image (as stored)", {}),
                (None, "best train match (as stored, untransformed)", {}),
                (diff, "|z(test) - z(T(train))|", {"cmap": "magma", "vmin": 0, "vmax": 2, "interpolation": "nearest"}),
            ]
        ):
            ax = fig.add_subplot(inner[1, c])
            if img is None:
                with Image.open(raw / meta["rel_path"].iat[a if c == 0 else b]) as im:
                    ax.imshow(np.asarray(im.convert("L")), cmap="gray")
            else:
                ax.imshow(img, **kw)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(ttl, fontsize=7, pad=2)
    fig.suptitle(
        "Random sample (seed 42) of the 566 leaked test images: each test image with its best train match (NCC ≥ 0.98)",
        fontsize=13,
        y=0.995,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    d = cfg["duplicates"]
    pdir = repo_path(cfg["paths"]["processed_dir"])
    meta = pd.read_parquet(repo_path(cfg["metadata"]["parquet"]))
    nn, pairs = pd.read_parquet(pdir / "dup_nn_t1.parquet"), pd.read_parquet(pdir / "dup_pairs_t1.parquet")
    small = np.load(pdir / "dup_gray64_t1.npy")
    leaked = best_matches(meta, nn, pairs, d["locked_threshold"])
    n_leaked = len(leaked)
    assert n_leaked == int(((meta["split"] == "test") & (meta["test_has_train_match_t1"] == True)).sum()) == 566, (  # noqa: E712  # element-wise pandas comparison
        n_leaked
    )
    rng = np.random.default_rng(d["seed"])
    pick = leaked.iloc[np.sort(rng.choice(n_leaked, size=24, replace=False))].reset_index(drop=True)
    assert pick["idx_test"].is_unique and set(pick["idx_test"]) <= set(leaked["idx_test"])
    rows = pick.to_dict("records")
    sheet(rows, small, meta, repo_path(cfg["paths"]["raw_dir"]), repo_path("reports/figures/p1_dup_pairs_random.png"))

    cls = meta["class_code"].to_numpy()
    items = [
        {
            "number": k,
            "basename_test": meta["basename"].iat[r["idx_test"]],
            "basename_train": meta["basename"].iat[r["idx_train"]],
            "ncc": r["ncc"],
            "transform": r["transform"],
            "cause": r["cause"],
            "class_test": cls[r["idx_test"]],
            "class_train": cls[r["idx_train"]],
            "plane_test": meta["plane_code"].iat[r["idx_test"]],
            "plane_train": meta["plane_code"].iat[r["idx_train"]],
            "mode_test": meta["pil_mode"].iat[r["idx_test"]],
            "mode_train": meta["pil_mode"].iat[r["idx_train"]],
        }
        for k, r in enumerate(rows, 1)
    ]
    cd = lambda s: {c: int((s == c).sum()) for c in CLASS_CODES}  # noqa: E731
    all_cls, smp_cls = cd(pd.Series(cls[leaked["idx_test"]])), cd(pd.Series(cls[pick["idx_test"]]))
    split_cause = lambda df: {c: int((df["cause"] == c).sum()) for c in CAUSES}  # noqa: E731
    cap_rows = [
        {
            "label": f"#{k}",
            "idx_a": r["idx_test"],
            "idx_b": r["idx_train"],
            **{
                f"{f}_{s}": meta[g].iat[r[ix]]
                for s, ix in (("a", "idx_test"), ("b", "idx_train"))
                for f, g in (
                    ("basename", "basename"),
                    ("split", "split"),
                    ("class", "class_code"),
                    ("plane", "plane_code"),
                )
            },
        }
        for k, r in enumerate(rows, 1)
    ]
    metrics = {
        "sampling": "24 test images drawn uniformly without replacement (numpy default_rng(42)) from the 566 test images whose nearest TRAIN image has NCC >= 0.98; no stratification",
        "n_population": n_leaked,
        "n_sample": len(items),
        "pairs": items,
        "class_distribution": {
            "population_566": all_cls,
            "sample_24": smp_cls,
            "population_pct": {c: 100 * v / n_leaked for c, v in all_cls.items()},
            "sample_pct": {c: 100 * v / len(items) for c, v in smp_cls.items()},
        },
        "transform_distribution": {
            "population_566": leaked["transform"].value_counts().to_dict(),
            "sample_24": pick["transform"].value_counts().to_dict(),
        },
        "leaked_test_images_cause_of_best_train_match": {
            "note": "image level: the cause of each leaked test image's best train match (same categories as p1_dup_causes.json, applied per image)",
            "all_566": split_cause(leaked),
            "per_class": {c: split_cause(leaked[cls[leaked["idx_test"]] == c]) for c in CLASS_CODES},
        },
        "caption_check": caption_check(cap_rows, meta),
    }
    assert metrics["caption_check"]["n_mismatches"] == 0
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p1_dup_pairs_random.json",
        run_id=RUN_ID,
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        artifacts=["reports/figures/p1_dup_pairs_random.png"],
    )
    print("sample class distribution", smp_cls, "vs population", all_cls)
    print("cause split (566):", metrics["leaked_test_images_cause_of_best_train_match"]["all_566"])


if __name__ == "__main__":
    main()
