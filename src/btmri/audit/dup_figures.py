"""P1.3 duplicate-audit figures and the numbered pair list. ``python -m btmri.audit.dup_figures``
-> reports/figures/{p1_dup_threshold_sweep,p1_dup_nn_hist,p1_dup_pairs_boundary,p1_dup_pairs_reference}.png
   reports/metrics/p1_dup_boundary_pairs.json (run P1-AUD-008; verdict fields are left null for the Sub-Director)

Captions
- p1_dup_threshold_sweep.png: left, pair counts vs NCC threshold (log y) for train-train / test-test / train-test;
  right, % of test images with a train match and % of images in non-singleton clusters. Dashed lines 0.97/0.98/0.99.
- p1_dup_nn_hist.png: each image's nearest-neighbour NCC (share of images per bin, log y); left 0.5-1.0, right zoom 0.90-1.00. "test->train" = best match among TRAIN images only.
- p1_dup_pairs_boundary.png / p1_dup_pairs_reference.png: per pair, A | T(B) | |zA - zT(B)| | B original.
  Images are the 64x64 grayscale used for NCC, shown nearest-neighbour upscaled. The difference map uses
  z-scored images (zero mean, unit variance, the same normalisation as NCC) on a fixed 0-2 SD colour scale.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from btmri.audit.ncc import apply_np
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

C = {
    "train-train": "#0072B2",
    "test-test": "#E69F00",
    "train-test": "#D55E00",
    "nn_train": "#0072B2",
    "nn_test": "#E69F00",
    "nn_tt": "#D55E00",
    "cluster": "#009E73",
}
GUIDES = (0.97, 0.98, 0.99)


def select(pairs: pd.DataFrame, lo: float, hi: float, n: int, seed: int, stratify: bool) -> pd.DataFrame:
    """n pairs with lo <= ncc < hi. If stratify: cross-class pairs first, then train-test pairs, up to n//2 in total,
    the rest random; all sampling uses the seed. Result sorted by NCC descending."""
    band = pairs[(pairs["ncc"] >= lo) & (pairs["ncc"] < hi)]
    if not stratify:
        return band.sample(min(n, len(band)), random_state=seed).sort_values("ncc", ascending=False)
    k = n // 2
    cross = band[band["cross_class"]]
    first = cross.sample(min(len(cross), k), random_state=seed)
    tt = band[(band["pair_type"] == "train-test") & ~band.index.isin(first.index)]
    first = pd.concat([first, tt.sample(min(len(tt), k - len(first)), random_state=seed)])
    rest = band[~band.index.isin(first.index)]
    fill = rest.sample(min(len(rest), n - len(first)), random_state=seed)
    return pd.concat([first, fill]).sort_values("ncc", ascending=False)


def _z(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)


def pair_sheet(
    rows: list[dict], small: np.ndarray, meta: pd.DataFrame, raw, title: str, out, per_row: int = 2, width: float = 18.0
) -> None:
    """Draw numbered pairs, ``per_row`` per figure row (4 tiles each: A, T(B), |difference|, B original)."""
    nrows = int(np.ceil(len(rows) / per_row))
    fig = plt.figure(figsize=(width, 2.95 * nrows + 0.6), dpi=150)
    outer = fig.add_gridspec(
        nrows, per_row, hspace=0.30, wspace=0.07, top=1 - 0.5 / (2.95 * nrows + 0.6), bottom=0.01, left=0.01, right=0.99
    )
    for k, r in enumerate(rows):
        inner = outer[k // per_row, k % per_row].subgridspec(2, 4, height_ratios=[0.95, 2], wspace=0.04, hspace=0.05)
        ia, ib = r["idx_a"], r["idx_b"]
        a, b = small[ia], small[ib]
        tb = apply_np(b, r["transform"])
        diff = np.abs(_z(a) - _z(tb))
        with Image.open(raw / meta["rel_path"].iat[ib]) as im:
            orig = im.convert("L")
        cap = ax = fig.add_subplot(inner[0, :])
        cap.axis("off")
        sh = lambda i: meta["basename"].iat[i].replace("brisc2025_", "").replace("_t1.jpg", "")  # noqa: E731
        flags = ("  CROSS-CLASS" if r["cross_class"] else "") + ("  cross-plane" if r["cross_plane"] else "")
        cap.text(
            0,
            1.0,
            f"{r['label']}   NCC {r['ncc']:.4f}   T(B) = {r['transform']}   [{r['pair_type']}]{flags}",
            fontsize=8.5,
            fontweight="bold",
            va="top",
        )
        cap.text(0, 0.62, f"A {sh(ia)}   |   B {sh(ib)}", fontsize=7.2, va="top")
        cap.text(
            0,
            0.28,
            f"A: {r['class_a']}/{r['plane_a']}/{r['split_a']}   B: {r['class_b']}/{r['plane_b']}/{r['split_b']}   B size {meta['width'].iat[ib]}x{meta['height'].iat[ib]}",
            fontsize=7.2,
            va="top",
        )
        for c, (img, ttl, kw) in enumerate(
            [
                (a, "A", {}),
                (tb, "T(B)", {}),
                (diff, "|zA - zT(B)|", {"cmap": "magma", "vmin": 0, "vmax": 2}),
                (np.asarray(orig), "B original", {}),
            ]
        ):
            ax = fig.add_subplot(inner[1, c])
            ax.imshow(img, cmap=kw.pop("cmap", "gray"), interpolation="nearest", **kw)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(ttl, fontsize=7, pad=2)
    fig.suptitle(title, fontsize=13, y=0.995)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def sweep_figure(near: dict, out) -> None:
    sw = near["sweep"]
    t = [r["threshold"] for r in sw]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6))
    for k in ("train-train", "test-test", "train-test"):
        a1.plot(t, [r["pairs"][k] for r in sw], "o-", color=C[k], label=k)
    a1.set_yscale("log")
    a1.set_xlabel("NCC threshold (max over 8 dihedral transforms)")
    a1.set_ylabel("number of image pairs with NCC ≥ threshold (log scale)")
    a1.set_title("Pairs vs threshold: the curve is flat from 0.97 to 0.995")
    a2.plot(
        t,
        [r["test_with_train_match"]["pct"] for r in sw],
        "o-",
        color=C["train-test"],
        label="% of test images with ≥1 train match",
    )
    a2.plot(
        t,
        [r["clusters"]["train_images_in_non_singleton"]["pct"] for r in sw],
        "s-",
        color=C["train-train"],
        label="% of train images in a non-singleton cluster",
    )
    a2.plot(
        t,
        [r["clusters"]["test_images_in_non_singleton"]["pct"] for r in sw],
        "^-",
        color=C["cluster"],
        label="% of test images in a non-singleton cluster",
    )
    a2.set_xlabel("NCC threshold (max over 8 dihedral transforms)")
    a2.set_ylabel("% of images")
    a2.set_ylim(0, 100)
    a2.set_title("Share of images affected vs threshold")
    for ax in (a1, a2):
        for g in GUIDES:
            ax.axvline(g, color="grey", ls="--", lw=1)
        ax.grid(alpha=0.3)
    for g in GUIDES:
        a1.text(g, a1.get_ylim()[1], f" {g}", fontsize=8, color="grey", va="top")
    a1.legend()
    a2.legend(loc="center left")
    fig.suptitle(
        "BRISC 2025 duplicate audit: threshold sweep (provisional threshold 0.98, final choice pending visual review)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def nn_figure(nn: pd.DataFrame, out) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6))
    series = [
        ("train: nearest of any other image", nn.loc[nn["split"] == "train", "nn_ncc_any"], C["nn_train"], "-"),
        ("test: nearest of any other image", nn.loc[nn["split"] == "test", "nn_ncc_any"], C["nn_test"], "-"),
        ("test → nearest TRAIN image", nn.loc[nn["split"] == "test", "nn_ncc_train"], C["nn_tt"], "--"),
    ]
    for ax, (lo, hi, nb, log) in zip((a1, a2), ((0.5, 1.0005, 100, True), (0.90, 1.0005, 100, True))):
        for lab, s, col, ls in series:
            ax.hist(
                s.clip(upper=hi - 1e-9),
                bins=np.linspace(lo, hi, nb + 1),
                weights=np.full(len(s), 1 / len(s)),
                histtype="step",
                lw=2,
                color=col,
                ls=ls,
                label=lab,
            )
        for g in GUIDES:
            ax.axvline(g, color="grey", ls=":", lw=1.2)
        ax.set_xlabel("nearest-neighbour NCC")
        ax.set_ylabel("share of images per bin" + (" (log scale)" if log else ""))
        if log:
            ax.set_yscale("log")
            ax.set_ylim(bottom=1e-4)
        ax.grid(alpha=0.3)
    a1.set_title("Nearest-neighbour NCC, full range (bin width 0.005)")
    a2.set_title("Zoom 0.90–1.00 (bin width 0.001)")
    a1.legend(loc="upper left", fontsize=9)
    fig.suptitle("BRISC 2025: how close is each image's nearest neighbour? (dotted: 0.97 / 0.98 / 0.99)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def apply_verdicts(rows: list[dict], vcfg: dict) -> dict:
    """Fill ``verdict`` from the config rules (label ranges like '#1-#16' or 'R5-R8'); returns a summary by verdict."""

    def expand(spec: str) -> list[str]:
        a, b = spec.split("-")
        pre = a[0] if a[0] in "#R" else ""
        return [f"{pre}{k}" for k in range(int(a.lstrip("#R")), int(b.lstrip("#R")) + 1)]

    rule = {lab: r["verdict"] for r in vcfg["rules"] for lab in expand(r["labels"])}
    summary: dict = {}
    for r in rows:
        r["verdict"] = rule.get(r["label"])
        r["reviewer"], r["review_date"] = vcfg["reviewer"], vcfg["date"]
        summary.setdefault(r["verdict"], []).append(r["label"])
    return summary


def caption_check(rows: list[dict], meta: pd.DataFrame) -> dict:
    """Every caption field (basename, split, class, plane) must equal metadata.parquet for the pair's two images."""
    bad = []
    for r in rows:
        for side, idx in (("a", r["idx_a"]), ("b", r["idx_b"])):
            m = meta.iloc[idx]
            got = (r[f"basename_{side}"], r[f"split_{side}"], r[f"class_{side}"], r[f"plane_{side}"])
            want = (m["basename"], m["split"], m["class_code"], m["plane_code"])
            if got != want:
                bad.append({"label": r["label"], "side": side, "caption": got, "metadata": want})
    return {"n_pairs_checked": len(rows), "n_mismatches": len(bad), "mismatches": bad}


def rows_from(df: pd.DataFrame, prefix: str, start: int, band: str) -> list[dict]:
    out = []
    for k, r in enumerate(df.to_dict("records"), start):
        out.append({**r, "label": f"{prefix}{k}", "band": band})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    cfg = load_config(ap.parse_args().config)
    d = cfg["duplicates"]
    pd_dir = repo_path(cfg["paths"]["processed_dir"])
    meta = pd.read_parquet(repo_path(cfg["metadata"]["parquet"]))
    pairs = pd.read_parquet(pd_dir / "dup_pairs_t1.parquet")
    nn = pd.read_parquet(pd_dir / "dup_nn_t1.parquet")
    small = np.load(pd_dir / "dup_gray64_t1.npy")
    near = json.loads((repo_path(cfg["paths"]["metrics_dir"]) / "p1_duplicates_near.json").read_text())["metrics"]
    raw, figs = repo_path(cfg["paths"]["raw_dir"]), repo_path("reports/figures")
    figs.mkdir(parents=True, exist_ok=True)
    sweep_figure(near, figs / "p1_dup_threshold_sweep.png")
    nn_figure(nn, figs / "p1_dup_nn_hist.png")

    brows, k = [], 1
    for lo, hi in d["grid_bands"]:
        sel = select(pairs, lo, hi, d["grid_pairs_per_band"], d["seed"], True)
        brows += rows_from(sel, "#", k, f"[{lo},{hi})")
        k += len(sel)
    rrows, k = [], 1
    for lo, hi in d["reference_bands"]:
        sel = select(pairs, lo, hi, d["reference_pairs_per_band"], d["seed"], False)
        rrows += rows_from(sel, "R", k, f"[{lo},{min(hi, 1.0)}]")
        k += len(sel)
    pair_sheet(
        brows,
        small,
        meta,
        raw,
        "BRISC 2025 duplicate audit: boundary pairs NCC 0.96–0.99 (#1–#24; cross-class and train-test pairs sampled first)",
        figs / "p1_dup_pairs_boundary.png",
    )
    pair_sheet(
        rrows,
        small,
        meta,
        raw,
        "BRISC 2025 duplicate audit: reference pairs (R1–R4: NCC ≥ 0.995 'certainly same'; R5–R8: NCC 0.93–0.95)",
        figs / "p1_dup_pairs_reference.png",
    )

    keep = [
        "label",
        "band",
        "idx_a",
        "idx_b",
        "basename_a",
        "basename_b",
        "ncc",
        "transform",
        "pair_type",
        "cross_class",
        "cross_plane",
        "class_a",
        "class_b",
        "plane_a",
        "plane_b",
        "split_a",
        "split_b",
        "sha_equal",
        "pixel_equal",
        "same_size",
        "same_mode",
        "same_qt_hash",
    ]
    vs = apply_verdicts(brows + rrows, d["verdicts"])
    cc = caption_check(brows + rrows, meta)
    assert cc["n_mismatches"] == 0, cc

    def pack(rows):
        return [
            {
                **{c: r[c] for c in keep},
                "verdict": r["verdict"],
                "reviewer": r["reviewer"],
                "review_date": r["review_date"],
            }
            for r in rows
        ]

    metrics = {
        "boundary": pack(brows),
        "reference": pack(rrows),
        "selection": "seed 42; cross-class pairs first, then train-test pairs, up to half of each band, rest random",
        "verdict_note": "verdicts recorded from the Sub-Director's visual review of the two sheets (rules in configs/audit.yaml); the Builder did not judge",
        "verdict_summary": {v: {"n": len(labs), "labels": labs} for v, labs in vs.items()},
        "caption_consistency_check": cc,
    }
    write_metrics_json(
        repo_path(cfg["paths"]["metrics_dir"]) / "p1_dup_boundary_pairs.json",
        run_id="P1-AUD-008",
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=metrics,
        artifacts=[
            f"reports/figures/{n}.png"
            for n in ("p1_dup_threshold_sweep", "p1_dup_nn_hist", "p1_dup_pairs_boundary", "p1_dup_pairs_reference")
        ],
    )
    print("figures and boundary pair list written:", len(brows), "boundary,", len(rrows), "reference")


if __name__ == "__main__":
    main()
