"""P1.5 step 2-3: class / plane balance and pixel balance (rubric Step 6, "Check class %").

``python -m btmri.audit.balance`` writes
  reports/metrics/p1_class_balance.json  (run P1-AUD-015)
  reports/metrics/p1_pixel_balance.json  (run P1-AUD-016) + reports/figures/p1_pixel_balance.png

Why: the rubric asks "is the data imbalanced?" with a 70/30 rule (imbalanced iff the majority share is > 70%). For images we
apply it to four views (4-class, binary tumor/no-tumor, plane, class x plane) and, because a tumor is a few % of every slice,
also to PIXELS (D-012 framing). This is description only: nothing is fitted, test images are only counted (L1).
Handling lives elsewhere: D-008 (images), D-011 (binary threshold), D-013 (Dice + BCE for pixels).
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from btmri.audit.outliers import CLASS_COLORS, CLASSES, TUMOR_CLASSES
from btmri.utils.metrics_io import load_config, repo_path, write_metrics_json

CLASS_RUN_ID, PIXEL_RUN_ID = "P1-AUD-015", "P1-AUD-016"
MAJORITY_LIMIT = 0.70  # rubric: imbalanced iff majority share > 70%
PLANES = ("ax", "co", "sa")
SPLITS = ("train", "test")
FG_COLOR, BG_COLOR = "#000000", "#BBBBBB"  # foreground/background are not classes: neutral, not from the class map


# ----------------------------------------------------------------------------------------------- pure helpers (unit-tested)
def imbalance_verdict(counts, limit: float = MAJORITY_LIMIT) -> dict:
    """Rubric 70/30 rule on a list of counts: imbalanced iff the largest share is strictly > ``limit``.

    Also returns the shares (fractions summing to 1), the imbalance ratio max/min (inf if a count is 0) and the verdict string.
    """
    c = np.asarray(counts, float)
    assert c.ndim == 1 and c.size >= 2 and (c >= 0).all() and c.sum() > 0, (
        "need >= 2 non-negative counts with a positive total"
    )
    shares = c / c.sum()
    ratio = float(c.max() / c.min()) if c.min() > 0 else float("inf")
    return {
        "shares": shares.tolist(),
        "max_share": float(shares.max()),
        "min_share": float(shares.min()),
        "imbalance_ratio_max_over_min": ratio,
        "verdict": "imbalanced" if shares.max() > limit else "balanced",
    }


def pooled_pixel_share(fg_pixels, total_pixels) -> dict:
    """Pooled foreground/background pixel shares over a set of images: sum(fg) / sum(total) (not the mean of per-image shares).

    Pooled is the share a pixel-wise loss "sees"; the mean of per-image fractions would weight small images as much as big ones.
    ``background_to_foreground`` is N in the "1 : N" ratio (inf if there is no foreground).
    """
    fg, tot = np.asarray(fg_pixels, float), np.asarray(total_pixels, float)
    assert fg.shape == tot.shape and (fg >= 0).all() and (fg <= tot).all() and tot.sum() > 0
    f = float(fg.sum() / tot.sum())
    return {
        "n_images": int(fg.size),
        "foreground_share": f,
        "background_share": 1.0 - f,
        "background_to_foreground": float((1.0 - f) / f) if f > 0 else float("inf"),
    }


def summary_stats(x) -> dict:
    """mean, median, p5, p95 (numpy linear percentiles) of a 1-D array."""
    a = np.asarray(x, float)
    if a.size == 0:
        return {"n": 0, "mean": None, "median": None, "p5": None, "p95": None}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p5": float(np.percentile(a, 5)),
        "p95": float(np.percentile(a, 95)),
    }


# ----------------------------------------------------------------------------------------------- class balance
def _view(df: pd.DataFrame, col: str, levels) -> dict:
    """Counts, shares and 70/30 verdict of one categorical column per split and for the whole release."""
    out = {}
    for name, sub in (("train", df[df["split"] == "train"]), ("test", df[df["split"] == "test"]), ("all", df)):
        cnt = [int((sub[col] == lv).sum()) for lv in levels]
        v = imbalance_verdict(cnt)
        out[name] = {
            "levels": list(levels),
            "counts": dict(zip(levels, cnt)),
            "n": int(sum(cnt)),
            "share_pct": {lv: 100 * s for lv, s in zip(levels, v["shares"])},
            "majority_level": levels[int(np.argmax(cnt))],
            "max_share_pct": 100 * v["max_share"],
            "imbalance_ratio_max_over_min": v["imbalance_ratio_max_over_min"],
            "verdict": v["verdict"],
        }
    return out


def class_balance_metrics(df: pd.DataFrame) -> dict:
    """All balance views of the released classification set (label-conflict images are counted as released)."""
    d = df.assign(binary=np.where(df["class_code"].eq("no"), "no_tumor", "tumor"))
    cxp = {}
    for sp in SPLITS:
        s = d[d["split"] == sp]
        tab = {c: {p: int(((s["class_code"] == c) & (s["plane_code"] == p)).sum()) for p in PLANES} for c in CLASSES}
        cxp[sp] = {
            "counts": tab,
            "plane_share_pct_within_class": {
                c: {p: 100 * tab[c][p] / sum(tab[c].values()) for p in PLANES} for c in CLASSES
            },
            "verdict_plane_within_class": {c: imbalance_verdict(list(tab[c].values()))["verdict"] for c in CLASSES},
            "class_share_pct_within_plane": {
                p: {c: 100 * tab[c][p] / sum(tab[k][p] for k in CLASSES) for c in CLASSES} for p in PLANES
            },
            "verdict_class_within_plane": {
                p: imbalance_verdict([tab[c][p] for c in CLASSES])["verdict"] for p in PLANES
            },
            "max_cell_share_pct": 100 * max(v for r in tab.values() for v in r.values()) / len(s),
        }
    return {
        "rule": f"imbalanced iff the majority share is > {100 * MAJORITY_LIMIT:.0f}% (rubric 70/30)",
        "released_counts_note": "all 6,000 released classification images are counted, including the 6 label-conflict images (D-018 excludes them from training/dev/internal-test only in P2)",
        "four_class": _view(d, "class_code", list(CLASSES)),
        "binary_tumor_vs_no_tumor": _view(d, "binary", ["tumor", "no_tumor"]),
        "plane": _view(d, "plane_code", list(PLANES)),
        "class_x_plane": cxp,
        "plane_codes_note": "plane counts come from the filename plane codes of the release; they differ from the paper's Table (escalation E-1, reported not fixed)",
        "d018_note": "final dev/internal-test shares are measured in P2 (D-018 revisit if they differ > 2 pp)",
    }


def check_against_p1_1(df: pd.DataFrame, cfg: dict, m: dict) -> None:
    """Self-check: class counts equal the P1.1 expected counts of the config (and the metadata table), shares sum to 100 per view."""
    for sp in SPLITS:
        got, exp = m["four_class"][sp]["counts"], cfg["expected"]["cls_class"][sp]
        assert got == {k: int(v) for k, v in exp.items()}, (
            f"class counts differ from P1.1 expected ({sp}): {got} vs {exp}"
        )
    for view in ("four_class", "binary_tumor_vs_no_tumor", "plane"):
        for sp in ("train", "test", "all"):
            assert abs(sum(m[view][sp]["share_pct"].values()) - 100.0) < 1e-9, (
                f"shares of {view}/{sp} do not sum to 100"
            )


# ----------------------------------------------------------------------------------------------- pixel balance
def pixel_balance_metrics(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Per-image tumor fractions (of image and of brain) and pooled foreground/background pixel shares.

    Tumor fraction of image = mask_area_px / (W*H) (= mask_area_pct/100). Tumor fraction of brain = mask_area_px / (brain_frac*W*H),
    where brain_frac is the Otsu brain-area fraction of the image (an estimate, P1.2). Fractions of brain may exceed the
    image-based ones by 1/brain_frac. No-tumor images contribute 0 foreground to the whole-dataset pool.
    """
    d = df.assign(n_px=df["width"] * df["height"])
    assert d["n_px"].gt(0).all() and d["brain_frac"].gt(0).all()
    d["tumor_frac_image"] = d["mask_area_px"] / d["n_px"]
    d["tumor_frac_brain"] = d["mask_area_px"] / (d["brain_frac"] * d["n_px"])
    t = d[d["class_code"].ne("no")]
    assert np.allclose(t["tumor_frac_image"], t["mask_area_pct"] / 100.0), (
        "mask_area_pct must equal 100 * mask_area_px / (W*H)"
    )
    per = {}
    for sp in (*SPLITS, "all"):
        s = t if sp == "all" else t[t["split"] == sp]
        per[sp] = {
            c: {
                "tumor_frac_of_image": summary_stats(s.loc[s["class_code"] == c, "tumor_frac_image"]),
                "tumor_frac_of_brain": summary_stats(s.loc[s["class_code"] == c, "tumor_frac_brain"]),
            }
            for c in TUMOR_CLASSES
        }
        per[sp]["all_tumor"] = {
            "tumor_frac_of_image": summary_stats(s["tumor_frac_image"]),
            "tumor_frac_of_brain": summary_stats(s["tumor_frac_brain"]),
        }
    pooled = {}
    for sp in (*SPLITS, "all"):
        s_all = d if sp == "all" else d[d["split"] == sp]
        s_t = s_all[s_all["class_code"].ne("no")]
        pooled[sp] = {
            "tumor_images_only": pooled_pixel_share(s_t["mask_area_px"], s_t["n_px"]),
            "whole_dataset": pooled_pixel_share(s_all["mask_area_px"].fillna(0), s_all["n_px"]),
        }
    metrics = {
        "definitions": {
            "tumor_frac_of_image": "mask_area_px / (width*height)",
            "tumor_frac_of_brain": "mask_area_px / (brain_frac*width*height); brain_frac = Otsu brain-area fraction (P1.2 estimate)",
            "pooled_share": "sum(foreground px) / sum(all px) over the images in the set; no-tumor images have 0 foreground",
            "masks": "raw masks binarised at 127 (CLAUDE.md §5); area columns come from metadata.parquet",
        },
        "per_class_stats": per,
        "pooled_pixel_shares": pooled,
        "handling": {
            "decision": "D-013",
            "method": "Dice + BCE loss for segmentation (Dice is insensitive to the huge background majority)",
            "why": "foreground is a tiny share of all pixels, so plain pixel accuracy or BCE alone would reward predicting 'all background'",
        },
        "no_tumor_images_note": "no-tumor images have an empty generated mask (D-013) and contribute 0 foreground pixels to the whole-dataset pool",
    }
    for sp in (*SPLITS, "all"):
        for k in ("tumor_images_only", "whole_dataset"):
            p = pooled[sp][k]
            assert 0 <= p["foreground_share"] <= 1 and abs(p["foreground_share"] + p["background_share"] - 1) < 1e-12
    return metrics, d


def fig_pixel_balance(d: pd.DataFrame, metrics: dict, out) -> None:
    """Left: ECDF of tumor fraction of image per class (log x), train solid / test dashed. Right: pooled foreground vs background."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.35, 1]})
    t = d[d["class_code"].ne("no")]
    for c in TUMOR_CLASSES:
        for sp, ls in (("train", "-"), ("test", "--")):
            v = np.sort(t.loc[(t["class_code"] == c) & (t["split"] == sp), "tumor_frac_image"].to_numpy(float))
            a.step(
                v,
                np.arange(1, v.size + 1) / v.size,
                where="post",
                color=CLASS_COLORS[c],
                ls=ls,
                lw=2,
                label=f"{c} {sp} (n={v.size})",
            )
    a.set_xscale("log")
    a.set_xlabel("tumor fraction of the image (mask pixels / image pixels, log scale)")
    a.set_ylabel("cumulative share of tumor images (ECDF)")
    a.set_title("Tumor size per class: most tumors cover only a few % of the slice")
    a.grid(alpha=0.3)
    a.legend(fontsize=9, title="class, split")
    pooled = metrics["pooled_pixel_shares"]["all"]
    groups = [
        ("tumor images only", pooled["tumor_images_only"]),
        ("whole dataset\n(no-tumor adds 0 foreground)", pooled["whole_dataset"]),
    ]
    x = np.arange(len(groups))
    fg = [100 * g["foreground_share"] for _, g in groups]
    bg = [100 * g["background_share"] for _, g in groups]
    b.bar(x - 0.2, fg, 0.4, color=FG_COLOR, label="foreground (tumor)")
    b.bar(x + 0.2, bg, 0.4, color=BG_COLOR, edgecolor="black", label="background")
    for i, (_, g) in enumerate(groups):
        b.text(i - 0.2, fg[i] + 1.5, f"{fg[i]:.2f}%", ha="center", fontsize=10)
        b.text(i + 0.2, bg[i] + 1.5, f"{bg[i]:.2f}%", ha="center", fontsize=10)
        b.text(
            i,
            50,
            f"1 : {g['background_to_foreground']:.0f}",
            ha="center",
            fontsize=15,
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "black", "pad": 4},
        )
    b.set_xticks(x, [n for n, _ in groups])
    b.set_ylim(0, 128)
    b.set_ylabel("share of all pixels (%)")
    b.set_title("Pooled pixel balance, train + test\n(1 : N = foreground : background)")
    b.legend(loc="upper center", ncol=2, fontsize=9)
    fig.suptitle("Pixel-level imbalance of the BRISC masks (handled by Dice + BCE, D-013)", fontsize=13)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- markdown tables for the docs
def markdown_tables(cb: dict, px: dict) -> str:
    """Doc tables generated from the JSON values (no hand-typed numbers, CLAUDE.md §7)."""
    L = []
    L.append(
        "| View | split | counts | shares % | max share % | max/min | verdict (70/30) |\n|---|---|---|---|---|---|---|"
    )
    for name, key in (
        ("4-class (gl/me/pi/no)", "four_class"),
        ("binary (tumor/no-tumor)", "binary_tumor_vs_no_tumor"),
        ("plane (ax/co/sa)", "plane"),
    ):
        for sp in ("train", "test", "all"):
            v = cb[key][sp]
            cn = " / ".join(str(v["counts"][k]) for k in v["levels"])
            sh = " / ".join("%.1f" % v["share_pct"][k] for k in v["levels"])
            L.append(
                f"| {name} | {sp} | {cn} | {sh} | {v['max_share_pct']:.1f} | {v['imbalance_ratio_max_over_min']:.2f} | **{v['verdict']}** |"
            )
    L.append(
        "\n| split | class | ax / co / sa counts | plane share % within class | plane verdict |\n|---|---|---|---|---|"
    )
    for sp in SPLITS:
        x = cb["class_x_plane"][sp]
        for c in CLASSES:
            cn = " / ".join(str(x["counts"][c][p]) for p in PLANES)
            sh = " / ".join("%.1f" % x["plane_share_pct_within_class"][c][p] for p in PLANES)
            L.append(f"| {sp} | {c} | {cn} | {sh} | {x['verdict_plane_within_class'][c]} |")
    L.append(
        "\n| split | set | n images | foreground share % | background share % | 1 : N |\n|---|---|---|---|---|---|"
    )
    for sp in ("train", "test", "all"):
        for k, nm in (("tumor_images_only", "tumor images"), ("whole_dataset", "whole dataset")):
            p = px["pooled_pixel_shares"][sp][k]
            L.append(
                f"| {sp} | {nm} | {p['n_images']} | {100 * p['foreground_share']:.3f} | {100 * p['background_share']:.3f} | 1 : {p['background_to_foreground']:.0f} |"
            )
    L.append(
        "\n| split | class | n | tumor fraction of image: mean / median / p5 / p95 (%) | of brain: mean / median / p5 / p95 (%) |\n|---|---|---|---|---|"
    )
    for sp in SPLITS:
        for c in (*TUMOR_CLASSES, "all_tumor"):
            s = px["per_class_stats"][sp][c]

            def fm(k):
                return " / ".join("%.2f" % (100 * s[k][q]) for q in ("mean", "median", "p5", "p95"))

            L.append(
                f"| {sp} | {c} | {s['tumor_frac_of_image']['n']} | {fm('tumor_frac_of_image')} | {fm('tumor_frac_of_brain')} |"
            )
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audit.yaml")
    ap.add_argument("--print-md", action="store_true", help="print the markdown tables for the docs after writing")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = pd.read_parquet(repo_path(cfg["metadata"]["parquet"])).reset_index(drop=True)
    assert len(df) == 6000
    mdir = repo_path(cfg["paths"]["metrics_dir"])

    cb = class_balance_metrics(df)
    check_against_p1_1(df, cfg, cb)
    write_metrics_json(
        mdir / "p1_class_balance.json",
        run_id=CLASS_RUN_ID,
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=cb,
        artifacts=[cfg["metadata"]["parquet"], "reports/figures/p1_class_balance_bars.png"],
    )

    px, d = pixel_balance_metrics(df)
    fig_pixel_balance(d, px, repo_path("reports/figures/p1_pixel_balance.png"))
    write_metrics_json(
        mdir / "p1_pixel_balance.json",
        run_id=PIXEL_RUN_ID,
        phase=1,
        task="AUD",
        cfg=cfg,
        metrics=px,
        artifacts=[cfg["metadata"]["parquet"], "reports/figures/p1_pixel_balance.png"],
    )
    for v in ("four_class", "binary_tumor_vs_no_tumor", "plane"):
        print(v, {sp: (round(cb[v][sp]["max_share_pct"], 1), cb[v][sp]["verdict"]) for sp in ("train", "test", "all")})
    print(
        "pooled",
        {
            sp: round(100 * px["pooled_pixel_shares"][sp]["tumor_images_only"]["foreground_share"], 3)
            for sp in ("train", "test", "all")
        },
    )
    if args.print_md:
        print(markdown_tables(cb, px))


if __name__ == "__main__":
    main()
