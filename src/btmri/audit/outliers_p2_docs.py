"""P2.6 docs generator: 04_DATA_AUDIT section 11 and the two 03_EXPERIMENTS rows, all numbers copied from the JSON files (CLAUDE.md §7/§8).

``python -m btmri.audit.outliers_p2_docs`` (idempotent: the section sits between markers; the experiment rows are keyed by run_id)."""

from __future__ import annotations

import json
import re

from btmri.utils.metrics_io import repo_path

BEGIN, END = "<!-- P2.6 BEGIN -->", "<!-- P2.6 END -->"
CL = ("gl", "me", "pi", "no")


def _j(name: str) -> dict:
    return json.loads(repo_path(f"reports/metrics/{name}").read_text())


def section() -> str:
    o, s = _j("p2_outliers_after.json"), _j("p2_loader_smoke.json")
    m, sm = o["metrics"], s["metrics"]
    ov, p1 = m["overall"], m["p1_reference"]
    L = [
        BEGIN,
        "",
        "### 11.1 Outliers after preprocessing (run P2-AUD-005)",
        "",
        f"Measured on the **dev set only** ({m['n_images']} images, `{m['image_variant']}` variant; limits fitted on dev; no internal-test / official image read). "
        f"Features inside the head mask of the processed image; width, height, aspect and channels are constant by construction (flagged share 0). "
        f"Source: `reports/metrics/p2_outliers_after.json`; figure `reports/figures/p2_outliers_before_after.png` "
        f"(caption: per-feature flagged % for Z and IQR, P1 raw vs P2 processed, and overall share per method; dotted line = 5%).",
        "",
        "| Method (share of all dev images) | P1 train, raw (`p1_outliers.json`) | P2 dev, processed (`p2_outliers_after.json`) |",
        "|---|---|---|",
    ]
    for k, name in (
        ("zscore_any_feature", "Z > 3, any feature"),
        ("iqr_any_feature", "IQR 1.5×, any feature"),
        ("isolation_forest", "IsolationForest (0.02)"),
        ("flagged_by_ge1_method", "≥ 1 method"),
        ("flagged_by_ge2_methods", "**≥ 2 methods**"),
    ):
        L.append(
            f"| {name} | {p1['overall_pct'][k]:.2f}% | {ov[k]['pct']:.2f}% ({ov[k]['n_flagged']}/{ov[k]['population']}) |"
        )
    L += [
        "",
        "| ≥ 2 methods, per class | " + " | ".join(CL) + " |",
        "|---|" + "---|" * 4,
        "| P1 train | " + " | ".join(f"{p1['ge2_per_class_pct'][c]:.1f}%" for c in CL) + " |",
        "| P2 dev | " + " | ".join(f"{ov['flagged_by_ge2_methods']['per_class'][c]['pct']:.1f}%" for c in CL) + " |",
        "",
        "| Feature (P2) | Z % | IQR % | P1 counterpart Z % / IQR % |",
        "|---|---|---|---|",
    ]
    from btmri.audit.outliers_p2 import P1_NAME

    for f, e in m["per_feature"].items():
        pf = p1["per_feature"].get(P1_NAME.get(f, "-"))
        L.append(
            f"| {f} | {e['zscore']['pct']:.2f} | {e['iqr']['pct']:.2f} | "
            + (f"{pf['zscore_pct']:.2f} / {pf['iqr_pct']:.2f} ({P1_NAME[f]})" if pf else "— (not in P1)")
            + " |"
        )
    v = m["verdict"]
    L += [
        "",
        f"**Verdict: `{v['verdict']}`** (threshold {v['threshold_pct']:g}%, overall ≥ 2-methods share {v['overall_ge2_pct']:.2f}%). {v['text']}",
        "",
        f"### 11.2 Data loaders (run {s['run_id']}; the pre-A12 record P2-SPL-007 is kept in the JSON under `history`)",
        "",
        "Code: `src/btmri/data/{datasets,transforms,sampling,smoke,aug_figure}.py`; config `data:` block of `configs/preprocess.yaml` "
        "(`image_variant`, class/plane order, augmentation parameters, optional `extra` ops such as Downscale). "
        "Datasets accept only dev rows (`PermissionError` otherwise, `final=True` is the L5 gate), return `(tensor, label|mask, basename)` and nothing else.",
        "Augmentation sanity figure: `reports/figures/p2_augmentation_pairs.png` (8 dev tumor images × original + 3 augmentations, mask contour overlaid; "
        "numeric alignment check in `tests/test_p2_data.py`).",
        "",
        "| Case | batch | x shape | y shape | out shape | peak VRAM (GB) | seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in sm["cases"]:
        L.append(
            f"| {c['name']} | {c['batch']} | {c['x_shape']} | {c['y_shape']} | {c['out_shape']} | {c['peak_vram_gb']:.2f} | {c['seconds']:.1f} |"
        )
    L += [
        "",
        f"All cases passed: {sm['all_passed']} (bf16 autocast, forward + backward, no optimizer step; max peak VRAM {sm['peak_vram_gb_max']:.2f} GB of {sm['vram_budget_gb']:g}). "
        "Source: `reports/metrics/p2_loader_smoke.json`.",
        "",
        END,
    ]
    return "\n".join(L) + "\n"


def write_audit() -> None:
    p = repo_path("docs/04_DATA_AUDIT.md")
    t = p.read_text()
    block = section()
    if BEGIN in t:
        t = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END) + "\n?", lambda _: block, t, flags=re.S)
    else:
        a = "## 12. Conclusions and actions"
        t = t.replace(a, "## 11. Outliers after preprocessing; data loaders (P2.6)\n\n" + block + "\n" + a)
    p.write_text(t)


def write_experiments() -> None:
    p = repo_path("docs/03_EXPERIMENTS.md")
    t = p.read_text()
    o, s = _j("p2_outliers_after.json"), _j("p2_loader_smoke.json")
    s = s.get("history", {}).get(
        "P2-SPL-007", s
    )  # this generator owns the P2-SPL-007 row; P2-SPL-008 is written by btmri.data.resolution_docs
    g = o["metrics"]["overall"]["flagged_by_ge2_methods"]
    rows = {
        "P2-AUD-005": f"| P2-AUD-005 | {o['timestamp'][:10]} | — (outlier audit, no model) | Z>3 / IQR 1.5× / IsolationForest (0.02) on features of processed dev images, limits fitted on dev | — | — | — | "
        f"`reports/metrics/p2_outliers_after.json`, `reports/figures/p2_outliers_before_after.png` | ≥ 2-methods share {g['pct']:.2f}% ({g['n_flagged']}/{g['population']}); "
        f"verdict {o['metrics']['verdict']['verdict']} (P1 train: {o['metrics']['p1_reference']['overall_pct']['flagged_by_ge2_methods']:.2f}%) |",
        "P2-SPL-007": f"| P2-SPL-007 | {s['timestamp'][:10]} | timm efficientnet_b0 ×2, smp Unet-ResNet34 (1 batch, no optimizer step) | GPU smoke test of the 3 loaders, train transforms, bf16 | — | — | — | "
        f"`reports/metrics/p2_loader_smoke.json` | all passed: {s['metrics']['all_passed']}; max peak VRAM {s['metrics']['peak_vram_gb_max']:.2f} GB |",
    }
    for rid, row in rows.items():
        if f"| {rid} |" in t:
            t = re.sub(r"^\| " + rid + r" \|.*$", lambda _: row, t, flags=re.M)
        else:  # append after the last P2 row (the P2 table is contiguous)
            lines = t.split("\n")
            last = max(k for k, ln in enumerate(lines) if ln.startswith("| P2-"))
            lines.insert(last + 1, row)
            t = "\n".join(lines)
    p.write_text(t)


if __name__ == "__main__":
    write_audit()
    write_experiments()
