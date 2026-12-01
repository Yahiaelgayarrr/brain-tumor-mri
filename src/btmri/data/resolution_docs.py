"""P2.6b docs generator: 04_DATA_AUDIT section 11.3 and the rows P2-PRE-007 / P2-PRB-008 / P2-SPL-008 of 03_EXPERIMENTS, numbers copied from JSON (CLAUDE.md §7/§8).

``python -m btmri.data.resolution_docs`` is idempotent (marked block, rows keyed by run id)."""

from __future__ import annotations

import json
import re

from btmri.utils.metrics_io import load_config, repo_path

BEGIN, END = "<!-- P2.6b BEGIN -->", "<!-- P2.6b END -->"
CL = ("gl", "me", "pi", "no")


def _j(name: str) -> dict:
    return json.loads(repo_path(f"reports/metrics/{name}").read_text())


def section() -> str:
    r, s = _j("p2_resolution_reference.json"), _j("p2_loader_smoke.json")
    v = _j("p2_counterfactual_validity.json")["metrics"]
    m, cfg = r["metrics"], load_config("configs/preprocess.yaml")
    a, d = cfg["data"]["augmentation"], cfg["data"]["augment"]["downscale"]
    sb = m["scale_bins"]
    L = [
        BEGIN,
        "",
        "### 11.3 A12 loader additions (runs P2-PRE-007, P2-PRB-008, P2-SPL-008)",
        "",
        "**Train transform (order).** (1) geometric on image + mask: HorizontalFlip "
        f"(p {a['hflip_p']}), Affine (rotate {a['affine']['rotate']}, scale {a['affine']['scale']}, p {a['affine']['p']}; border 0, mask nearest); "
        "(2) record `zero_mask = (image == 0)`; (3) photometric, image only: **Downscale** "
        f"(scale {d['scale_min']}–{d['scale_max']}, p {d['p']}, INTER_AREA down / INTER_LINEAR up; local choice p within 0.3–0.5), RandomBrightnessContrast "
        f"({a['brightness_contrast']['brightness']}, {a['brightness_contrast']['contrast']}, p {a['brightness_contrast']['p']}); "
        "(4) **`image[zero_mask] = 0`** (zero preservation: the zeroed background is never lifted to grey or blurred); (5) Normalize (ImageNet) + ToTensor. "
        "Val/test: Normalize + ToTensor only (no Downscale). Code: `src/btmri/data/transforms.py` (`TrainTransform`). "
        "Figure `reports/figures/p2_augmentation_pairs.png` (caption: 8 dev tumor images × original + 3 augmentations with the new transform; background stays black, mask contour stays on the same tissue).",
        "",
        f"**Resolution reference (dev only, {m['n_dev']} rows; `{'reports/metrics/p2_resolution_reference.json'}`).** "
        "`orig_crop_side_px` = side of the padded square before resizing to 256 (= 256 / scale; `orig_side_bin` = dev-quartile bin; both in `metadata.parquet`).",
        "",
        "| class | n | median side (px) | IQR (px) | min | max |",
        "|---|---|---|---|---|---|",
    ]
    for c in CL:
        e = m["per_class"][c]
        L.append(f"| {c} | {e['n']} | {e['median']:g} | {e['iqr'][0]:g}–{e['iqr'][1]:g} | {e['min']} | {e['max']} |")
    L += [
        "",
        f"No-tumor dev median side = **{m['counterfactual_target_side_px']} px** (counterfactual target for P3, also in `configs/preprocess.yaml` → `data.resolution_reference`); "
        f"share of dev tumor images with side ≤ target: {m['share_dev_tumor_side_le_target']:.3f} (n = {m['n_dev_tumor']}).",
        "",
        f"Scale-bin edges (dev quartiles, px): {', '.join(f'{x:g}' for x in sb['inner_edges_px'])}. Dev counts per class × bin:",
        "",
        "| class | " + " | ".join(sb["labels"]) + " |",
        "|---|" + "---|" * len(sb["labels"]),
    ]
    for c in CL:
        L.append(f"| {c} | " + " | ".join(str(sb["per_class_counts"][c][b]) for b in sb["labels"]) + " |")
    L += [
        "",
        f"**Counterfactual (A12 item 3), raw space** (`btmri.data.counterfactual.resolution_counterfactual_from_raw`, P2.6b-fix1; inference only, works for any row, the caller owns the L1/L5 gate). "
        f"Raw image → stored crop box + pad → shrink the padded square to {v['target_side_px']} px (INTER_AREA) → [A2: JPEG q90 round trip] → 256 (pipeline rule) → zeroing d = 10; "
        "images whose padded side ≤ target are returned unchanged with `identity=True`. "
        "Correction of P2.6b: the processed-space helper (now `transforms.resolution_perturbation_processed`) is an identity for the 344 px target and is only an optional P3 sensitivity extra, not the counterfactual. "
        "Figure `reports/figures/p2_resolution_counterfactual_examples.png` (caption: 4 dev tumor images × standard | A1 | A2 | |A1 − standard| × 10; titles give source side and target; illustration only).",
        "",
        f"**Validity dry run (run P2-PRB-008, dev only, no CNN; `reports/metrics/p2_counterfactual_validity.json`).** Probe (iv) texture features, binary tumor vs no-tumor, fitted on dev folds ≠ k, "
        f"asked for P(no tumor) on the {v['n_tumor_dev']} dev tumor images of fold k (identity cases, side ≤ target: {v['n_identity']} = {v['identity_share_overall']:.3f}); group bootstrap (split_group, {v['bootstrap']['n_resamples']}×) 95% CIs. "
        f"Flip = predicted tumor under standard (P < 0.5) and no tumor under the variant (P ≥ 0.5), share of images predicted tumor under standard.",
        "",
        "| model | variant | mean P(no tumor) standard → variant | Δ (95% CI) | flip rate (95% CI) |",
        "|---|---|---|---|---|",
    ]
    for mod in ("hgb", "lr"):
        for var in ("A1", "A2"):
            o = v["results"][mod][var]["all"]["overall"]
            L.append(
                f"| {mod.upper()} | {var} | {o['mean_p_no_standard']:.3f} → {o['mean_p_no_variant']:.3f} | {o['delta_mean_p_no']:+.3f} ({o['delta_mean_p_no_ci95'][0]:+.3f}, {o['delta_mean_p_no_ci95'][1]:+.3f}) | "
                f"{o['flip_rate']:.3f} ({o['flip_rate_ci95'][0]:.3f}, {o['flip_rate_ci95'][1]:.3f}) |"
            )
    ov = [v["results"][mo][va]["all"]["overall"] for mo in ("hgb", "lr") for va in ("A1", "A2")]
    ds, fl = [o["delta_mean_p_no"] for o in ov], [o["flip_rate"] for o in ov]
    L += [
        "",
        "Per tumor class, HGB, A1, non-identity images (Δ mean P(no tumor), 95% CI): "
        + "; ".join(
            f"{c} {v['results']['hgb']['A1']['non_identity'][c]['delta_mean_p_no']:+.3f} ({v['results']['hgb']['A1']['non_identity'][c]['delta_mean_p_no_ci95'][0]:+.3f}, {v['results']['hgb']['A1']['non_identity'][c]['delta_mean_p_no_ci95'][1]:+.3f})"
            for c in CL[:3]
        )
        + ".",
        f"**Verdict: {v['verdict']}.** The shift is small in absolute terms (mean P(no tumor) rises by {min(ds):.3f}–{max(ds):.3f}, flip rate {min(fl):.3f}–{max(fl):.3f} across the four model × variant rows), so the raw-space counterfactual moves the image-derived fingerprint but does not turn tumor images into no-tumor images for this probe.",
        "",
        f"Smoke test with the new transform and loader factory ({s['run_id']}): all passed {s['metrics']['all_passed']}, max peak VRAM {s['metrics']['peak_vram_gb_max']:.2f} GB "
        "(table in 11.2; `reports/metrics/p2_loader_smoke.json`). Workers are reseeded per worker (`btmri.utils.seed.seed_worker`, `make_loader`); the old init let all workers draw the same augmentation stream (test `test_workers_draw_different_augmentations_and_runs_repeat`).",
        "",
        END,
    ]
    return "\n".join(L) + "\n"


def write_audit() -> None:
    p = repo_path("docs/04_DATA_AUDIT.md")
    t, block = p.read_text(), section()
    if BEGIN in t:
        t = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END) + "\n?", lambda _: block, t, flags=re.S)
    else:
        a = "## 12. Conclusions and actions"
        t = t.replace(a, block + "\n" + a)
    p.write_text(t)


def write_experiments() -> None:
    p = repo_path("docs/03_EXPERIMENTS.md")
    t = p.read_text()
    r, s = _j("p2_resolution_reference.json"), _j("p2_loader_smoke.json")
    v = _j("p2_counterfactual_validity.json")
    vm = v["metrics"]
    rows = {
        "P2-PRE-007": f"| P2-PRE-007 | {r['timestamp'][:10]} | — (data reference, no model) | A12 resolution reference on DEV rows only: orig_crop_side_px per class, no-tumor median target, dev-quartile scale bins | — | — | — | "
        f"`reports/metrics/p2_resolution_reference.json` | no-tumor dev median side {r['metrics']['counterfactual_target_side_px']} px; "
        f"bin edges {r['metrics']['scale_bins']['inner_edges_px']} |",
        "P2-PRB-008": f"| P2-PRB-008 | {v['timestamp'][:10]} | probe (iv) texture features, HGB and LR (audit probe, not a model) | A12 counterfactual validity dry run: raw-space counterfactual at {vm['target_side_px']} px (A1; A2 = + JPEG q90) on dev tumor images, "
        f"probe fitted on dev folds ≠ k, group bootstrap | — | — | — | `reports/metrics/p2_counterfactual_validity.json`, `reports/figures/p2_resolution_counterfactual_examples.png` | "
        f"{vm['verdict']}; HGB A1 ΔP(no tumor) {vm['results']['hgb']['A1']['all']['overall']['delta_mean_p_no']:+.3f}, LR A1 {vm['results']['lr']['A1']['all']['overall']['delta_mean_p_no']:+.3f}; identity share {vm['identity_share_overall']:.3f} |",
        "P2-SPL-008": f"| P2-SPL-008 | {s['timestamp'][:10]} | timm efficientnet_b0 ×2, smp Unet-ResNet34 (1 batch, no optimizer step) | GPU smoke test of the 3 loaders with the A12 train transform (Downscale p {_p()}, zero-preserving), bf16 | — | — | — | "
        f"`reports/metrics/p2_loader_smoke.json` | all passed: {s['metrics']['all_passed']}; max peak VRAM {s['metrics']['peak_vram_gb_max']:.2f} GB |",
    }
    for rid, row in rows.items():
        if f"| {rid} |" in t:
            t = re.sub(r"^\| " + rid + r" \|.*$", lambda _: row, t, flags=re.M)
        else:
            lines = t.split("\n")
            last = max(k for k, ln in enumerate(lines) if ln.startswith("| P2-"))
            lines.insert(last + 1, row)
            t = "\n".join(lines)
    p.write_text(t)


def _p() -> float:
    return load_config("configs/preprocess.yaml")["data"]["augment"]["downscale"]["p"]


if __name__ == "__main__":
    write_audit()
    write_experiments()
