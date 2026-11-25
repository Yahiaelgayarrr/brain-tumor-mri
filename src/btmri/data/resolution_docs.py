"""P2.6b docs generator: 04_DATA_AUDIT section 11.3 and the rows P2-PRE-007 / P2-SPL-008 of 03_EXPERIMENTS, numbers copied from JSON (CLAUDE.md §7/§8).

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
    m, cfg = r["metrics"], load_config("configs/preprocess.yaml")
    a, d = cfg["data"]["augmentation"], cfg["data"]["augment"]["downscale"]
    sb = m["scale_bins"]
    L = [BEGIN, "", "### 11.3 A12 loader additions (runs P2-PRE-007, P2-SPL-008)", "",
         "**Train transform (order).** (1) geometric on image + mask: HorizontalFlip "
         f"(p {a['hflip_p']}), Affine (rotate {a['affine']['rotate']}, scale {a['affine']['scale']}, p {a['affine']['p']}; border 0, mask nearest); "
         "(2) record `zero_mask = (image == 0)`; (3) photometric, image only: **Downscale** "
         f"(scale {d['scale_min']}–{d['scale_max']}, p {d['p']}, INTER_AREA down / INTER_LINEAR up; local choice p within 0.3–0.5), RandomBrightnessContrast "
         f"({a['brightness_contrast']['brightness']}, {a['brightness_contrast']['contrast']}, p {a['brightness_contrast']['p']}); "
         "(4) **`image[zero_mask] = 0`** (zero preservation: the zeroed background is never lifted to grey or blurred); (5) Normalize (ImageNet) + ToTensor. "
         "Val/test: Normalize + ToTensor only (no Downscale). Code: `src/btmri/data/transforms.py` (`TrainTransform`). "
         "Figure `reports/figures/p2_augmentation_pairs.png` (caption: 8 dev tumor images × original + 3 augmentations with the new transform; background stays black, mask contour stays on the same tissue).", "",
         f"**Resolution reference (dev only, {m['n_dev']} rows; `{'reports/metrics/p2_resolution_reference.json'}`).** "
         "`orig_crop_side_px` = side of the padded square before resizing to 256 (= 256 / scale; `orig_side_bin` = dev-quartile bin; both in `metadata.parquet`).", "",
         "| class | n | median side (px) | IQR (px) | min | max |", "|---|---|---|---|---|---|"]
    for c in CL:
        e = m["per_class"][c]
        L.append(f"| {c} | {e['n']} | {e['median']:g} | {e['iqr'][0]:g}–{e['iqr'][1]:g} | {e['min']} | {e['max']} |")
    L += ["", f"No-tumor dev median side = **{m['counterfactual_target_side_px']} px** (counterfactual target for P3, also in `configs/preprocess.yaml` → `data.resolution_reference`); "
          f"share of dev tumor images with side ≤ target: {m['share_dev_tumor_side_le_target']:.3f} (n = {m['n_dev_tumor']}). "
          f"**Because the target is ≥ 256, `resolution_counterfactual` returns the input unchanged (D-004 A12 item 3 rule); see the open question in the P2.6b log entry.**", "",
          f"Scale-bin edges (dev quartiles, px): {', '.join(f'{x:g}' for x in sb['inner_edges_px'])}. Dev counts per class × bin:", "",
          "| class | " + " | ".join(sb["labels"]) + " |", "|---|" + "---|" * len(sb["labels"])]
    for c in CL:
        L.append(f"| {c} | " + " | ".join(str(sb["per_class_counts"][c][b]) for b in sb["labels"]) + " |")
    L += ["", "Counterfactual helper: `btmri.data.transforms.resolution_counterfactual(img256, target_side)` (inference only, no randomness). "
          "Figure `reports/figures/p2_resolution_counterfactual_examples.png` (caption: 4 dev tumor images, original vs counterfactual at the target side; illustration only, "
          "images are identical because the target is ≥ 256).", "",
          f"Smoke test with the new transform ({s['run_id']}): all passed {s['metrics']['all_passed']}, max peak VRAM {s['metrics']['peak_vram_gb_max']:.2f} GB "
          "(table in 11.2; `reports/metrics/p2_loader_smoke.json`).", "", END]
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
    rows = {
        "P2-PRE-007": f"| P2-PRE-007 | {r['timestamp'][:10]} | — (data reference, no model) | A12 resolution reference on DEV rows only: orig_crop_side_px per class, no-tumor median target, dev-quartile scale bins | — | — | — | "
                      f"`reports/metrics/p2_resolution_reference.json`, `reports/figures/p2_resolution_counterfactual_examples.png` | no-tumor dev median side {r['metrics']['counterfactual_target_side_px']} px (≥ 256: counterfactual is identity); "
                      f"bin edges {r['metrics']['scale_bins']['inner_edges_px']} |",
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
