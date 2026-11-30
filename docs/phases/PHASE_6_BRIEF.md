# Phase 6 Brief: Inference pipeline, Streamlit app with safety guards, tests, model release

**Deadline:** 2026-11-30 20:00 (Cairo) · **Sub-Director:** Sonnet 5.5, high effort
**Decisions:** D-004 (+A9/A12 zeroing), D-011/A15, D-013/A17, D-014, D-015/A18/A19, D-016/A20, D-020 (guards), D-021 (hosting); CLAUDE.md L1–L9

## Objective
Package the three frozen models (classifier P3-CLS-006 + T + the A15 rule, plane classifier P3-PLN-002, segmenter
P4-SEG-005 + min-area 42) into a single `btmri.inference.predict()` function. Build the Streamlit demo on top of it with the
D-020 safety guards. Prove with tests that the function reproduces the saved **dev/val** predictions, and publish the weights as
release assets (D-021).

## Why it matters
- **For the project:** this is the deliverable an examiner actually touches.
- **For the defense:** it shows the system end to end (upload → detection → type → mask + box → location text → Grad-CAM →
  warnings), and that the app is honest about its known failure modes (rotation, out-of-scope inputs, uncertainty).

## Inputs
- Tag `p5`; the `btmri.data` preprocessing (crop + zeroing d = 10 + resize 256, crop box), `btmri.location`, `btmri.xai`
  (layer4 bf16); checkpoints in `models/`; P3/P4 saved **val** predictions; the P5 report recommendations.

## In scope
1. **`btmri.inference.predict(image, rotate=0, plane_override=None) -> dict`**, with models loaded once (cached).
   Steps:
   - validate the input;
   - apply the identical P2 preprocessing (keeping the crop box and the inverse transform);
   - classifier with T and the A15 rule → tumor yes/no, P(tumor), calibrated class probabilities, type;
   - plane prediction, or the user override;
   - if tumor: U-Net + min-area 42 → mask **mapped back to original image coordinates**, bounding box, location dict +
     sentence (A18/A19 wording and caveats); else "No tumor region found.";
   - Grad-CAM layer4 bf16, mapped back to the original image;
   - D-020 guards → a warnings list;
   - model versions (run IDs + sha256) and latency.
   Output schema documented in `docs/APP.md`.
2. **D-020 guards:**
   - **rotation guard as amended by D-020/A21:**
     - missed-tumor warning when the upright decision is "no tumor" and a rotation gives "tumor" or raises P(tumor) by ≥ t;
     - t = the smallest value in {0.20, …, 0.50} with false-warning rate ≤ 5% on fold-0 val true-no-tumor images predicted
       no-tumor (else 0.50);
     - report the guard's catch rate on the val rotation counterfactual;
     - plus an informational orientation-sensitivity note (its val rate reported by class);
   - uncertainty notice (max calibrated probability < 0.6 [0.5–0.7]);
   - input validation (type, readability, size, brain region found);
   - the disclaimer.
3. **Streamlit app (`app/streamlit_app.py`):**
   - upload, rotate control, plane override;
   - results panel: detection + P(tumor); type with all class probabilities; original image with mask overlay + bounding box;
     location sentence; Grad-CAM overlay labelled "model attention, not a diagnosis" (pituitary/small-tumor caveat); warnings;
   - a prominent disclaimer;
   - an "About the model" expander: headline internal-test numbers read **from the JSON files** (classification,
     segmentation, location, Grad-CAM) plus the known limitations (leakage finding, CT, resolution, orientation cues, 2D-only,
     no lobes);
   - 3–6 sample images from the **dev** set.
4. **Tests:**
   - inverse mapping on synthetic images (round trip within 1 px);
   - **parity:** `predict()` on ≥ 20 fold-0 val images reproduces the saved P3/P4 val probabilities and masks (tolerance:
     probabilities 1e-4, Dice ≥ 0.999 in processed space);
   - schema test;
   - guard tests (a synthetic rotated tumor triggers the warning; an unreadable file errors);
   - app smoke test with Streamlit `AppTest`;
   - latency per image (GPU and CPU, median over ≥ 20 val images) → `p6_latency.json`.
   **No test-set images are used anywhere in P6.**
5. **Model release (D-021):**
   - `configs/models.yaml` (run IDs, file names, sha256);
   - `scripts/download_models.py` + `make models` (download + verify);
   - `gh release create models-v1 --prerelease` with the checkpoints and their T / threshold / min-area JSONs. Yahia approves
     the upload prompt.
6. **Screenshots** for the report: `reports/figures/p6_app_tumor.png`, `p6_app_notumor.png`, `p6_app_rotation_warning.png`
   (dev images only).
7. **Phase-final:**
   - `docs/APP.md` (run instructions: `make app`, schema, guards, limitations);
   - `PHASE_6_LOG`, `PHASE_6_REPORT`;
   - DEFENSE (concepts + 8–12 Q&As: why the guards, what the warnings mean, how mapping back works, why release assets);
   - GLOSSARY.

## Out of scope
- Retraining or re-tuning anything except the D-020 guard threshold (on val); DICOM support; deployment to a public server;
  README (P7).
- Any test-set image in parity tests, screenshots or examples.

## Required outputs
- **Code:** `src/btmri/inference/`, `app/streamlit_app.py`, `scripts/download_models.py`, `configs/models.yaml`, tests,
  Makefile targets `app`, `models`.
- **Metrics:** `p6_guard_threshold.json` (false-warning rates), `p6_parity.json`, `p6_latency.json`.
- **Figures:** the three screenshots.
- **Docs:** `docs/APP.md`, `PHASE_6_REPORT.md`, DEFENSE, GLOSSARY.
- **Release:** `models-v1` with checksums.

## Acceptance criteria
- [ ] `predict()` returns the documented schema; parity with saved val predictions within tolerance on ≥ 20 images.
- [ ] Inverse mapping round trip ≤ 1 px; mask and Grad-CAM shown on the original image.
- [ ] Guards implemented and tested; missed-tumor guard threshold chosen on val by the A21 rule; false-warning rate, catch rate and note rate reported with CIs.
- [ ] App runs (`make app`), shows every output + warnings + disclaimer; AppTest smoke test passes.
- [ ] Latency GPU and CPU reported.
- [ ] Release `models-v1` uploaded; `make models` downloads and verifies sha256 on a clean `models/` folder.
- [ ] Docs complete; commits pushed; pytest green.

## Builder effort guidance
| Task | Effort |
|---|---|
| Inference function + inverse mapping + parity | **high** |
| Guards + threshold on val | medium |
| Streamlit app + AppTest | medium |
| Release + download script | medium |
| Docs | low–medium |
