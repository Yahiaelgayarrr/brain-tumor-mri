# Phase 5 Brief: Location description and Grad-CAM evaluation

**Deadline:** 2026-11-29 18:00 (Cairo), aim 2026-11-28 night · **Sub-Director:** Opus 5.5, high effort
**Decisions:** D-015 (location), D-016 (explainability), D-012, D-018 (+ A9/A14/A16), D-019, D-011/A15, D-013/A17; CLAUDE.md L1–L9

## Objective
1. Build `btmri.location`, which turns a tumor mask + brain mask + plane into structured location facts and a short sentence
   (D-015). Test it on synthetic masks, verify the orientation assumptions on **dev** images, and measure how well location from
   the **predicted** mask agrees with location from the **ground-truth** mask, using the saved P4 internal-test masks.
2. Build `btmri.xai` (Grad-CAM on P3-CLS-006) and evaluate it quantitatively against expert masks (D-016): pointing game and
   energy inside the mask vs trivial baselines, on internal-test tumor images. Then answer the P3/P4 open question: **where does
   the model look on no-tumor images** (brain interior vs brain edge vs background)?

## Why it matters
- **For the project:** question 3 ("where?") needs words, not only a mask, and the app (P6) calls both modules.
- **For the defense:**
  - Examiners often ask "how do you know the model looks at the tumor?". We answer with numbers against radiologist masks and
    against dumb baselines, not with pretty heatmaps.
  - The no-tumor attention analysis tests the source-confound explanation behind the near-perfect detection (P3/P4 red flags).
  - The location agreement shows how far the text can be trusted.

## Inputs
- Tag `p4`; `data/processed/` (crops, masks, brain masks from P2, metadata incl. plane, crop boxes, roles).
- P3-CLS-006 (+ T = 0.776, A15 rule) and the saved predictions; P4-SEG-005 (+ min-area 42) and the saved internal-test masks
  (`reports/predictions/*_seg*`).
- P3/P4 eval gate, test-set log, cluster bootstrap utilities.

## In scope (suggested order)
1. **Location module (D-015)**, a pure function → dict (+ sentence):
   - bbox, centroid, number of components, tumor area as % of brain area;
   - side for axial/coronal, using the radiological convention (image left = patient right): "midline" if the centroid is
     within ±10% [5–15%] of brain width from the brain's vertical midline; sagittal → "side: not applicable";
   - central vs peripheral: centroid distance to the brain centroid ÷ brain equivalent radius < 0.4 [0.3–0.5] → central;
   - vertical position: axial → anterior/posterior (top = anterior); coronal → superior/inferior; sagittal → superior/inferior,
     plus anterior/posterior only if step 2 verifies a consistent orientation;
   - empty mask → "no tumor region found";
   - the sentence always ends with "(approximate, 2D slice; not anatomical lobe localization)".
2. **Unit tests** on synthetic masks with known answers (each side, midline, central/peripheral, each plane, multi-component,
   empty) → 100% pass.
3. **Orientation verification on dev images only (L1):** a visual grid of ≥ 30 dev images per plane, with the assumed
   anterior/superior and patient-left/right marked; the Sub-Director gives a written verdict per plane and counts any
   inconsistent orientations. If more than 10% of a plane is inconsistent → escalate (the text for that plane would be unreliable).
4. **Location agreement (no new test pass):** location from P4's saved predicted masks vs location from ground-truth masks on
   internal-test tumor images. Report per-attribute agreement (side, central/peripheral, vertical), centroid distance in px and
   % of brain width, and the bbox IoU, with cluster-bootstrap CIs. Missed-tumor images are counted separately.
5. **Grad-CAM module (D-016):** pytorch-grad-cam on P3-CLS-006. Primary target layer = last block of layer4 (8×8 map at 256²),
   secondary = layer3 (16×16), labelled. Target = predicted class. Maps upsampled to 256², positive part, normalized per image.
6. **Grad-CAM evaluation on internal-test** (one logged `--final` XAI run, which saves all maps):
   - tumor images, correct and misclassified reported separately, per class:
     - pointing game, strict and with tolerance 15 px [0–20];
     - energy inside the mask;
   - **mandatory baselines on the same images:**
     - centre-of-brain point and a centred Gaussian;
     - a uniform map over the brain (energy = mask area / brain area);
   - effect sizes vs the baselines with cluster-bootstrap CIs;
   - **no-tumor images:** share of CAM energy in the brain interior, in a brain-edge ring (outer 10% of the brain radius
     [5–15%]) and in the zeroed background; compare with tumor images; a qualitative figure of 12 random no-tumor maps (seeded);
   - optional (if time): randomized-weights sanity check (Adebayo et al.), i.e. the rank correlation between original maps and
     maps from a model with randomized layer4.
7. **Figures:**
   - `p5_location_tests.png` (synthetic cases);
   - `p5_orientation_review_<plane>.png`;
   - `p5_location_agreement.png`;
   - `p5_gradcam_overlays.png` (random correct, misclassified, per class);
   - `p5_gradcam_vs_baselines.png`;
   - `p5_notumor_attention.png`.
8. **Phase-final:**
   - `06_RUBRIC_MAP` (Grad-CAM row) → Done;
   - `PHASE_5_LOG`, `PHASE_5_REPORT`;
   - DEFENSE (concepts + 8–12 Q&As: radiological convention, why no lobes, pointing game, why baselines, what the no-tumor maps
     show);
   - GLOSSARY.

## Out of scope
- The Streamlit app and end-to-end inference wrapper (P6); Grad-CAM++ / other CAM methods (optional P8).
- Lobe-level anatomy; any retraining; any change to thresholds (T, A15 rule, min-area).
- Any choice made on test images (location thresholds stay at their D-015 defaults; orientation verified on dev).

## Required outputs
- **Code:** `src/btmri/location/`, `src/btmri/xai/`, configs, tests.
- **Metrics:** `p5_location_tests.json`, `p5_orientation_review.json`, `p5_location_agreement.json`, `p5_gradcam_eval.json`,
  `p5_notumor_attention.json` (+ `p5_gradcam_sanity.json` if done).
- **Saved maps:** `reports/predictions/<run_id>_internal_test_cam.npz` (compressed).
- **Figures:** as listed in step 7.

## Methods and constraints (allowed ranges)
| Item | Allowed |
|---|---|
| Midline band | ±5–15% of brain width (default 10%) |
| Central cut-off | 0.3–0.5 of equivalent radius (default 0.4) |
| Pointing-game tolerance | 0–20 px (report strict + default 15) |
| Grad-CAM layers | layer4 (primary), layer3 (secondary) |
| Edge ring | outer 5–15% of brain radius (default 10%) |
| Defaults | used as-is; no tuning on any test data |

## Acceptance criteria
- [ ] Location module + tests 100% pass; the empty-mask and sagittal behaviours are tested.
- [ ] Orientation verified on ≥ 30 dev images per plane, with a written verdict; sagittal anterior/posterior enabled only if consistent.
- [ ] Location agreement on internal-test from saved masks (no new segmentation pass), with CIs.
- [ ] Grad-CAM evaluation: pointing game (strict + tolerance) and energy-in-mask vs the 3 baselines, per class, correct vs
      misclassified, with CIs; one logged XAI run.
- [ ] No-tumor attention shares (interior / edge / background) vs tumor images, with figure.
- [ ] Docs complete (rubric row, report, DEFENSE 8–12 Q&As, GLOSSARY); commits pushed; pytest green.

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| Grad-CAM at 8×8 is too coarse for small tumors | Report layer3 as secondary; report results by tumor-size tertile (dev-defined cut-points, as in P4) |
| Grad-CAM does not beat the baselines | That's a finding (D-016); report it honestly |
| Orientation inconsistent in some plane | Image-relative wording for that plane; escalate if > 10% |
| Time | The sanity check and layer3 are the first to drop |

## Questions this phase must answer
1. Does the location module behave correctly on known cases, and how often does location from predicted masks agree with ground truth?
2. Are the orientation assumptions true for this dataset, per plane?
3. Does Grad-CAM land on the tumor more often than trivial baselines, and by how much? Does this differ by class or by correctness?
4. On no-tumor images, does the model attend to the brain interior or to edges and background (source cues)?

## Builder effort guidance
| Task | Effort |
|---|---|
| Location module + synthetic tests | medium |
| Orientation review grids | medium |
| Location agreement | medium |
| Grad-CAM module + evaluation + baselines | **high** |
| No-tumor attention + figures | medium |
| Phase-final docs | medium |
