# Phase 2 Brief: Preprocessing, split groups, internal-test, dev folds, clean lists, probes, data loaders

**Deadline:** 2026-11-26 12:00 (Cairo), aim 2026-11-25 night · **Sub-Director:** Opus 5.5, high effort
**Decisions:** D-004 (as amended), D-005, D-006 (as amended), D-007 (as amended), D-008, D-010, D-013, D-017, D-018 (as amended), D-019

## Objective
Turn the audited raw data into everything P3–P6 need:
- standardized images and masks (D-004);
- final split groups (D-005 + D-018);
- the exclusions list (D-019);
- the **internal-test** hold-out, the **dev folds** and the official-test clean lists (D-018, D-006, D-007);
- proof that the source shortcut is removed (D-004 criterion);
- data loaders with paired image + mask augmentation.
Every item comes with evidence (JSON + figures) and automated leakage tests.

## Why it matters
- **For the project:** this is the last point where leakage can enter. After P2, every model trains on `folds.csv` and is judged on
  `internal_test.csv`; a mistake here would silently invalidate every number in P3–P7.
- **For the defense:** this phase shows the fix for the P1 finding (56.6% of the official test leaked) and that the "source
  shortcut" no longer works after standardization. It also completes rubric steps 2–4 (actions taken, outliers retained < 5%).

## Inputs
- Tag `p1`; `data/raw/brisc2025/`; `data/processed/metadata.parquet`, `dup_pairs_t1.parquet` (pairs ≥ 0.90), `label_conflicts.csv`.
- P1 outputs: `p1_duplicates_near.json` (split_grouping_inputs: largest group 14 @0.95, 22 @0.93), `p1_outlier_gallery.json`
  (CT-like cluster c00260), `p1_type_checks.json`, `p1_probe_cv.json`, `p1_probe_test_audit.json`, `docs/04_DATA_AUDIT.md` §8 (R1–R8).
- Amendment A9 (`docs/02_DECISIONS.md`: D-004 amendment, D-018 amendment, D-019).

## In scope (suggested order)
1. **Exclusions and flags (D-019):**
   - `data/processed/exclusions.csv` (basename, split, reason ∈ {label_conflict, non_mri_ct}, evidence) with the 6 + 4 images;
   - `plane_label_noisy` column for the 43 cross-plane duplicate images;
   - drop exact within-dev duplicates (sha256 or pixel-identical, keep first by index) → `p2_dedup_actions.json`;
   - missing-value actions → `p2_missing_actions.json` (expected: nothing to drop beyond exclusions).
2. **Standardization (D-004 as amended):**
   - pipeline: grayscale → brain threshold → morphology → largest contour → crop (margin 0–10 px) → pad to square →
     resize 256 → PNG;
   - masks: same crop box, nearest-neighbour resize, binarized;
   - fallback only if the contour is < 5% of the image or the crop would lose mask pixels;
   - save per image in metadata: crop box, pad, scale, `processed_path`, `mask_path`, `fallback` flag;
   - mask-pixel loss check = 0;
   - before/after grid plus a dedicated grid of the 24 brain_frac < 0.20 images.
3. **Tier-1 on cropped images + tier-2 + split groups (D-005, D-018):**
   - re-run NCC on cropped images and union with the raw tier-1;
   - tier-2: ImageNet-pretrained CNN global features (e.g., timm resnet50 GAP) on processed images, cosine sweep
     0.85–0.97, with chaining check (largest group);
   - split-grouping NCC threshold chosen in [0.93–0.97] from sweep + visual grid (default 0.95);
   - `split_group` = union-find(raw tier-1 ∪ cropped tier-1 ∪ split-grouping pairs ∪ tier-2 if no chaining), largest
     group ≤ 2% of train;
   - outputs: `p2_duplicates_tier2.json`, `p2_split_groups.json` (threshold, group-size histogram, % non-singleton) and figures.
4. **Internal-test, dev folds, clean lists (D-018, D-006, D-007):**
   - `StratifiedGroupKFold(5, shuffle=True, random_state=42)` on official train minus exclusions with `split_group`;
     internal-test = the fold whose class shares are closest to overall (tie-break: plane shares);
   - dev set = the rest → `StratifiedGroupKFold(5, seed 42)` → `folds.csv` (fold 0 = selection);
   - official-test clean lists (excluded images removed):
     - `clean_test_t1.csv` = official test images whose tier-1 cluster contains no official-train image;
     - `clean_test_t2.csv` = official test images whose split group contains no official-train image;
   - roles in metadata: `role ∈ {dev, internal_test, official_test, excluded}`, `fold`, `clean_t1`, `clean_t2`.
5. **Leakage tests (pytest, mandatory):**
   - no split group in more than one dev fold;
   - no split group spanning dev and internal-test;
   - no excluded image in dev, internal-test or clean lists;
   - internal-test ∩ dev = ∅; official test ∩ (dev ∪ internal-test) = ∅;
   - per-class internal-test n ≥ 150;
   - class shares dev vs internal-test within ±2 pp, and per fold within ±2 pp;
   - counts add up (dev + internal-test + excluded + dropped exact duplicates = 5,000).
6. **Probes on processed images (D-004 amendment):** run on dev grouped CV and once on the official test (logged as an E2-type
   audit); **never on the internal-test**; per-image predictions saved; binary + 4-class; LogisticRegression + HGB.
   - (i) metadata sanity probe on processed files;
   - (ii) **source-trace probe = the criterion** (background features outside the dilated brain mask + JPEG-blockiness
     inside the brain): pass ≤ 0.65 binary, ≤ 0.40 4-class;
   - (iii) cropped 8×8-thumbnail baseline (reported, not a criterion);
   - before/after comparison with P1 in `p2_probe_comparison.json` + figure;
   - if (ii) fails → background zeroing allowed (dilation 5–15 px, 0 tumor pixels zeroed), re-run; if it still fails → escalate.
7. **Outliers after preprocessing (rubric step 4):** re-run Z/IQR/IsolationForest on processed-image features →
   `p2_outliers_after.json`, `p2_outliers_before_after.png`. Flagged share < 5%, or justified per feature.
8. **Data loaders (for P3/P4):**
   - `btmri.data` Dataset classes for classification, segmentation (tumor-only or + empty masks for no-tumor, D-013) and plane
     (excluding `plane_label_noisy`);
   - albumentations train transforms per D-010 (h-flip, ±15° rotation, scale 0.9–1.1, brightness/contrast ±0.2; no vertical
     flip), identical geometry for image + mask; val/test = no augmentation;
   - class-weight and WeightedRandomSampler helpers (D-008);
   - sanity figure `p2_augmentation_pairs.png` (image + mask overlays after augmentation);
   - a 1-batch smoke test per dataset on GPU.
9. **Phase-final:** `04_DATA_AUDIT.md` §9–11, `06_RUBRIC_MAP.md` P2 rows → Done (also confirm the step-8 rows use the test names
   internal-test / official / clean-t1 / clean-t2), `PHASE_2_LOG.md`, `PHASE_2_REPORT.md`, DEFENSE (P2 concepts + 8–12 Q&As),
   GLOSSARY.

## Out of scope
- Training any CNN (P3/P4). Tier-2 features use a frozen pretrained network only.
- Any evaluation on the internal-test.
- External datasets (P8).
- Changing any decision outside the stated ranges.

## Required outputs
- **Data:** `data/processed/`: `crops/` (images + masks, PNG), updated `metadata.parquet`, `exclusions.csv`, `internal_test.csv`,
  `folds.csv`, `clean_test_t1.csv`, `clean_test_t2.csv`.
- **Metrics:** `p2_dedup_actions.json`, `p2_missing_actions.json`, `p2_preprocess.json` (crop stats, fallbacks, mask-pixel loss),
  `p2_duplicates_tier2.json`, `p2_split_groups.json`, `p2_splits.json` (counts per role × class × plane, shares, fold balance),
  `p2_probe_cv.json`, `p2_probe_test_audit.json`, `p2_probe_comparison.json`, `p2_outliers_after.json`, `p2_jpeg_traces.json`.
- **Figures:** `p2_preprocess_before_after.png`, `p2_lowbrain_review.png`, `p2_split_threshold_sweep.png`, `p2_split_pairs_review.png`,
  `p2_tier2_sweep.png`, `p2_split_balance.png`, `p2_probe_comparison.png`, `p2_outliers_before_after.png`, `p2_augmentation_pairs.png`.
- **Code + tests:** `src/btmri/preprocessing/`, `src/btmri/data/` (splits, datasets, transforms), `configs/preprocess.yaml`,
  `configs/splits.yaml`, leakage tests in `tests/`.

## Methods and constraints (allowed ranges for the Sub-Director)
| Item | Allowed |
|---|---|
| Brain threshold / morphology | Otsu or fixed 10–45; kernel 3–9 px |
| Crop margin | 0–10 px |
| Fallback contour area | < 3–10% of image (default 5%) |
| Split-grouping NCC | 0.93–0.97 (default 0.95), from sweep + visual review |
| Tier-2 cosine | 0.85–0.97, include only if largest group ≤ 2% of train |
| Tier-2 backbone | any ImageNet-pretrained timm CNN, frozen, global average pooling |
| Background-zeroing dilation (only if the probe fails) | 5–15 px |
| Probe models | LogisticRegression (standardized), HistGradientBoosting; class_weight balanced |
| Internal-test fold choice | the fold with minimal L1 distance of class shares to overall; tie-break plane shares |
Anything else, including more exclusions, a probe still failing after background zeroing, or chaining that forces > 2% groups,
goes back to the Director.

## Acceptance criteria
- [ ] `exclusions.csv` has 10 + n rows (6 label conflicts + 4 c00260 + n confirmed CT from the class-blind screen, D-019/A10) with reasons and evidence; CT counts per class × split reported; n ≤ 5% of any class or escalated; `plane_label_noisy` = 43; `p2_dedup_actions.json` and `p2_missing_actions.json` exist.
- [ ] All 6,000 images standardized; mask pixels lost = 0; fallback count reported with reasons; the 24 low-brain images reviewed in a figure.
- [ ] Split groups: threshold within range with sweep + visual verdict; largest group ≤ 2% of train; tier-2 included or excluded with evidence.
- [ ] Internal-test ≈ 1,000 (one fold), every class ≥ 150; dev ≈ 4,000 in 5 folds; class shares within ±2 pp (dev vs internal-test and per fold).
- [ ] Clean-t1 and clean-t2 counts per class × plane reported.
- [ ] All leakage tests pass; counts add up to 5,000 (train side) and 1,000 (official test).
- [ ] Probes: source-trace probe ≤ 0.65 binary and ≤ 0.40 4-class (dev CV), or background zeroing applied and passing, or escalated;
      P1 vs P2 comparison table + figure; per-image predictions saved; internal-test untouched (`TEST SET TOUCHED` lines show only official audits, logged).
- [ ] Outlier share after preprocessing < 5% (or justified per feature).
- [ ] Data loaders: 1-batch smoke tests pass on GPU for classification, segmentation and plane datasets; augmentation sanity figure shows aligned masks.
- [ ] Docs: 04_DATA_AUDIT §9–11, rubric map P2 rows Done, PHASE_2_REPORT, DEFENSE (8–12 Q&As), GLOSSARY; every commit pushed; pytest green.

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| Tier-2 chaining (large groups) | Raise the cosine threshold; if no value works, use tier-1 ∪ split-grouping only and document |
| Crop cuts tumor pixels on edge cases | Mask-loss check = 0; fallback rule; review grid |
| Source-trace probe stays high (JPEG traces survive PNG) | Background zeroing; if still high, escalate (options: report as residual shortcut, re-encode, or blur — Director's call) |
| Internal-test class imbalance after grouping | Choose the fold with the best class shares; per-class n ≥ 150 test |
| Time | Tier-2 sweep and thumbnail baseline are the first things to simplify; never the leakage tests or the criterion probe |

## Questions this phase must answer
1. How many images fell back to the full image, and why? Did the crop lose any tumor pixel?
2. Which split-grouping threshold, and is tier-2 used? How large is the largest group?
3. What are the exact sizes and class × plane compositions of dev, internal-test, clean-t1 and clean-t2?
4. Is the source shortcut removed (source-trace probe vs criterion), and how much did each probe fall from P1?
5. Do JPEG traces survive the PNG conversion (`p2_jpeg_traces.json`)?
6. Is the outlier share now < 5%?
7. Are the data loaders ready for P3 (class weights, sampler, empty-mask option, plane exclusions)?

## Sub-Director model and effort
**Opus 5.5, high effort** (raised from the plan's medium). The splits and the shortcut criterion are leakage-critical, and P1
showed that this data hides problems.

## Builder effort guidance
| Task | Effort |
|---|---|
| Exclusions + dedup actions | medium |
| Standardization | medium (high if fallback/mask-loss issues appear) |
| Cropped NCC + tier-2 + split groups | **high** |
| Internal-test + folds + clean lists + leakage tests | **high** |
| Probes on processed images | **high** |
| Outliers after + data loaders + augmentation | medium |
| Phase-final docs | medium |
