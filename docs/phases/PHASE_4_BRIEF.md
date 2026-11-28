# Phase 4 Brief: Segmentation (Model B) and end-to-end pipeline metrics

**Deadline:** 2026-11-29 12:00 (Cairo), aim 2026-11-28 night · **Sub-Director:** Opus 5.5, high effort
**Decisions:** D-013, D-012, D-018 (+ A9, A14, A16), D-019, D-008 (pixel level), D-010 (geometric aug), D-017; CLAUDE.md L1–L9

## Objective
Train the U-Net tumor segmenter on the dev folds and select its training set (tumor-only vs + empty masks) and
post-processing on fold-0 validation only. Then evaluate it **once** on internal-test (headline), official
(paper-comparable, leakage-affected), clean-t1 and clean-t2, using the D-012 segmentation panel with cluster-bootstrap CIs.
Also compute **end-to-end pipeline** metrics (classifier gate → U-Net) from the saved P3 classifier predictions, without
re-evaluating the classifier.

## Why it matters
- **For the project:** this answers question 3 ("where is the tumor?") and feeds the location text (P5) and the app overlay (P6).
- **For the defense:**
  - a fair comparison with the BRISC U-Net baseline (75.7 weighted mIoU, itself measured on the leakage-affected official test);
  - pixel-imbalance handling (rubric step 6 at pixel level);
  - over/underfitting evidence for the segmenter (rubric step 7);
  - the answer to "what happens on a healthy brain?"

## Inputs
- Tag `p3`; `data/processed/` (crops + masks at 256², `folds.csv`, `internal_test.csv`, clean lists, `exclusions.csv`); P2 loaders
  (segmentation dataset with the tumor-only or + empty-mask option, paired geometric augmentation).
- Saved P3 classifier predictions (`reports/predictions/P3-CLS-006_*.parquet`) for the pipeline metrics.
- Reference ceiling: annotation agreement Dice 0.978 on 29 identical image pairs (P2, `p2_preprocess.json`).
- BRISC baseline: U-Net weighted mIoU 75.7 (foreground IoU, weighted by tumor-type counts; per-image vs pooled not stated).

## In scope (suggested order)
1. **Segmentation training and eval framework:**
   - `btmri.train.segment`: smp U-Net, ResNet34 ImageNet encoder, 1 logit, AMP bf16, AdamW + cosine, early stopping on val mean
     Dice (tumor images);
   - `btmri.eval` segmentation mode with `--final` gate, per-image predictions saved (Dice, IoU, predicted area, component
     count; masks as compressed arrays or PNGs for the qualitative figure);
   - metric functions unit-tested on hand-made masks (empty prediction on a tumor image = Dice 0; empty/empty excluded from
     tumor means and counted in the FP section).
2. **Loss evidence for pixel imbalance (rubric step 6):** fold 0, tumor-only: BCE-only vs Dice + BCE (BCE weight 0.5 [0.3–0.7]) →
   val Dice. Keep Dice + BCE unless BCE-only is better by > 1 pp (pre-registered).
3. **Training-set comparison (D-013):** (a) tumor-only vs (b) tumor + no-tumor images with empty masks (fold 0).
   **Pre-registered rule:** choose (b) unless its val mean Dice on tumor images is > 1.0 pp lower than (a); report the val
   no-tumor FP rate for both.
4. **Post-processing on fold-0 val only:** minimum component area in [0–50 px] chosen to maximize val mean Dice on tumor images,
   subject to not increasing the val no-tumor FP rate; sigmoid threshold fixed at 0.5 (D-012).
5. **Curves:** epoch curves (train/val loss and Dice) and the train–val gap table (rubric step 7 for the segmenter).
6. **Final evaluation (`--final`, once per set, logged)** on internal-test, official, clean-t1, clean-t2:
   - tumor images: per-image Dice and IoU, mean / median / IQR, per class, per plane, cluster-bootstrap CIs (`split_group`
     internal; `split_group_all` official/clean);
   - **BRISC-comparable weighted mIoU**: per-class mean IoU weighted by test tumor-class counts, both per-image and pooled-pixel,
     labelled; the official row is the paper-comparable one;
   - no-tumor images: % with any predicted component ≥ the min area, and mean false area (px and % of brain);
   - qualitative figure: best / median / worst per class.
7. **End-to-end pipeline metrics (from saved P3 predictions, no new classifier evaluation):** on internal-test, mask = U-Net
   output if the classifier says tumor (A15 rule), else empty. Report:
   - per-image Dice over tumor images (a missed tumor counts as Dice 0);
   - the no-tumor false-mask rate;
   - the share of tumor images segmented with Dice ≥ 0.5 ("useful localization").
8. **Red flags (L8, A16):** internal-test mean Dice ≥ 0.95 → LEAKAGE CHECK paragraph (the annotation ceiling is 0.978). Official
   higher than internal by > 3 pp → analyse by near-copy location, labelled exploratory (as in P3).
9. **Phase-final:** `03_EXPERIMENTS` + test-set log, `06_RUBRIC_MAP` (Dice/IoU row, step 6 pixel level, step 7 segmenter) → Done,
   `PHASE_4_LOG`, `PHASE_4_REPORT`, DEFENSE (concepts + 8–12 Q&As: Dice vs IoU, Dice + BCE, why empty masks, why our mIoU differs
   from BRISC's), GLOSSARY.

## Out of scope
- Location text and Grad-CAM (P5); app (P6); 384² input ablation and other architectures (optional P8).
- Re-evaluating the classifier on any test set (pipeline metrics use saved predictions only).
- Any choice made on test data (CLAUDE.md L1).

## Required outputs
- **Code:** `src/btmri/train/segment.py`, segmentation eval in `src/btmri/eval/`, `configs/seg_*.yaml`, tests.
- **Models:** `models/<run_id>/` for the final U-Net (+ config, min-area value).
- **Metrics:** `p4_loss_ablation.json`, `p4_trainset_comparison.json`, `p4_postprocess.json`, `p4_train_val_gap.json`,
  `p4_seg_metrics.json` (all 4 sets, or `p4_seg_eval_<set>.json` ×4 plus a summary), `p4_brisc_comparison.json`,
  `p4_pipeline_metrics.json`.
- **Predictions:** `reports/predictions/<run_id>_<set>_seg.parquet`.
- **Figures:** `p4_learning_curve_epochs.png`, `p4_train_val_gap.png`, `p4_qualitative.png`, `p4_dice_by_class_plane.png`,
  `p4_notumor_fp.png`.

## Methods and constraints (allowed ranges)
| Item | Allowed |
|---|---|
| Architecture | U-Net, ResNet34 ImageNet encoder (smp), 256², 3-ch in, 1 logit out |
| Batch / lr | 8–16 / 1e-4–5e-4 (AdamW, cosine, 1-epoch warm-up) |
| Epochs / early stopping | ≤ 60 / patience 8 on val mean Dice |
| BCE weight in Dice + BCE | 0.3–0.7 (default 0.5) |
| Augmentation | D-010 geometric list (h-flip, ±15°, scale 0.9–1.1) + brightness/contrast; Downscale optional (p 0.3–0.5); identical geometry for image + mask |
| Min component area | 0–50 px (val only) |
| Sigmoid threshold | 0.5 (fixed) |
| Seed | 42 |

## Acceptance criteria
- [ ] Metric functions tested on hand-made masks; eval gate works; test-set log has one row per set.
- [ ] Loss ablation and training-set comparison done on fold 0 with pre-registered rules applied and stated.
- [ ] Min-area chosen on val only; epoch curves + gap table.
- [ ] Final evaluation on 4 sets: Dice/IoU mean, median, IQR, per class, per plane, cluster-bootstrap CIs; no-tumor FP rate and
      false area; BRISC-comparable weighted mIoU (both variants, labelled); qualitative figure.
- [ ] Pipeline metrics on internal-test from saved P3 predictions.
- [ ] Red-flag paragraphs where triggered.
- [ ] Docs complete; commits pushed; pytest green.

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| Small tumors (1.62% of pixels) → low Dice | Dice + BCE; report Dice by tumor-size tertile |
| Empty-mask training lowers tumor Dice | Pre-registered rule; FP rate reported for both |
| GPU time (~3 runs × ~30 min) | Builder writes the eval/pipeline code while training runs |
| Metric definition mismatch with BRISC | Compute both variants; state which matches the paper's wording |

## Questions this phase must answer
1. Does Dice + BCE beat BCE alone (pixel imbalance)?
2. Does adding empty masks reduce false masks on healthy brains, and at what cost in tumor Dice?
3. What is the headline internal-test Dice/IoU with CIs, per class and plane, and how far is it from the 0.978 annotation ceiling?
4. How does our weighted mIoU compare with BRISC's 75.7, and how fair is that comparison?
5. End to end: how often does the full pipeline give a useful mask, and how often a false one?

## Sub-Director model and effort
**Opus 5.5, high effort:** metric definitions and the test gate decide the reported numbers.

## Builder effort guidance
| Task | Effort |
|---|---|
| Segmentation framework + metric tests | **high** |
| Loss ablation + training-set comparison | medium |
| Post-processing + curves | medium |
| Final evaluation + BRISC comparison + pipeline metrics | **high** |
| Phase-final docs | medium |
