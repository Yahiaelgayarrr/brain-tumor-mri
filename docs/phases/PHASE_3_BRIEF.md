# Phase 3 Brief: Classification (Model A), plane classifier (Model C), calibration, threshold, shortcut checks

**Deadline:** 2026-11-27 18:00 (Cairo), aim 2026-11-26 night · **Sub-Director:** Opus 5.5, high effort
**Decisions:** D-006, D-008, D-009, D-010 (+ A12), D-011, D-012 (+ A12), D-014, D-017, D-018 (+ A9), D-019, D-004/A12 (residual shortcut)

## Objective
Train and select the 4-class tumor classifier and the plane classifier on the dev folds only. Calibrate the classifier and
choose its tumor threshold on fold-0 validation. Then evaluate the final models **once** on the internal-test (headline), the
official test (paper-comparable, leakage-affected), clean-t1 and clean-t2. The evaluation covers the full metric panel with
cluster-bootstrap CIs, the baseline ladder, and the A12 resolution-shortcut checks. This phase produces the rubric step 7
evidence and most of step 8.

## Why it matters
- **For the project:** this is the core model and the main number in the report and the defense. Everything after it (Grad-CAM in
  P5, the app in P6) uses this checkpoint.
- **For the defense:** examiners will ask "is your accuracy real?" P3 answers with leakage-reduced headline numbers, an explicit
  official-vs-internal gap, the baseline ladder (including shortcut probes), calibration, and a counterfactual test showing
  whether the model leans on the resolution shortcut.

## Inputs
- Tag `p2` (commit 090487e+), `data/processed/` (crops, `metadata.parquet`, `folds.csv`, `internal_test.csv`, clean lists, `exclusions.csv`).
- `btmri.data` loaders (`make_loader`, zeroed variant, A12 Downscale aug p 0.4, class-weight / sampler helpers, plane dataset
  excluding `plane_label_noisy`), `p2_counterfactual_validity.json` (target 344 px = no-tumor dev median original crop size).
- P2 probe results for the baseline rows (`p2_probe_cv.json`, `p2_probe_test_audit.json`).

## In scope (suggested order)
1. **Training and evaluation framework:**
   - `btmri.train.classify` (config-driven; AMP bf16; AdamW + cosine + warm-up; early stopping on val macro-F1; checkpoint best;
     per-epoch log);
   - `btmri.eval` with `--split {val,internal_test,official,clean_t1,clean_t2} --final`, which writes metrics JSON and
     per-image predictions to `reports/predictions/<run_id>_<split>.parquet` (logits, probabilities, true label, split_group,
     plane, original scale) and appends to the test-set log;
   - metric functions unit-tested on hand-computed examples (macro-F1, balanced accuracy, sensitivity/specificity, ECE,
     cluster bootstrap).
2. **Baseline ladder (fold-0 val):** majority class; P2 scale-only, metadata and thumbnail probes (reported rows); logistic
   regression on 32×32 pixels; small CNN (3–4 conv blocks).
3. **Backbone comparison (D-010):** EfficientNet-B0 vs ResNet50, identical recipe, no imbalance handling, A12 Downscale aug on,
   fold 0. Selection: higher val macro-F1; within 0.5 pp → smaller/faster model.
4. **Imbalance comparison (D-008)** on the winning backbone: none vs class-weighted CE (weights from the training fold only) vs
   WeightedRandomSampler; before/after "samples seen per class per epoch" figure. Rule: if within 0.5 pp macro-F1 → "none".
5. **Ablations on the winner (fold 0):**
   - (a) no augmentation (rubric step 7 regularization evidence);
   - (b) **no Downscale aug** (A12 mitigation check): compare val macro-F1 **and the val resolution counterfactual**
     (flip rate to no-tumor, ΔP(no tumor)) on fold-0 val tumor images. **Pre-registered rule:** keep Downscale unless it costs
     > 1.0 pp val macro-F1.
6. **Learning curves:** epoch curves (train/val loss and macro-F1) for the final recipe; training-size curve at 10 / 25 / 50 / 100%
   of fold-0 train (stratified by class, grouped), val on fold-0 val; train–val gap table.
7. **Cross-validation:** the final recipe on folds 0–4 → mean ± std of val metrics (`p3_cv5_<model>.json`).
8. **Calibration and threshold (D-011) on fold-0 val only:**
   - temperature T; ECE before/after; reliability diagram;
   - tumor threshold t = the highest t with val tumor sensitivity ≥ 0.98 [range 0.97–0.99];
   - report val specificity at t (revisit if < 85%).
9. **Plane classifier (D-014):** EfficientNet-B0 (or ResNet18) at 224–256 on fold 0, `plane_label_noisy` excluded; val accuracy,
   macro-F1, confusion matrix.
10. **Final evaluation (`--final`, once per model per set, logged):**
    - the final classifier and plane classifier on internal-test, official, clean-t1, clean-t2;
    - each baseline-ladder model once on internal-test and official, for the baseline-vs-final table;
    - full D-012 panel per set: 4-class and derived binary, per class, per plane, confusion matrices (counts + normalized),
      per-class ROC, binary ROC + PR, ECE, under both the threshold decision rule and plain argmax (labelled);
    - **cluster-bootstrap 95% CIs** (1,000 resamples) over `split_group` (internal-test) and `split_group_all`
      (official / clean); the official row is always labelled "paper-comparable, leakage-affected".
11. **A12 shortcut checks on the final model (internal-test, inference only, logged):**
    - resolution counterfactual on internal-test tumor images (downscale crop to 344 px, upsample, re-predict): flip rate to
      no-tumor, mean ΔP(no tumor), CIs;
    - per-class results by original-scale bin where bins are populated;
    - the scale-only probe as a baseline row.
12. **Red-flag handling:** official-test accuracy ≥ 99% is expected to be possible (56.6% leakage) → LEAKAGE CHECK paragraph that
    cites the P1 finding and the internal-vs-official gap. Internal-test ≥ 99% → stop and escalate before writing it up.
13. **Phase-final:** `03_EXPERIMENTS` (every run + test-set log), `06_RUBRIC_MAP` steps 6–8 → Done, `PHASE_3_LOG`, `PHASE_3_REPORT`,
    DEFENSE (concepts + 8–12 Q&As), GLOSSARY.

## Out of scope
- Grad-CAM (P5), segmentation (P4), the app (P6).
- Cascade models, ensembles, Grad-CAM++ and blur ablation (optional P8).
- Any change to splits, exclusions or preprocessing.
- Any use of internal-test or official images or labels before the `--final` step (CLAUDE.md L1, including thresholds and T).

## Required outputs
- **Code:** `src/btmri/train/`, `src/btmri/eval/`, `src/btmri/models/` (classifier factory, small CNN), `configs/cls_*.yaml`,
  `configs/plane.yaml`, tests for metrics, bootstrap and the eval gate.
- **Models:** `models/<run_id>/` for the final classifier and the plane classifier (+ config, T, threshold), not tracked by git.
- **Metrics:** `p3_baselines.json`, `p3_backbone_comparison.json`, `p3_imbalance_comparison.json`, `p3_regularization_ablation.json`,
  `p3_downscale_ablation.json`, `p3_learning_curve.json`, `p3_cv5_<model>.json`, `p3_train_val_gap.json`, `p3_calibration.json`,
  `p3_threshold.json`, `p3_eval_<set>.json` (×4), `p3_plane_eval.json`, `p3_baseline_vs_final.json`, `p3_shortcut_checks.json`.
- **Predictions:** `reports/predictions/*.parquet` (val + every final test set).
- **Figures:** `p3_learning_curve_epochs.png`, `p3_learning_curve_size.png`, `p3_imbalance_before_after.png`, `p3_reliability.png`,
  `p3_cm_<set>.png`, `p3_roc_<set>.png`, `p3_pr_binary.png`, `p3_plane_cm.png`, `p3_official_vs_internal.png` (the headline gap
  with CIs), `p3_counterfactual.png`.

## Methods and constraints (allowed ranges)
| Item | Allowed |
|---|---|
| lr / weight decay / dropout / label smoothing | 1e-4–3e-4 / 1e-4–1e-2 / 0.2–0.4 / 0–0.1 (D-010) |
| Epochs / patience / batch | ≤ 30 / 5 / 32 (halve on OOM) |
| Input size | 256 (classifier), 224–256 (plane) |
| Augmentation | D-010 list + Downscale (scale 0.5–1.0, p 0.3–0.5); no vertical flip |
| Threshold sensitivity target | 0.97–0.99 (default 0.98) |
| Seed | 42 (CV folds use the same seed) |
Choices outside these, any change to the selection rules above, or any need to re-evaluate a model on a test set → escalate.

## Acceptance criteria
- [ ] Baseline ladder complete on fold-0 val and (once) on internal-test and official.
- [ ] B0 vs R50 compared with the identical recipe; winner chosen by the stated rule; imbalance comparison with before/after figure.
- [ ] Ablations (no-aug, no-Downscale) done; the Downscale decision follows the pre-registered rule, with val counterfactual numbers.
- [ ] Epoch and training-size learning curves plus the train–val gap table; 5-fold CV mean ± std for the final recipe.
- [ ] T and threshold fitted on fold-0 val only; ECE before/after; val sensitivity/specificity at t.
- [ ] Plane classifier val + test metrics; `plane_label_noisy` excluded.
- [ ] Final evaluation on the 4 sets: full D-012 panel, both decision rules, per class and plane, cluster-bootstrap CIs; official
      labelled leakage-affected; test-set log has exactly one row per model × set.
- [ ] A12 checks: counterfactual flip rate + ΔP with CIs; scale-bin table; scale-only probe row.
- [ ] Red-flag paragraphs where triggered; nothing ≥ 99% on internal-test without escalation.
- [ ] Per-image predictions saved for every evaluated set; metrics reproducible from them.
- [ ] Docs complete (03_EXPERIMENTS, rubric map 6–8, PHASE_3_REPORT, DEFENSE 8–12 Q&As, GLOSSARY); commits pushed; pytest green.

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| GPU time (~15 runs × ~10 min) | Run while the Builder writes P4 code; batch runs via one config sweep script |
| B0 and R50 tie | Decision rule (smaller model) is pre-set |
| Threshold kills specificity | Report it; revisit rule D-011 (< 85%) → escalate |
| Counterfactual shows a strong shortcut (e.g. flip rate > 20%) | Report it honestly as a finding; it does not block acceptance; Director decides on mitigation |
| Accidental test use | Eval gate + log; tests assert no test path appears in train/val loaders |

## Questions this phase must answer
1. How much does each rung of the baseline ladder add, and how far are the shortcut probes from the CNN?
2. B0 or R50, and which imbalance strategy? Does the Downscale aug cost accuracy, and does it reduce the val counterfactual flip rate?
3. Is there over- or underfitting (gap table, curves), and how stable is the recipe across 5 folds?
4. What are the headline internal-test numbers with CIs, and how large is the gap to the official test? Is it explained by the P1 leakage?
5. Is the model calibrated (ECE) and what does the threshold do to sensitivity and specificity?
6. Does the model use the resolution shortcut (counterfactual flip rate)?
7. Which classes are confused (glioma vs meningioma expected), and do results differ by plane?

## Sub-Director model and effort
**Opus 5.5, high effort.** Training loops, metric code and the test gate decide the headline numbers.

## Builder effort guidance
| Task | Effort |
|---|---|
| Train/eval framework + metric tests | **high** |
| Baselines | medium |
| Backbone + imbalance + ablations (configs) | medium |
| Learning curves + CV | medium |
| Calibration + threshold | **high** |
| Plane classifier | medium |
| Final evaluation + bootstrap + counterfactual | **high** |
| Phase-final docs | medium |
