# Experiments Registry

Every training or evaluation run gets one row. Numbers are copied from the JSON named in the row (never typed from memory).
Run ID format: `P<phase>-<TASK>-<NNN>` (see CLAUDE.md §7). "val" = fold-0 validation unless the row says CV.
"test-clean" = clean-t1 unless stated. Use "—" when a column does not apply.

## Primary metric per task
| Task | Primary metric | Secondary |
|---|---|---|
| 4-class classification | macro-F1 | tumor sensitivity, balanced accuracy, ECE |
| Plane classification | accuracy | macro-F1 |
| Segmentation | mean Dice (tumor images) | mean IoU, no-tumor FP rate |
| Grad-CAM | pointing-game hit rate | energy inside mask |

## P0 — Environment
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| P0-ENV-001 | 2026-11-24 | — | .venv py3.11, torch 2.15.0+cu132, bf16 autocast | — | — | — | reports/metrics/env_check.json | Environment OK: GPU stack works, checks a–h all pass |

## P1 — Audit and shortcut probes
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| P1-PRB-001 · a-binary-lr | 2026-11-24 | LogisticRegression, feature set (a), binary, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.997 ± 0.001 | see test log, run P1-PRB-002 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.50 |
| P1-PRB-001 · a-binary-hgb | 2026-11-24 | HistGradientBoosting, feature set (a), binary, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.997 ± 0.001 | see test log, run P1-PRB-003 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.50 |
| P1-PRB-001 · a-4class-lr | 2026-11-24 | LogisticRegression, feature set (a), 4-class, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.770 ± 0.010 | see test log, run P1-PRB-004 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.25 |
| P1-PRB-001 · a-4class-hgb | 2026-11-24 | HistGradientBoosting, feature set (a), 4-class, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.769 ± 0.011 | see test log, run P1-PRB-005 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.25 |
| P1-PRB-001 · b-binary-lr | 2026-11-24 | LogisticRegression, feature set (b), binary, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.996 ± 0.003 | see test log, run P1-PRB-006 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.50 |
| P1-PRB-001 · b-binary-hgb | 2026-11-24 | HistGradientBoosting, feature set (b), binary, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.997 ± 0.001 | see test log, run P1-PRB-007 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.50 |
| P1-PRB-001 · b-4class-lr | 2026-11-24 | LogisticRegression, feature set (b), 4-class, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.808 ± 0.012 | see test log, run P1-PRB-008 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.25 |
| P1-PRB-001 · b-4class-hgb | 2026-11-24 | HistGradientBoosting, feature set (b), 4-class, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.837 ± 0.015 | see test log, run P1-PRB-009 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.25 |
| P1-PRB-001 · c-binary-lr | 2026-11-24 | LogisticRegression, feature set (c), binary, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.869 ± 0.013 | see test log, run P1-PRB-010 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.50 |
| P1-PRB-001 · c-binary-hgb | 2026-11-24 | HistGradientBoosting, feature set (c), binary, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.961 ± 0.004 | see test log, run P1-PRB-011 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.50 |
| P1-PRB-001 · c-4class-lr | 2026-11-24 | LogisticRegression, feature set (c), 4-class, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.761 ± 0.016 | see test log, run P1-PRB-012 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.25 |
| P1-PRB-001 · c-4class-hgb | 2026-11-24 | HistGradientBoosting, feature set (c), 4-class, class_weight balanced | grouped 5-fold CV (E1), seed 42 | bal-acc 0.915 ± 0.011 | see test log, run P1-PRB-013 | — | `reports/metrics/p1_probe_cv.json` | shortcut probe; chance 0.25 |
| P1-PRB-001 · dummy-binary-most_frequent | 2026-11-24 | DummyClassifier(most_frequent) | grouped 5-fold CV (E1) | bal-acc 0.500 ± 0.000 | — | — | `reports/metrics/p1_probe_cv.json` | baseline at chance |
| P1-PRB-001 · dummy-binary-stratified | 2026-11-24 | DummyClassifier(stratified) | grouped 5-fold CV (E1) | bal-acc 0.495 ± 0.000 | — | — | `reports/metrics/p1_probe_cv.json` | baseline at chance |
| P1-PRB-001 · dummy-4class-most_frequent | 2026-11-24 | DummyClassifier(most_frequent) | grouped 5-fold CV (E1) | bal-acc 0.250 ± 0.000 | — | — | `reports/metrics/p1_probe_cv.json` | baseline at chance |
| P1-PRB-001 · dummy-4class-stratified | 2026-11-24 | DummyClassifier(stratified) | grouped 5-fold CV (E1) | bal-acc 0.231 ± 0.000 | — | — | `reports/metrics/p1_probe_cv.json` | baseline at chance |
| P1-PRB-001 · label-shuffle | 2026-11-24 | LogisticRegression, (a), binary | whole-pool label permutation, 5 repeats | bal-acc 0.503 ± 0.011 | — | — | `reports/metrics/p1_probe_cv.json` | sanity: ≈ chance |
| P1-PRB-014 · lr-none | 2026-11-24 | LogisticRegression, (a), binary, none | grouped 5-fold CV (E1) | bal-acc 0.9974 ± 0.0012 | — | — | `reports/metrics/p1_probe_smote.json` | SMOTE/ADASYN demo (valid use: tabular, training folds only) |
| P1-PRB-014 · lr-class_weight | 2026-11-24 | LogisticRegression, (a), binary, class_weight="balanced" | grouped 5-fold CV (E1) | bal-acc 0.9969 ± 0.0015 | — | — | `reports/metrics/p1_probe_smote.json` | SMOTE/ADASYN demo (valid use: tabular, training folds only) |
| P1-PRB-014 · lr-smote | 2026-11-24 | LogisticRegression, (a), binary, SMOTE (k=5) | grouped 5-fold CV (E1) | bal-acc 0.9969 ± 0.0015 | — | — | `reports/metrics/p1_probe_smote.json` | SMOTE/ADASYN demo (valid use: tabular, training folds only) |
| P1-PRB-014 · lr-adasyn | 2026-11-24 | LogisticRegression, (a), binary, ADASYN (n=5) | grouped 5-fold CV (E1) | bal-acc 0.9882 ± 0.0014 | — | — | `reports/metrics/p1_probe_smote.json` | SMOTE/ADASYN demo (valid use: tabular, training folds only) |
| P1-PRB-014 · hgb-none | 2026-11-24 | HistGradientBoosting, (a), binary, none | grouped 5-fold CV (E1) | bal-acc 0.9976 ± 0.0010 | — | — | `reports/metrics/p1_probe_smote.json` | SMOTE/ADASYN demo (valid use: tabular, training folds only) |
| P1-PRB-014 · hgb-class_weight | 2026-11-24 | HistGradientBoosting, (a), binary, class_weight="balanced" | grouped 5-fold CV (E1) | bal-acc 0.9975 ± 0.0010 | — | — | `reports/metrics/p1_probe_smote.json` | SMOTE/ADASYN demo (valid use: tabular, training folds only) |
| P1-PRB-014 · hgb-smote | 2026-11-24 | HistGradientBoosting, (a), binary, SMOTE (k=5) | grouped 5-fold CV (E1) | bal-acc 0.9976 ± 0.0010 | — | — | `reports/metrics/p1_probe_smote.json` | SMOTE/ADASYN demo (valid use: tabular, training folds only) |
| P1-PRB-014 · hgb-adasyn | 2026-11-24 | HistGradientBoosting, (a), binary, ADASYN (n=5) | grouped 5-fold CV (E1) | bal-acc 0.9974 ± 0.0016 | — | — | `reports/metrics/p1_probe_smote.json` | SMOTE/ADASYN demo (valid use: tabular, training folds only) |

## P2 — Preprocessing checks
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| P2-PRE-001 | 2026-11-25 | — (data action, no model) | exclusions + plane_label_noisy + exact-dup drop flags (C1), seed 42 | — | — | — | `reports/metrics/p2_dedup_actions.json` | 38 dropped, 6 excluded (train), plane_noisy 43; train 4956 remain |
| P2-PRE-002 | 2026-11-25 | — (data action, no model) | missing-value actions, rubric < 5% rule | — | — | — | `reports/metrics/p2_missing_actions.json` | nothing dropped beyond exclusions |
| P2-PRE-003 | 2026-11-25 | — (data transform, no model) | D-004 standardization: thr 20, kernel 5, margin 5, fallback 5%, 256², seed 42 | — | — | — | `reports/metrics/p2_preprocess.json` | 6000 images / 4793 masks; mask px lost 0; fallbacks 0 |
| P2-SPL-001 | 2026-11-25 | — (frozen timm resnet50 a1_in1k features, no training) | cropped tier-1 NCC 0.98; tier-2 cosine sweep 0.85–0.97, centered on official-train mean; seed 42 | — | — | — | `reports/metrics/p2_duplicates_tier2.json` | centered: combined largest ≤ 99 over the whole range, added pairs 0% cross-class; raw cosine chains; sweep re-run in P2.3b with the chosen values marked (see P2-SPL-003) |
| P2-SPL-002 | 2026-11-25 | — (data grouping, no model) | split-grouping NCC sweep 0.93–0.97 (raw OR cropped), provisional t = 0.95, tier-2 off, C2 train-only groups; seed 42 | — | — | — | `reports/metrics/p2_split_groups.json` | provisional largest group 10 pool images (limit 99); thresholds fixed in P2.3b |
| P2-SPL-003 | 2026-11-25 | — (data grouping, no model) | FINAL split groups: NCC 0.93 (raw OR cropped) ∪ tier-2 centered cosine 0.87, C2 train-only groups, limit-rule branch `configured_cosine`; seed 42 | — | — | — | `reports/metrics/p2_split_groups.json`, `reports/metrics/p2_duplicates_tier2.json` (final_choice) | largest group 34 pool images (limit 99); 63.4% of pool in non-singleton groups; tier-2 adds 424 pool-pool pairs, 0.0% cross-class; provisional values of P2-SPL-002 superseded |
| P2-AUD-001 | 2026-11-25 | — (read-only audit, frozen resnet50 features + ring score) | CT-candidate gallery: 15 seeds + 4 REF; rules a (centered cosine ≥ 0.80), b (seeds' split_group_all), c (top 40 ring score); no exclusion | — | — | — | `reports/metrics/p2_ct_candidates.json` | 54 candidates (a 24, b 19, c 40); 6 test images; evidence for the pending Director decision |
| P2-AUD-002 | 2026-11-25 | — (read-only class-blind audit, frozen resnet50 features + ring score) | A10 CT screen: round-1 verdicts (45 ct / 4 ref / 5 not_ct, `configs/ct_review.yaml`), scores for all 6,000 images, round-2 rule cos ≥ 0.60 OR ring rank ≤ 150; no exclusion | — | — | — | `reports/metrics/p2_ct_candidates.json`, `data/processed/ct_scores.parquet` | 105 round-2 candidates (ring 83, cos+ring 17, cos 5); cosine bins [0.60,0.70) 16, [0.70,0.80) 2, ≥ 0.80 4; ring score at rank 150 = 0.154 |
| P2-SPL-004 | 2026-11-25 | — (data grouping, no model) | tier-2 centered cosine ≥ 0.87 edges added to `split_group_all` (all 6,000); `split_group` asserted unchanged | — | — | — | `reports/metrics/p2_split_groups.json` (`metrics.split_group_all_tier2`) | largest all-6,000 group 22 → 57; test images linked to train 687 → 703 (no-tumor 19 → 34 of 140); clean-t2 basis 313 → 297 |
| P2-AUD-003 | 2026-11-25 | — (read-only class-blind audit, frozen resnet50 features) | Round-2 verdicts recorded (18 ct / 87 not_ct); confirmed set 67 (63 + 4 c00260); round-3 rule: not reviewed AND cosine ≥ 0.40; no exclusion (A10 5% stop fired, escalation pending) | — | — | — | `reports/metrics/p2_ct_candidates.json`, `data/processed/ct_scores.parquet` | cumulative CT incl. c00260: train no 56 (limit 53), train me 3, test no 5, test me 3; round 3: 722 candidates (562 unshown): [0.40,0.50) 511, [0.50,0.60) 201, ≥ 0.60 10 |
| P2-AUD-004 | 2026-11-25 | — (read-only class-blind audit; closure of the CT screen) | A11 closure: round-3 verdicts (E01–E160 all not_ct) recorded; yield table 45 / 18 / 0; A11 10% limit check | — | — | — | `reports/metrics/p2_ct_candidates.json` (`metrics.closure`) | screen closed; confirmed CT incl. c00260: train no 56 (5.25% of 1,067), train me 3, test no 5, test me 3 (total 67); 562 unshown round-3 candidates unreviewed |
| P2-PRE-004 | 2026-11-25 | — (data preprocessing, no model) | Class-share effect of the 73 exclusions; exclusions.csv 10 → 73 (63 new `non_mri_ct`), dedup/missing/groups refreshed (P2.1b) | — | — | — | `reports/metrics/p2_exclusion_effect.json`, `p2_dedup_actions.json`, `p2_missing_actions.json`, `p2_split_groups.json` (P2-SPL-005 block) | pool 4,899 (63 excluded + 38 dropped); no-tumor share 21.34% → 20.45%; projected internal-test ≥ 200 per class; groups byte-identical, largest 34 (limit 97) |
| P2-SPL-006 | 2026-11-25 | — (data splitting, no model) | Internal-test hold-out (candidate fold chosen by class-share L1, `StratifiedGroupKFold(5, shuffle, 42)` on the 4,899-image pool, groups = `split_group`), 5 dev folds, official clean-t1/clean-t2 lists, roles in metadata, edge-level leakage audit; C1/C2/C3 | — | — | — | `reports/metrics/p2_splits.json`, `reports/figures/p2_split_balance.png`, `data/processed/{internal_test,folds,clean_test_t1,clean_test_t2}.csv` | internal-test n = 979 (min class 200), dev n = 3,920 in 5 folds; max class-share Δ vs dev: internal-test 0.08 pp, folds ≤ 0.10 pp; clean-t1 424, clean-t2 294 of 990 non-excluded official-test images; edge-level violations 0 |
| P2-PRB-001 · i-binary-lr | 2026-11-25 | LogisticRegression on (i) processed-file metadata, binary, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.594 ± 0.020 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.50 |
| P2-PRB-001 · i-binary-hgb | 2026-11-25 | HistGradientBoosting on (i) processed-file metadata, binary, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.642 ± 0.026 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.50 |
| P2-PRB-001 · i-4class-lr | 2026-11-25 | LogisticRegression on (i) processed-file metadata, 4-class, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.450 ± 0.020 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.25 |
| P2-PRB-001 · i-4class-hgb | 2026-11-25 | HistGradientBoosting on (i) processed-file metadata, 4-class, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.514 ± 0.016 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.25 |
| P2-PRB-001 · i0-binary-lr | 2026-11-25 | LogisticRegression on (i0) file metadata without PNG bytes, binary, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.500 ± 0.000 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.50 |
| P2-PRB-001 · i0-binary-hgb | 2026-11-25 | HistGradientBoosting on (i0) file metadata without PNG bytes, binary, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.500 ± 0.000 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.50 |
| P2-PRB-001 · i0-4class-lr | 2026-11-25 | LogisticRegression on (i0) file metadata without PNG bytes, 4-class, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.250 ± 0.000 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.25 |
| P2-PRB-001 · i0-4class-hgb | 2026-11-25 | HistGradientBoosting on (i0) file metadata without PNG bytes, 4-class, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.250 ± 0.000 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.25 |
| P2-PRB-001 · ii-binary-lr | 2026-11-25 | LogisticRegression on (ii) source trace [CRITERION], binary, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.903 ± 0.011 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.50 **criterion probe** |
| P2-PRB-001 · ii-binary-hgb | 2026-11-25 | HistGradientBoosting on (ii) source trace [CRITERION], binary, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.919 ± 0.014 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.50 **criterion probe** |
| P2-PRB-001 · ii-4class-lr | 2026-11-25 | LogisticRegression on (ii) source trace [CRITERION], 4-class, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.677 ± 0.026 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.25 **criterion probe** |
| P2-PRB-001 · ii-4class-hgb | 2026-11-25 | HistGradientBoosting on (ii) source trace [CRITERION], 4-class, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.720 ± 0.025 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.25 **criterion probe** |
| P2-PRB-001 · iii-binary-lr | 2026-11-25 | LogisticRegression on (iii) processed 8x8 thumbnail, binary, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.923 ± 0.016 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.50 |
| P2-PRB-001 · iii-binary-hgb | 2026-11-25 | HistGradientBoosting on (iii) processed 8x8 thumbnail, binary, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.945 ± 0.021 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.50 |
| P2-PRB-001 · iii-4class-lr | 2026-11-25 | LogisticRegression on (iii) processed 8x8 thumbnail, 4-class, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.746 ± 0.012 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.25 |
| P2-PRB-001 · iii-4class-hgb | 2026-11-25 | HistGradientBoosting on (iii) processed 8x8 thumbnail, 4-class, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.861 ± 0.016 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.25 |
| P2-PRB-001 · iv-binary-lr | 2026-11-25 | LogisticRegression on (iv) resampling/texture diagnostic, binary, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.738 ± 0.029 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.50 |
| P2-PRB-001 · iv-binary-hgb | 2026-11-25 | HistGradientBoosting on (iv) resampling/texture diagnostic, binary, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.752 ± 0.021 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.50 |
| P2-PRB-001 · iv-4class-lr | 2026-11-25 | LogisticRegression on (iv) resampling/texture diagnostic, 4-class, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.516 ± 0.035 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.25 |
| P2-PRB-001 · iv-4class-hgb | 2026-11-25 | HistGradientBoosting on (iv) resampling/texture diagnostic, 4-class, class_weight balanced (audit probe, not a model) | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc 0.503 ± 0.028 | not run (criterion failed) | — | `reports/metrics/p2_probe_cv.json` | chance 0.25 |
| P2-PRB-001 · ii_bg | 2026-11-25 | LR + HGB on ablation of (ii): ii_bg | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc (mean) binary LR 0.893; binary HGB 0.916; 4-class LR 0.672; 4-class HGB 0.707 | — | — | `reports/metrics/p2_probe_cv.json` | ablation, CV only |
| P2-PRB-001 · ii_jpeg | 2026-11-25 | LR + HGB on ablation of (ii): ii_jpeg | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc (mean) binary LR 0.709; binary HGB 0.702; 4-class LR 0.375; 4-class HGB 0.356 | — | — | `reports/metrics/p2_probe_cv.json` | ablation, CV only |
| P2-PRB-001 · P1a | 2026-11-25 | LR + HGB on P1 feature set recomputed for dev: P1a | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc (mean) binary LR 0.997; binary HGB 0.997; 4-class LR 0.772; 4-class HGB 0.772 | — | — | `reports/metrics/p2_probe_cv.json` | P1 features on the P2 folds (separates folds from standardization) |
| P2-PRB-001 · P1b | 2026-11-25 | LR + HGB on P1 feature set recomputed for dev: P1b | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc (mean) binary LR 0.996; binary HGB 0.997; 4-class LR 0.799; 4-class HGB 0.820 | — | — | `reports/metrics/p2_probe_cv.json` | P1 features on the P2 folds (separates folds from standardization) |
| P2-PRB-001 · P1c | 2026-11-25 | LR + HGB on P1 feature set recomputed for dev: P1c | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc (mean) binary LR 0.878; binary HGB 0.959; 4-class LR 0.765; 4-class HGB 0.899 | — | — | `reports/metrics/p2_probe_cv.json` | P1 features on the P2 folds (separates folds from standardization) |
| P2-PRB-001 · ref_plane | 2026-11-25 | LR + HGB on diagnostic reference: ref_plane | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc (mean) binary LR 0.528; binary HGB 0.528; 4-class LR 0.265; 4-class HGB 0.265 | — | — | `reports/metrics/p2_probe_cv.json` | reference, not a criterion |
| P2-PRB-001 · ref_scale | 2026-11-25 | LR + HGB on diagnostic reference: ref_scale | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc (mean) binary LR 0.781; binary HGB 0.804; 4-class LR 0.509; 4-class HGB 0.556 | — | — | `reports/metrics/p2_probe_cv.json` | reference, not a criterion |
| P2-PRB-001 · ref_plane_scale | 2026-11-25 | LR + HGB on diagnostic reference: ref_plane_scale | dev grouped 5-fold CV (folds.csv), seed 42 | bal-acc (mean) binary LR 0.775; binary HGB 0.842; 4-class LR 0.573; 4-class HGB 0.601 | — | — | `reports/metrics/p2_probe_cv.json` | reference, not a criterion |
| P2-PRB-003 | 2026-11-25 | — (JPEG blockiness traces, raw vs processed; LR/HGB CV AUC) | dev only (official not summarised), seed 42 | `traces_survive` = partly; gain over scale raw 0.169, processed 0.035 | — | — | `reports/metrics/p2_jpeg_traces.json` | blockiness at native vs projected grid; scale artifact controlled |
| P2-PRB-004 | 2026-11-25 | — (P1 vs P2 probe comparison, no new fit) | rows copied from p1_probe_cv.json and p2_probe_cv.json | 20 rows | official columns empty | — | `reports/metrics/p2_probe_comparison.json` | figure `p2_probe_comparison.png` |

## P3 — Classification and plane classifier
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## P4 — Segmentation
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## P5 — Explainability
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## P7 — Reproduction run
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## P8 — Extras (external test, ablations)
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## Test-set evaluation log (leakage rule L5)
Every `--split test --final` run appends one row. A model appears here once per test set unless the Director approved a re-run.
| date-time | run ID | model run evaluated | test set (official / clean-t1 / clean-t2 / external) | reason | metrics JSON | approved by |
|---|---|---|---|---|---|---|
| 2026-11-24 23:39 | P1-PRB-002 | a-binary-lr (LogisticRegression, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-002]; bal-acc 0.933 | Brief E2 (Sub-Director P1.6) |
| 2026-11-24 23:39 | P1-PRB-003 | a-binary-hgb (HistGradientBoosting, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-003]; bal-acc 0.933 | Brief E2 (Sub-Director P1.6) |
| 2026-11-24 23:39 | P1-PRB-004 | a-4class-lr (LogisticRegression, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-004]; bal-acc 0.624 | Brief E2 (Sub-Director P1.6) |
| 2026-11-24 23:39 | P1-PRB-005 | a-4class-hgb (HistGradientBoosting, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-005]; bal-acc 0.618 | Brief E2 (Sub-Director P1.6) |
| 2026-11-24 23:39 | P1-PRB-006 | b-binary-lr (LogisticRegression, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-006]; bal-acc 0.933 | Brief E2 (Sub-Director P1.6) |
| 2026-11-24 23:39 | P1-PRB-007 | b-binary-hgb (HistGradientBoosting, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-007]; bal-acc 0.933 | Brief E2 (Sub-Director P1.6) |
| 2026-11-24 23:39 | P1-PRB-008 | b-4class-lr (LogisticRegression, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-008]; bal-acc 0.682 | Brief E2 (Sub-Director P1.6) |
| 2026-11-24 23:39 | P1-PRB-009 | b-4class-hgb (HistGradientBoosting, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-009]; bal-acc 0.740 | Brief E2 (Sub-Director P1.6) |
| 2026-11-24 23:39 | P1-PRB-010 | c-binary-lr (LogisticRegression, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-010]; bal-acc 0.903 | Brief E2 (Sub-Director P1.6) |
| 2026-11-24 23:39 | P1-PRB-011 | c-binary-hgb (HistGradientBoosting, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-011]; bal-acc 0.985 | Brief E2 (Sub-Director P1.6) |
| 2026-11-24 23:39 | P1-PRB-012 | c-4class-lr (LogisticRegression, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-012]; bal-acc 0.747 | Brief E2 (Sub-Director P1.6) |
| 2026-11-24 23:39 | P1-PRB-013 | c-4class-hgb (HistGradientBoosting, fit on official train minus 4 label-conflict images) | official — paper-comparable, leakage-affected | shortcut audit (E2) | `reports/metrics/p1_probe_test_audit.json` → runs[P1-PRB-013]; bal-acc 0.936 | Brief E2 (Sub-Director P1.6) |
