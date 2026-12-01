<!-- generated — do not edit: `make results` (btmri.report.consolidate) rewrites this file -->
# Results (generated — do not edit)

Each row gives the value, the file under `reports/metrics/` it was read from, and the key(s) inside that file (JSON pointers). `a [b, c]` = estimate and 95% cluster-bootstrap interval; `a ± b` = mean ± std; `a / b` = count of total. Values are fractions unless the row says otherwise. Test and validation rows are in separate tables and are never averaged. A row marked "derived" is a count computed by code from the cited values.

## a. Headline: tumor classifier P3-CLS-006

### internal_test (headline, D-018)

Headline set (D-018).

| quantity | value | file | key |
|---|---|---|---|
| set label | internal_test (headline, D-018) | `reports/metrics/p3_eval_internal_test.json` | `/metrics/set_label` |
| images | 979 | `reports/metrics/p3_eval_internal_test.json` | `/metrics/n` |
| primary (A15 rule): macro-F1 (4-class) | 0.9712 [0.9582, 0.9831] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/threshold/overall/ci95/macro_f1` |
| primary (A15 rule): balanced accuracy | 0.9714 [0.9586, 0.9831] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/threshold/overall/ci95/balanced_accuracy` |
| primary (A15 rule): accuracy | 0.9704 [0.9569, 0.9829] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/threshold/overall/ci95/accuracy` |
| primary (A15 rule): tumor sensitivity | 0.9974 [0.9932, 1.0000] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/threshold/overall/ci95/tumor_sensitivity` |
| primary (A15 rule): tumor specificity | 0.9950 [0.9839, 1.0000] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/threshold/overall/ci95/tumor_specificity` |
| secondary: plain argmax: macro-F1 (4-class) | 0.9712 [0.9582, 0.9831] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/argmax/overall/ci95/macro_f1` |
| secondary: plain argmax: balanced accuracy | 0.9714 [0.9586, 0.9831] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/argmax/overall/ci95/balanced_accuracy` |
| secondary: plain argmax: accuracy | 0.9704 [0.9569, 0.9829] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/argmax/overall/ci95/accuracy` |
| secondary: plain argmax: tumor sensitivity | 0.9974 [0.9932, 1.0000] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/argmax/overall/ci95/tumor_sensitivity` |
| secondary: plain argmax: tumor specificity | 0.9950 [0.9839, 1.0000] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/argmax/overall/ci95/tumor_specificity` |
| secondary: pre-registered threshold: macro-F1 (4-class) | 0.9613 [0.9456, 0.9752] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/t_rule/overall/ci95/macro_f1` |
| secondary: pre-registered threshold: balanced accuracy | 0.9633 [0.9482, 0.9761] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/t_rule/overall/ci95/balanced_accuracy` |
| secondary: pre-registered threshold: accuracy | 0.9612 [0.9456, 0.9757] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/t_rule/overall/ci95/accuracy` |
| secondary: pre-registered threshold: tumor sensitivity | 0.9833 [0.9727, 0.9923] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/t_rule/overall/ci95/tumor_sensitivity` |
| secondary: pre-registered threshold: tumor specificity | 1.0000 [1.0000, 1.0000] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/t_rule/overall/ci95/tumor_specificity` |
| pre-registered threshold value t | 0.9690 | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rule_thresholds/t_rule` |
| ECE before temperature scaling | 0.0422 | `reports/metrics/p3_eval_internal_test.json` | `/metrics/ece/uncalibrated` |
| ECE after temperature scaling | 0.0205 [0.0163, 0.0308] | `reports/metrics/p3_eval_internal_test.json` | `/metrics/rules/threshold/overall/ci95/ece` |

### official — paper-comparable, leakage-affected: 56.6% near-duplicates

Comparable with the paper only.

| quantity | value | file | key |
|---|---|---|---|
| set label | official — paper-comparable, leakage-affected: 56.6% near-duplicates | `reports/metrics/p3_eval_official.json` | `/metrics/set_label` |
| images | 1000 | `reports/metrics/p3_eval_official.json` | `/metrics/n` |
| official test images with a near-duplicate in official train (%) | 56.6000 | `reports/metrics/p1_dup_threshold_decision.json` | `/metrics/leakage_at_0.98/overall/nn_rule_train_match/pct` |
| primary (A15 rule): macro-F1 (4-class) | 0.9702 [0.9579, 0.9812] | `reports/metrics/p3_eval_official.json` | `/metrics/rules/threshold/overall/ci95/macro_f1` |
| primary (A15 rule): balanced accuracy | 0.9692 [0.9559, 0.9811] | `reports/metrics/p3_eval_official.json` | `/metrics/rules/threshold/overall/ci95/balanced_accuracy` |
| primary (A15 rule): accuracy | 0.9690 [0.9564, 0.9808] | `reports/metrics/p3_eval_official.json` | `/metrics/rules/threshold/overall/ci95/accuracy` |
| primary (A15 rule): tumor sensitivity | 0.9965 [0.9918, 1.0000] | `reports/metrics/p3_eval_official.json` | `/metrics/rules/threshold/overall/ci95/tumor_sensitivity` |
| primary (A15 rule): tumor specificity | 0.9714 [0.9346, 1.0000] | `reports/metrics/p3_eval_official.json` | `/metrics/rules/threshold/overall/ci95/tumor_specificity` |
| ECE before temperature scaling | 0.0389 | `reports/metrics/p3_eval_official.json` | `/metrics/ece/uncalibrated` |
| ECE after temperature scaling | 0.0121 [0.0097, 0.0235] | `reports/metrics/p3_eval_official.json` | `/metrics/rules/threshold/overall/ci95/ece` |

### clean_t1 (sensitivity analysis)

Sensitivity analysis.

| quantity | value | file | key |
|---|---|---|---|
| set label | clean_t1 (sensitivity analysis) | `reports/metrics/p3_eval_clean_t1.json` | `/metrics/set_label` |
| images | 424 | `reports/metrics/p3_eval_clean_t1.json` | `/metrics/n` |
| primary (A15 rule): macro-F1 (4-class) | 0.9282 [0.8809, 0.9636] | `reports/metrics/p3_eval_clean_t1.json` | `/metrics/rules/threshold/overall/ci95/macro_f1` |
| primary (A15 rule): balanced accuracy | 0.9374 [0.8847, 0.9797] | `reports/metrics/p3_eval_clean_t1.json` | `/metrics/rules/threshold/overall/ci95/balanced_accuracy` |
| primary (A15 rule): accuracy | 0.9693 [0.9499, 0.9858] | `reports/metrics/p3_eval_clean_t1.json` | `/metrics/rules/threshold/overall/ci95/accuracy` |
| primary (A15 rule): tumor sensitivity | 0.9966 [0.9884, 1.0000] | `reports/metrics/p3_eval_clean_t1.json` | `/metrics/rules/threshold/overall/ci95/tumor_sensitivity` |
| primary (A15 rule): tumor specificity | 1.0000 [1.0000, 1.0000] | `reports/metrics/p3_eval_clean_t1.json` | `/metrics/rules/threshold/overall/ci95/tumor_specificity` |
| ECE before temperature scaling | 0.0420 | `reports/metrics/p3_eval_clean_t1.json` | `/metrics/ece/uncalibrated` |
| ECE after temperature scaling | 0.0135 [0.0106, 0.0320] | `reports/metrics/p3_eval_clean_t1.json` | `/metrics/rules/threshold/overall/ci95/ece` |

### clean_t2 (sensitivity analysis)

Sensitivity analysis.

| quantity | value | file | key |
|---|---|---|---|
| set label | clean_t2 (sensitivity analysis) | `reports/metrics/p3_eval_clean_t2.json` | `/metrics/set_label` |
| images | 294 | `reports/metrics/p3_eval_clean_t2.json` | `/metrics/n` |
| primary (A15 rule): macro-F1 (4-class) | 0.9003 [0.8357, 0.9557] | `reports/metrics/p3_eval_clean_t2.json` | `/metrics/rules/threshold/overall/ci95/macro_f1` |
| primary (A15 rule): balanced accuracy | 0.9212 [0.8613, 0.9748] | `reports/metrics/p3_eval_clean_t2.json` | `/metrics/rules/threshold/overall/ci95/balanced_accuracy` |
| primary (A15 rule): accuracy | 0.9558 [0.9298, 0.9797] | `reports/metrics/p3_eval_clean_t2.json` | `/metrics/rules/threshold/overall/ci95/accuracy` |
| primary (A15 rule): tumor sensitivity | 0.9947 [0.9835, 1.0000] | `reports/metrics/p3_eval_clean_t2.json` | `/metrics/rules/threshold/overall/ci95/tumor_sensitivity` |
| primary (A15 rule): tumor specificity | 1.0000 [1.0000, 1.0000] | `reports/metrics/p3_eval_clean_t2.json` | `/metrics/rules/threshold/overall/ci95/tumor_specificity` |
| ECE before temperature scaling | 0.0408 | `reports/metrics/p3_eval_clean_t2.json` | `/metrics/ece/uncalibrated` |
| ECE after temperature scaling | 0.0134 [0.0133, 0.0397] | `reports/metrics/p3_eval_clean_t2.json` | `/metrics/rules/threshold/overall/ci95/ece` |

### Validation (dev fold 0) — selection data, not a test result

| quantity | value | file | key |
|---|---|---|---|
| primary (A15 rule): macro-F1 (4-class) | 0.9653 [0.9432, 0.9831] | `reports/metrics/P3-CLS-006_val_a15.json` | `/metrics/rules/threshold/overall/ci95/macro_f1` |
| primary (A15 rule): balanced accuracy | 0.9651 [0.9450, 0.9833] | `reports/metrics/P3-CLS-006_val_a15.json` | `/metrics/rules/threshold/overall/ci95/balanced_accuracy` |
| primary (A15 rule): accuracy | 0.9643 [0.9423, 0.9825] | `reports/metrics/P3-CLS-006_val_a15.json` | `/metrics/rules/threshold/overall/ci95/accuracy` |
| primary (A15 rule): tumor sensitivity | 1.0000 [1.0000, 1.0000] | `reports/metrics/P3-CLS-006_val_a15.json` | `/metrics/rules/threshold/overall/ci95/tumor_sensitivity` |
| primary (A15 rule): tumor specificity | 0.9812 [0.9381, 1.0000] | `reports/metrics/P3-CLS-006_val_a15.json` | `/metrics/rules/threshold/overall/ci95/tumor_specificity` |
| ECE before temperature scaling | 0.0327 | `reports/metrics/p3_calibration.json` | `/metrics/ece_before` |
| ECE after temperature scaling (T fitted on these rows) | 0.0112 | `reports/metrics/p3_calibration.json` | `/metrics/ece_after` |

## b. Baseline ladder

### internal_test (headline, D-018)

Order: majority → scale-only → thumbnail → logistic regression → small CNN → ResNet50 (baselines use argmax).

| quantity | value | file | key |
|---|---|---|---|
| majority (P3-BAS-001): macro-F1 | 0.1140 [0.0963, 0.1309] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/0/sets/internal_test/macro_f1` |
| majority (P3-BAS-001): balanced accuracy | 0.2500 [0.2500, 0.2500] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/0/sets/internal_test/balanced_accuracy` |
| scale-only probe (P3-BAS-003): macro-F1 | 0.5292 [0.4798, 0.5795] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/1/sets/internal_test/macro_f1` |
| scale-only probe (P3-BAS-003): balanced accuracy | 0.5337 [0.4833, 0.5830] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/1/sets/internal_test/balanced_accuracy` |
| 8x8 thumbnail probe (P3-BAS-005): macro-F1 | 0.8574 [0.8248, 0.8851] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/2/sets/internal_test/macro_f1` |
| 8x8 thumbnail probe (P3-BAS-005): balanced accuracy | 0.8563 [0.8244, 0.8848] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/2/sets/internal_test/balanced_accuracy` |
| logistic regression 32x32 (P3-BAS-006): macro-F1 | 0.7802 [0.7389, 0.8156] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/3/sets/internal_test/macro_f1` |
| logistic regression 32x32 (P3-BAS-006): balanced accuracy | 0.7806 [0.7401, 0.8164] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/3/sets/internal_test/balanced_accuracy` |
| small CNN (P3-BAS-007): macro-F1 | 0.9159 [0.8929, 0.9373] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/4/sets/internal_test/macro_f1` |
| small CNN (P3-BAS-007): balanced accuracy | 0.9130 [0.8886, 0.9356] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/4/sets/internal_test/balanced_accuracy` |
| final classifier, primary (A15, t = 0.5) (P3-CLS-006): macro-F1 | 0.9712 [0.9582, 0.9831] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/5/sets/internal_test/macro_f1` |
| final classifier, primary (A15, t = 0.5) (P3-CLS-006): balanced accuracy | 0.9714 [0.9586, 0.9831] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/5/sets/internal_test/balanced_accuracy` |
| final classifier, argmax (P3-CLS-006): macro-F1 | 0.9712 [0.9582, 0.9831] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/6/sets/internal_test/macro_f1` |
| final classifier, argmax (P3-CLS-006): balanced accuracy | 0.9714 [0.9586, 0.9831] | `reports/metrics/p3_baseline_vs_final.json` | `/metrics/rows/6/sets/internal_test/balanced_accuracy` |

### 5-fold grouped CV on dev, ResNet50 recipe, argmax (mean ± std)

| quantity | value | file | key |
|---|---|---|---|
| macro-F1 | 0.9728 ± 0.0077 | `reports/metrics/p3_cv5_resnet50.json` | `/metrics/summary_all_5_folds/val_macro_f1/mean` `/metrics/summary_all_5_folds/val_macro_f1/std` |
| balanced accuracy | 0.9728 ± 0.0077 | `reports/metrics/p3_cv5_resnet50.json` | `/metrics/summary_all_5_folds/val_balanced_accuracy/mean` `/metrics/summary_all_5_folds/val_balanced_accuracy/std` |
| accuracy | 0.9719 ± 0.0081 | `reports/metrics/p3_cv5_resnet50.json` | `/metrics/summary_all_5_folds/val_accuracy/mean` `/metrics/summary_all_5_folds/val_accuracy/std` |
| tumor sensitivity | 0.9994 ± 0.0009 | `reports/metrics/p3_cv5_resnet50.json` | `/metrics/summary_all_5_folds/tumor_sensitivity/mean` `/metrics/summary_all_5_folds/tumor_sensitivity/std` |
| tumor specificity | 0.9888 ± 0.0136 | `reports/metrics/p3_cv5_resnet50.json` | `/metrics/summary_all_5_folds/tumor_specificity/mean` `/metrics/summary_all_5_folds/tumor_specificity/std` |

## c. Plane classifier P3-PLN-002

### internal_test (headline, D-018)

| quantity | value | file | key |
|---|---|---|---|
| images (noisy-label images excluded) | 973 | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/internal_test/n` |
| accuracy | 0.9990 [0.9967, 1.0000] | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/internal_test/ci95/accuracy` |
| macro-F1 | 0.9990 [0.9966, 1.0000] | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/internal_test/ci95/macro_f1` |
| noisy-label images, reported separately | 6 | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/internal_test/label_noisy/n` |

### official — paper-comparable, leakage-affected: 56.6% near-duplicates

| quantity | value | file | key |
|---|---|---|---|
| images (noisy-label images excluded) | 991 | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/official/n` |
| accuracy | 0.9970 [0.9929, 1.0000] | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/official/ci95/accuracy` |
| macro-F1 | 0.9968 [0.9926, 1.0000] | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/official/ci95/macro_f1` |
| noisy-label images, reported separately | 9 | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/official/label_noisy/n` |

### clean_t1 (sensitivity analysis)

| quantity | value | file | key |
|---|---|---|---|
| images (noisy-label images excluded) | 424 | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/clean_t1/n` |
| accuracy | 0.9929 [0.9831, 1.0000] | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/clean_t1/ci95/accuracy` |
| macro-F1 | 0.9927 [0.9823, 1.0000] | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/clean_t1/ci95/macro_f1` |
| noisy-label images, reported separately | 0 | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/clean_t1/label_noisy/n` |

### clean_t2 (sensitivity analysis)

| quantity | value | file | key |
|---|---|---|---|
| images (noisy-label images excluded) | 294 | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/clean_t2/n` |
| accuracy | 0.9898 [0.9764, 1.0000] | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/clean_t2/ci95/accuracy` |
| macro-F1 | 0.9897 [0.9760, 1.0000] | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/clean_t2/ci95/macro_f1` |
| noisy-label images, reported separately | 0 | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/clean_t2/label_noisy/n` |

### dev fold-0 validation

| quantity | value | file | key |
|---|---|---|---|
| images (noisy-label images excluded) | 783 | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/val/n` |
| accuracy | 0.9974 [0.9932, 1.0000] | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/val/ci95/accuracy` |
| macro-F1 | 0.9975 [0.9934, 1.0000] | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/val/ci95/macro_f1` |
| noisy-label images, reported separately | 1 | `reports/metrics/p3_plane_eval.json` | `/metrics/sections/val/label_noisy/n` |

## d. Segmentation P4-SEG-005 (U-Net)

### internal_test (headline, D-018)

Dice and IoU are per image, foreground only, on tumor images.

| quantity | value | file | key |
|---|---|---|---|
| tumor images | 779 | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/tumor/overall/n` |
| Dice mean | 0.8611 [0.8427, 0.8757] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/overall/mean_dice` |
| Dice median | 0.9179 [0.9097, 0.9264] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/overall/median_dice` |
| IoU mean | 0.7835 [0.7634, 0.7997] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/overall/mean_iou` |
| IoU median | 0.8483 [0.8343, 0.8629] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/overall/median_iou` |
| gl: Dice mean | 0.7708 [0.7201, 0.8112] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/mean_dice` |
| gl: Dice median | 0.8490 [0.8193, 0.8763] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/median_dice` |
| gl: IoU mean | 0.6737 [0.6255, 0.7164] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/mean_iou` |
| gl: IoU median | 0.7376 [0.6940, 0.7798] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/median_iou` |
| me: Dice mean | 0.9197 [0.9020, 0.9347] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/mean_dice` |
| me: Dice median | 0.9502 [0.9416, 0.9551] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/median_dice` |
| me: IoU mean | 0.8654 [0.8458, 0.8840] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/mean_iou` |
| me: IoU median | 0.9051 [0.8897, 0.9141] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/median_iou` |
| pi: Dice mean | 0.8797 [0.8643, 0.8936] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/mean_dice` |
| pi: Dice median | 0.9106 [0.8964, 0.9223] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/median_dice` |
| pi: IoU mean | 0.7966 [0.7749, 0.8167] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/mean_iou` |
| pi: IoU median | 0.8359 [0.8122, 0.8559] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/median_iou` |
| no-tumor images with a false mask | 2 / 200 | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/no_tumor/overall/n_fp` `/metrics/rows/primary/no_tumor/overall/n` |
| no-tumor false-mask rate | 0.0100 [0.0000, 0.0255] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/primary/ci95/no_tumor/overall/fp_rate` |
| transparency, min-area 0: Dice mean | 0.8605 [0.8421, 0.8750] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/min_area_0/ci95/tumor/overall/mean_dice` |
| transparency, min-area 0: IoU mean | 0.7825 [0.7626, 0.7987] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/min_area_0/ci95/tumor/overall/mean_iou` |
| transparency, min-area 0: no-tumor images with a false mask | 2 / 200 | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/rows/min_area_0/no_tumor/overall/n_fp` `/metrics/rows/min_area_0/no_tumor/overall/n` |

### official — paper-comparable, leakage-affected: 56.6% near-duplicates

Dice and IoU are per image, foreground only, on tumor images.

| quantity | value | file | key |
|---|---|---|---|
| tumor images | 860 | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/tumor/overall/n` |
| Dice mean | 0.8534 [0.8394, 0.8659] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/overall/mean_dice` |
| Dice median | 0.9249 [0.9185, 0.9306] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/overall/median_dice` |
| IoU mean | 0.7798 [0.7645, 0.7942] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/overall/mean_iou` |
| IoU median | 0.8604 [0.8493, 0.8702] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/overall/median_iou` |
| gl: Dice mean | 0.7386 [0.7011, 0.7727] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/mean_dice` |
| gl: Dice median | 0.8687 [0.8275, 0.8852] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/median_dice` |
| gl: IoU mean | 0.6490 [0.6109, 0.6841] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/mean_iou` |
| gl: IoU median | 0.7678 [0.7058, 0.7940] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/median_iou` |
| me: Dice mean | 0.9355 [0.9253, 0.9430] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/mean_dice` |
| me: Dice median | 0.9562 [0.9516, 0.9593] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/median_dice` |
| me: IoU mean | 0.8862 [0.8730, 0.8970] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/mean_iou` |
| me: IoU median | 0.9160 [0.9076, 0.9218] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/median_iou` |
| pi: Dice mean | 0.8669 [0.8519, 0.8800] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/mean_dice` |
| pi: Dice median | 0.9096 [0.9008, 0.9194] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/median_dice` |
| pi: IoU mean | 0.7819 [0.7631, 0.7996] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/mean_iou` |
| pi: IoU median | 0.8341 [0.8195, 0.8509] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/median_iou` |
| no-tumor images with a false mask | 1 / 140 | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/no_tumor/overall/n_fp` `/metrics/rows/primary/no_tumor/overall/n` |
| no-tumor false-mask rate | 0.0071 [0.0000, 0.0226] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/primary/ci95/no_tumor/overall/fp_rate` |
| transparency, min-area 0: Dice mean | 0.8530 [0.8391, 0.8654] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/min_area_0/ci95/tumor/overall/mean_dice` |
| transparency, min-area 0: IoU mean | 0.7790 [0.7638, 0.7934] | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/min_area_0/ci95/tumor/overall/mean_iou` |
| transparency, min-area 0: no-tumor images with a false mask | 1 / 140 | `reports/metrics/p4_seg_eval_official.json` | `/metrics/rows/min_area_0/no_tumor/overall/n_fp` `/metrics/rows/min_area_0/no_tumor/overall/n` |

### clean_t1 (sensitivity analysis)

Dice and IoU are per image, foreground only, on tumor images.

| quantity | value | file | key |
|---|---|---|---|
| tumor images | 290 | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/tumor/overall/n` |
| Dice mean | 0.7596 [0.7281, 0.7913] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/overall/mean_dice` |
| Dice median | 0.8683 [0.8429, 0.8865] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/overall/median_dice` |
| IoU mean | 0.6690 [0.6361, 0.7017] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/overall/mean_iou` |
| IoU median | 0.7673 [0.7284, 0.7962] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/overall/median_iou` |
| gl: Dice mean | 0.7058 [0.6611, 0.7499] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/mean_dice` |
| gl: Dice median | 0.8386 [0.7771, 0.8716] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/median_dice` |
| gl: IoU mean | 0.6134 [0.5702, 0.6575] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/mean_iou` |
| gl: IoU median | 0.7221 [0.6355, 0.7725] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/median_iou` |
| me: Dice mean | 0.8871 [0.8381, 0.9281] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/mean_dice` |
| me: Dice median | 0.9253 [0.8776, 0.9580] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/median_dice` |
| me: IoU mean | 0.8125 [0.7465, 0.8701] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/mean_iou` |
| me: IoU median | 0.8610 [0.7819, 0.9194] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/median_iou` |
| pi: Dice mean | 0.8443 [0.8043, 0.8789] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/mean_dice` |
| pi: Dice median | 0.8922 [0.8474, 0.9161] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/median_dice` |
| pi: IoU mean | 0.7528 [0.7029, 0.7961] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/mean_iou` |
| pi: IoU median | 0.8053 [0.7352, 0.8453] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/median_iou` |
| no-tumor images with a false mask | 0 / 134 | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/no_tumor/overall/n_fp` `/metrics/rows/primary/no_tumor/overall/n` |
| no-tumor false-mask rate | 0.0000 [0.0000, 0.0000] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/primary/ci95/no_tumor/overall/fp_rate` |
| transparency, min-area 0: Dice mean | 0.7594 [0.7278, 0.7911] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/min_area_0/ci95/tumor/overall/mean_dice` |
| transparency, min-area 0: IoU mean | 0.6683 [0.6354, 0.7008] | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/min_area_0/ci95/tumor/overall/mean_iou` |
| transparency, min-area 0: no-tumor images with a false mask | 0 / 134 | `reports/metrics/p4_seg_eval_clean_t1.json` | `/metrics/rows/min_area_0/no_tumor/overall/n_fp` `/metrics/rows/min_area_0/no_tumor/overall/n` |

### clean_t2 (sensitivity analysis)

Dice and IoU are per image, foreground only, on tumor images.

| quantity | value | file | key |
|---|---|---|---|
| tumor images | 189 | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/tumor/overall/n` |
| Dice mean | 0.7436 [0.7001, 0.7854] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/overall/mean_dice` |
| Dice median | 0.8536 [0.8301, 0.8779] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/overall/median_dice` |
| IoU mean | 0.6514 [0.6100, 0.6942] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/overall/mean_iou` |
| IoU median | 0.7446 [0.7096, 0.7824] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/overall/median_iou` |
| gl: Dice mean | 0.7049 [0.6515, 0.7529] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/mean_dice` |
| gl: Dice median | 0.8323 [0.7462, 0.8697] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/median_dice` |
| gl: IoU mean | 0.6112 [0.5596, 0.6589] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/mean_iou` |
| gl: IoU median | 0.7129 [0.5952, 0.7694] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/gl/median_iou` |
| me: Dice mean | 0.8805 [0.8315, 0.9245] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/mean_dice` |
| me: Dice median | 0.9236 [0.8734, 0.9368] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/median_dice` |
| me: IoU mean | 0.8024 [0.7344, 0.8640] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/mean_iou` |
| me: IoU median | 0.8581 [0.7752, 0.8810] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/me/median_iou` |
| pi: Dice mean | 0.8685 [0.8428, 0.8934] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/mean_dice` |
| pi: Dice median | 0.8627 [0.8355, 0.9122] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/median_dice` |
| pi: IoU mean | 0.7715 [0.7324, 0.8099] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/mean_iou` |
| pi: IoU median | 0.7587 [0.7175, 0.8385] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/tumor/per_class/pi/median_iou` |
| no-tumor images with a false mask | 0 / 105 | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/no_tumor/overall/n_fp` `/metrics/rows/primary/no_tumor/overall/n` |
| no-tumor false-mask rate | 0.0000 [0.0000, 0.0000] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/primary/ci95/no_tumor/overall/fp_rate` |
| transparency, min-area 0: Dice mean | 0.7430 [0.6994, 0.7850] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/min_area_0/ci95/tumor/overall/mean_dice` |
| transparency, min-area 0: IoU mean | 0.6504 [0.6090, 0.6928] | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/min_area_0/ci95/tumor/overall/mean_iou` |
| transparency, min-area 0: no-tumor images with a false mask | 0 / 105 | `reports/metrics/p4_seg_eval_clean_t2.json` | `/metrics/rows/min_area_0/no_tumor/overall/n_fp` `/metrics/rows/min_area_0/no_tumor/overall/n` |

### BRISC-style weighted mIoU on the official test (× 100), against the BRISC U-Net

official — paper-comparable, leakage-affected. Reading (D-013/A17): "comparable or slightly above, not like-for-like".

| quantity | value | file | key |
|---|---|---|---|
| BRISC U-Net weighted mIoU (paper) | 75.7000 | `reports/metrics/p4_brisc_comparison.json` | `/metrics/official_vs_brisc/brisc_unet` |
| ours, per image | 77.9766 [76.4477, 79.4227] | `reports/metrics/p4_brisc_comparison.json` | `/metrics/official_vs_brisc/primary/per_image/ours` |
| ours minus BRISC, per image | 2.2766 | `reports/metrics/p4_brisc_comparison.json` | `/metrics/official_vs_brisc/primary/per_image/difference_ours_minus_brisc` |
| ours, pooled pixels | 78.9407 [76.9669, 80.8414] | `reports/metrics/p4_brisc_comparison.json` | `/metrics/official_vs_brisc/primary/pooled_pixel/ours` |
| ours minus BRISC, pooled pixels | 3.2407 | `reports/metrics/p4_brisc_comparison.json` | `/metrics/official_vs_brisc/primary/pooled_pixel/difference_ours_minus_brisc` |

### Validation (dev fold 0), min-area 0 — selection data

| quantity | value | file | key |
|---|---|---|---|
| Dice mean | 0.8571 | `reports/metrics/P4-SEG-005_val_seg.json` | `/metrics/raw/tumor/overall/dice/mean` |
| IoU mean | 0.7779 | `reports/metrics/P4-SEG-005_val_seg.json` | `/metrics/raw/tumor/overall/iou/mean` |

## e. Pipeline: A15 gate → U-Net

### internal_test (headline, D-018)

A tumor the classifier misses counts as Dice 0.

| quantity | value | file | key |
|---|---|---|---|
| Dice mean | 0.8586 [0.8392, 0.8735] | `reports/metrics/p4_pipeline_metrics.json` | `/metrics/rows/primary_A15/tumor/overall/stats/mean_dice` |
| Dice median | 0.9177 [0.9087, 0.9260] | `reports/metrics/p4_pipeline_metrics.json` | `/metrics/rows/primary_A15/tumor/overall/stats/median_dice` |
| useful masks (Dice ≥ 0.5), share | 0.9589 [0.9382, 0.9749] | `reports/metrics/p4_pipeline_metrics.json` | `/metrics/rows/primary_A15/tumor/overall/stats/useful_0.5` |
| useful masks (Dice ≥ 0.5), count | 747 / 779 | `reports/metrics/p4_pipeline_metrics.json` | `/metrics/rows/primary_A15/tumor/overall/counts/useful_0.5` `/metrics/rows/primary_A15/tumor/overall/n` |
| no-tumor images with a false mask | 1 / 200 | `reports/metrics/p4_pipeline_metrics.json` | `/metrics/rows/primary_A15/no_tumor/k_false_mask` `/metrics/rows/primary_A15/no_tumor/n` |
| no-tumor false-mask rate | 0.0050 [0.0000, 0.0160] | `reports/metrics/p4_pipeline_metrics.json` | `/metrics/rows/primary_A15/no_tumor/rate` |
| lost tumors (missed or Dice < 0.5) | 32 | `reports/metrics/p4_pipeline_metrics.json` | `/metrics/lost_tumor_images/n` |
| lost tumors, cause classifier_miss | 2 | `reports/metrics/p4_pipeline_metrics.json` | `/metrics/lost_tumor_images/by_cause/classifier_miss` |
| lost tumors, cause unet_empty_mask | 5 | `reports/metrics/p4_pipeline_metrics.json` | `/metrics/lost_tumor_images/by_cause/unet_empty_mask` |
| lost tumors, cause unet_low_overlap | 17 | `reports/metrics/p4_pipeline_metrics.json` | `/metrics/lost_tumor_images/by_cause/unet_low_overlap` |
| lost tumors, cause unet_no_overlap | 8 | `reports/metrics/p4_pipeline_metrics.json` | `/metrics/lost_tumor_images/by_cause/unet_no_overlap` |

## f. Location description (P5)

### internal_test (headline, D-018): text from predicted mask vs text from ground-truth mask

| quantity | value | file | key |
|---|---|---|---|
| all tumors: images compared | 774 / 779 | `reports/metrics/p5_location_agreement.json` | `/metrics/rows/primary/overall/n_compared` `/metrics/rows/primary/overall/n_images` |
| all tumors: side agreement | 0.9493 [0.9243, 0.9700] | `reports/metrics/p5_location_agreement.json` | `/metrics/rows/primary/overall/agreement/side/share` |
| all tumors: central vs peripheral agreement | 0.9535 [0.9317, 0.9706] | `reports/metrics/p5_location_agreement.json` | `/metrics/rows/primary/overall/agreement/centrality/share` |
| all tumors: vertical agreement | 0.9561 [0.9364, 0.9716] | `reports/metrics/p5_location_agreement.json` | `/metrics/rows/primary/overall/agreement/vertical/share` |
| all tumors: all three agreement | 0.9083 [0.8800, 0.9321] | `reports/metrics/p5_location_agreement.json` | `/metrics/rows/primary/overall/agreement/joint/share` |
| glioma: images compared | 226 / 229 | `reports/metrics/p5_location_agreement.json` | `/metrics/rows/primary/per_class/gl/n_compared` `/metrics/rows/primary/per_class/gl/n_images` |
| glioma: side agreement | 0.9181 [0.8696, 0.9583] | `reports/metrics/p5_location_agreement.json` | `/metrics/rows/primary/per_class/gl/agreement/side/share` |
| glioma: central vs peripheral agreement | 0.8982 [0.8377, 0.9476] | `reports/metrics/p5_location_agreement.json` | `/metrics/rows/primary/per_class/gl/agreement/centrality/share` |
| glioma: vertical agreement | 0.9159 [0.8694, 0.9553] | `reports/metrics/p5_location_agreement.json` | `/metrics/rows/primary/per_class/gl/agreement/vertical/share` |
| glioma: all three agreement | 0.8274 [0.7636, 0.8833] | `reports/metrics/p5_location_agreement.json` | `/metrics/rows/primary/per_class/gl/agreement/joint/share` |

## g. Grad-CAM vs masks (P5-XAI-003, layer4, bf16)

### internal_test (headline, D-018), tumor images

"Centre" = brain-centre point; Gaussian sigma = 0.5 brain radius; uniform = flat map over the brain.

| quantity | value | file | key |
|---|---|---|---|
| all: images | 779 | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/overall/n` |
| all: pointing strict, Grad-CAM | 0.3042 [0.2617, 0.3491] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/overall/cam/pointing_strict` |
| all: pointing strict, centre baseline | 0.1515 [0.0960, 0.2100] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/overall/baselines/centre_point/pointing_strict` |
| all: pointing strict, uniform baseline | 0.0289 [0.0259, 0.0321] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/overall/baselines/uniform_brain/pointing_strict` |
| all: pointing 15 px, Grad-CAM | 0.6098 [0.5628, 0.6566] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/overall/cam/pointing_15px` |
| all: pointing 15 px, centre baseline | 0.4480 [0.3888, 0.5078] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/overall/baselines/centre_point/pointing_15px` |
| all: pointing 15 px, uniform baseline | 0.0867 [0.0815, 0.0924] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/overall/baselines/uniform_brain/pointing_15px` |
| all: energy in mask, Grad-CAM | 0.1178 [0.1057, 0.1322] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/overall/cam/energy` |
| all: energy in mask, Gaussian baseline | 0.0448 [0.0408, 0.0494] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/overall/baselines/gaussian_0.5r/energy` |
| all: energy in mask, uniform baseline | 0.0289 [0.0259, 0.0321] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/overall/baselines/uniform_brain/energy` |
| all: pointing strict, Grad-CAM minus centre | 0.1528 [0.0803, 0.2293] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/overall/paired_difference_cam_minus/centre_point/pointing_strict` |
| gl: images | 229 | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/gl/n` |
| gl: pointing strict, Grad-CAM | 0.2183 [0.1673, 0.2744] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/gl/cam/pointing_strict` |
| gl: pointing strict, centre baseline | 0.0742 [0.0413, 0.1126] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/gl/baselines/centre_point/pointing_strict` |
| gl: pointing strict, uniform baseline | 0.0384 [0.0325, 0.0454] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/gl/baselines/uniform_brain/pointing_strict` |
| gl: pointing 15 px, Grad-CAM | 0.4585 [0.3934, 0.5288] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/gl/cam/pointing_15px` |
| gl: pointing 15 px, centre baseline | 0.3013 [0.2304, 0.3812] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/gl/baselines/centre_point/pointing_15px` |
| gl: pointing 15 px, uniform baseline | 0.1057 [0.0957, 0.1170] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/gl/baselines/uniform_brain/pointing_15px` |
| gl: energy in mask, Grad-CAM | 0.0986 [0.0846, 0.1138] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/gl/cam/energy` |
| gl: energy in mask, Gaussian baseline | 0.0561 [0.0475, 0.0659] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/gl/baselines/gaussian_0.5r/energy` |
| gl: energy in mask, uniform baseline | 0.0384 [0.0325, 0.0454] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/gl/baselines/uniform_brain/energy` |
| gl: pointing strict, Grad-CAM minus centre | 0.1441 [0.0762, 0.2094] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/gl/paired_difference_cam_minus/centre_point/pointing_strict` |
| me: images | 261 | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/me/n` |
| me: pointing strict, Grad-CAM | 0.5211 [0.4377, 0.6029] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/me/cam/pointing_strict` |
| me: pointing strict, centre baseline | 0.0460 [0.0124, 0.0888] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/me/baselines/centre_point/pointing_strict` |
| me: pointing strict, uniform baseline | 0.0364 [0.0314, 0.0412] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/me/baselines/uniform_brain/pointing_strict` |
| me: pointing 15 px, Grad-CAM | 0.8161 [0.7481, 0.8737] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/me/cam/pointing_15px` |
| me: pointing 15 px, centre baseline | 0.2452 [0.1630, 0.3334] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/me/baselines/centre_point/pointing_15px` |
| me: pointing 15 px, uniform baseline | 0.0993 [0.0910, 0.1074] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/me/baselines/uniform_brain/pointing_15px` |
| me: energy in mask, Grad-CAM | 0.1956 [0.1734, 0.2180] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/me/cam/energy` |
| me: energy in mask, Gaussian baseline | 0.0495 [0.0418, 0.0570] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/me/baselines/gaussian_0.5r/energy` |
| me: energy in mask, uniform baseline | 0.0364 [0.0314, 0.0412] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/me/baselines/uniform_brain/energy` |
| me: pointing strict, Grad-CAM minus centre | 0.4751 [0.3934, 0.5548] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/me/paired_difference_cam_minus/centre_point/pointing_strict` |
| pi: images | 289 | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/pi/n` |
| pi: pointing strict, Grad-CAM | 0.1765 [0.1259, 0.2376] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/pi/cam/pointing_strict` |
| pi: pointing strict, centre baseline | 0.3080 [0.1894, 0.4433] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/pi/baselines/centre_point/pointing_strict` |
| pi: pointing strict, uniform baseline | 0.0146 [0.0127, 0.0169] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/pi/baselines/uniform_brain/pointing_strict` |
| pi: pointing 15 px, Grad-CAM | 0.5433 [0.4535, 0.6288] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/pi/cam/pointing_15px` |
| pi: pointing 15 px, centre baseline | 0.7474 [0.6477, 0.8462] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/pi/baselines/centre_point/pointing_15px` |
| pi: pointing 15 px, uniform baseline | 0.0603 [0.0559, 0.0656] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/pi/baselines/uniform_brain/pointing_15px` |
| pi: energy in mask, Grad-CAM | 0.0629 [0.0535, 0.0734] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/pi/cam/energy` |
| pi: energy in mask, Gaussian baseline | 0.0316 [0.0273, 0.0367] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/pi/baselines/gaussian_0.5r/energy` |
| pi: energy in mask, uniform baseline | 0.0146 [0.0127, 0.0169] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/pi/baselines/uniform_brain/energy` |
| pi: pointing strict, Grad-CAM minus centre | -0.1315 [-0.2599, -0.0174] | `reports/metrics/p5_gradcam_eval.json` | `/metrics/rows/layer4_bf16/per_class/pi/paired_difference_cam_minus/centre_point/pointing_strict` |

### internal_test, no-tumor images: where the attention goes

| quantity | value | file | key |
|---|---|---|---|
| images | 200 | `reports/metrics/p5_notumor_attention.json` | `/metrics/headline/no_tumor/n` |
| head interior: share of CAM energy | 0.9294 [0.9217, 0.9360] | `reports/metrics/p5_notumor_attention.json` | `/metrics/headline/no_tumor/energy_share/head_interior` |
| head interior: share of area | 0.5308 [0.5127, 0.5458] | `reports/metrics/p5_notumor_attention.json` | `/metrics/headline/no_tumor/area_share/head_interior` |
| edge ring + background: share of CAM energy | 0.0706 [0.0640, 0.0783] | `reports/metrics/p5_notumor_attention.json` | `/metrics/headline/no_tumor/energy_share/edge_plus_background` |
| edge ring + background: share of area | 0.4692 [0.4542, 0.4873] | `reports/metrics/p5_notumor_attention.json` | `/metrics/headline/no_tumor/area_share/edge_plus_background` |

## h. Shortcut checks

### internal_test: scale-only probe (original crop size only, P3-BAS-003)

| quantity | value | file | key |
|---|---|---|---|
| macro-F1 (4-class) | 0.5292 [0.4798, 0.5795] | `reports/metrics/p3_shortcut_checks.json` | `/metrics/scale_only_probe_internal_test/macro_f1` |
| balanced accuracy | 0.5337 [0.4833, 0.5830] | `reports/metrics/p3_shortcut_checks.json` | `/metrics/scale_only_probe_internal_test/balanced_accuracy` |
| accuracy | 0.5342 [0.4828, 0.5866] | `reports/metrics/p3_shortcut_checks.json` | `/metrics/scale_only_probe_internal_test/accuracy` |
| tumor sensitivity | 0.9114 [0.8573, 0.9496] | `reports/metrics/p3_shortcut_checks.json` | `/metrics/scale_only_probe_internal_test/tumor_sensitivity` |
| tumor specificity | 0.6300 [0.5294, 0.7392] | `reports/metrics/p3_shortcut_checks.json` | `/metrics/scale_only_probe_internal_test/tumor_specificity` |

### internal_test: resolution counterfactual on tumor images the downscale changes

| quantity | value | file | key |
|---|---|---|---|
| classifier: images | 731 | `reports/metrics/p3_shortcut_checks.json` | `/metrics/counterfactual/rules/threshold/variants/A1/non_identity/overall/n` |
| classifier: flip rate to no-tumor | 0.0000 [0.0000, 0.0000] | `reports/metrics/p3_shortcut_checks.json` | `/metrics/counterfactual/rules/threshold/variants/A1/non_identity/overall/flip_rate` |
| classifier: images flipped to no-tumor (derived: flip rate × n) | 0 / 731 | `reports/metrics/p3_shortcut_checks.json` | `/metrics/counterfactual/rules/threshold/variants/A1/non_identity/overall/flip_rate` `/metrics/counterfactual/rules/threshold/variants/A1/non_identity/overall/n` `/metrics/counterfactual/rules/threshold/variants/A1/non_identity/overall/n_predicted_tumor_original` |
| classifier: mean change in P(no tumor) | 0.0005 [0.0002, 0.0008] | `reports/metrics/p3_shortcut_checks.json` | `/metrics/counterfactual/rules/threshold/variants/A1/non_identity/overall/delta_p_no` |
| segmenter: masks lost | 0 / 731 | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/counterfactual/primary/overall/n_became_empty` `/metrics/counterfactual/primary/overall/n` |
| segmenter: change in mean Dice | -0.0004 [-0.0016, 0.0009] | `reports/metrics/p4_seg_eval_internal_test.json` | `/metrics/counterfactual/primary/overall/delta_mean_dice` |

### Validation (dev fold 0): orientation counterfactual on tumor images (A19/A20)

Concentration = mean rise of P(no tumor) / mean loss of the true class; 0.33 would be an even spread.

| quantity | value | file | key |
|---|---|---|---|
| rot90cw: concentration on no-tumor | 0.9078 [0.8444, 0.9797] | `reports/metrics/p5_rotation_counterfactual_val.json` | `/metrics/transforms/rot90cw/tumor/concentration/index` |
| rot90cw: flips to no-tumor | 77 / 624 | `reports/metrics/p5_rotation_counterfactual_val.json` | `/metrics/transforms/rot90cw/tumor/n_flip_to_no` `/metrics/transforms/rot90cw/tumor/n_flip_denominator` |
| rot90ccw: concentration on no-tumor | 0.8579 [0.7769, 0.9524] | `reports/metrics/p5_rotation_counterfactual_val.json` | `/metrics/transforms/rot90ccw/tumor/concentration/index` |
| rot90ccw: flips to no-tumor | 51 / 624 | `reports/metrics/p5_rotation_counterfactual_val.json` | `/metrics/transforms/rot90ccw/tumor/n_flip_to_no` `/metrics/transforms/rot90ccw/tumor/n_flip_denominator` |
| rot180: concentration on no-tumor | 0.6915 [0.5733, 0.8899] | `reports/metrics/p5_rotation_counterfactual_val.json` | `/metrics/transforms/rot180/tumor/concentration/index` |
| rot180: flips to no-tumor | 18 / 624 | `reports/metrics/p5_rotation_counterfactual_val.json` | `/metrics/transforms/rot180/tumor/n_flip_to_no` `/metrics/transforms/rot180/tumor/n_flip_denominator` |
| vflip: concentration on no-tumor | 0.6983 [0.5783, 0.9030] | `reports/metrics/p5_rotation_counterfactual_val.json` | `/metrics/transforms/vflip/tumor/concentration/index` |
| vflip: flips to no-tumor | 14 / 624 | `reports/metrics/p5_rotation_counterfactual_val.json` | `/metrics/transforms/vflip/tumor/n_flip_to_no` `/metrics/transforms/vflip/tumor/n_flip_denominator` |
| hflip (control): concentration on no-tumor | 0.0041 [-0.5675, 0.1948] | `reports/metrics/p5_rotation_counterfactual_val.json` | `/metrics/transforms/hflip/tumor/concentration/index` |
| hflip (control): flips to no-tumor | 0 / 624 | `reports/metrics/p5_rotation_counterfactual_val.json` | `/metrics/transforms/hflip/tumor/n_flip_to_no` `/metrics/transforms/hflip/tumor/n_flip_denominator` |

### official, exploratory: by where the near-copy of a test image lives (split defined after the overall score was known)

official — paper-comparable, leakage-affected. Exploratory, not a pre-registered test.

| quantity | value | file | key |
|---|---|---|---|
| (a) partner among the model's training images: images | 372 | `reports/metrics/p3_eval_official.json` | `/metrics/leakage_by_partner_location/groups/in_model_training_rows/n` |
| (a) partner among the model's training images: accuracy (A15 rule) | 1.0000 [1.0000, 1.0000] | `reports/metrics/p3_eval_official.json` | `/metrics/leakage_by_partner_location/groups/in_model_training_rows/rules/threshold/accuracy` |
| (b) partner in fold-0 validation only: images | 85 | `reports/metrics/p3_eval_official.json` | `/metrics/leakage_by_partner_location/groups/else_in_fold0_val/n` |
| (b) partner in fold-0 validation only: accuracy (A15 rule) | 0.9412 [0.8721, 0.9885] | `reports/metrics/p3_eval_official.json` | `/metrics/leakage_by_partner_location/groups/else_in_fold0_val/rules/threshold/accuracy` |
| (c) partner in internal-test only: images | 106 | `reports/metrics/p3_eval_official.json` | `/metrics/leakage_by_partner_location/groups/else_in_internal_test/n` |
| (c) partner in internal-test only: accuracy (A15 rule) | 0.9245 [0.8636, 0.9714] | `reports/metrics/p3_eval_official.json` | `/metrics/leakage_by_partner_location/groups/else_in_internal_test/rules/threshold/accuracy` |
| (d) partner excluded or dropped only (counts only): images | 3 | `reports/metrics/p3_eval_official.json` | `/metrics/leakage_by_partner_location/groups/else_only_excluded_or_dropped/n` |
| (e) no train partner: images | 434 | `reports/metrics/p3_eval_official.json` | `/metrics/leakage_by_partner_location/groups/no_partner/n` |
| (e) no train partner: accuracy (A15 rule) | 0.9585 [0.9360, 0.9781] | `reports/metrics/p3_eval_official.json` | `/metrics/leakage_by_partner_location/groups/no_partner/rules/threshold/accuracy` |

Caveat: the two groups differ in class mix (glioma 45 / 372 with a copy vs 185 / 294 without; meningioma 182 / 372 vs 28 / 294), so the gap is not an exact measure of memorization.

## i. Data-quality findings

### Official test images with a near-duplicate in official train (NCC ≥ 0.98, 8 flips/rotations)

| quantity | value | file | key |
|---|---|---|---|
| overall: images | 566 / 1000 | `reports/metrics/p1_dup_threshold_decision.json` | `/metrics/leakage_at_0.98/overall/nn_rule_train_match/n` `/metrics/leakage_at_0.98/overall/nn_rule_train_match/denominator` |
| overall: percent | 56.6000 | `reports/metrics/p1_dup_threshold_decision.json` | `/metrics/leakage_at_0.98/overall/nn_rule_train_match/pct` |
| gl: images | 69 / 254 | `reports/metrics/p1_dup_threshold_decision.json` | `/metrics/leakage_at_0.98/per_class/gl/nn_rule_train_match/n` `/metrics/leakage_at_0.98/per_class/gl/nn_rule_train_match/denominator` |
| gl: percent | 27.1654 | `reports/metrics/p1_dup_threshold_decision.json` | `/metrics/leakage_at_0.98/per_class/gl/nn_rule_train_match/pct` |
| me: images | 278 / 306 | `reports/metrics/p1_dup_threshold_decision.json` | `/metrics/leakage_at_0.98/per_class/me/nn_rule_train_match/n` `/metrics/leakage_at_0.98/per_class/me/nn_rule_train_match/denominator` |
| me: percent | 90.8497 | `reports/metrics/p1_dup_threshold_decision.json` | `/metrics/leakage_at_0.98/per_class/me/nn_rule_train_match/pct` |
| pi: images | 219 / 300 | `reports/metrics/p1_dup_threshold_decision.json` | `/metrics/leakage_at_0.98/per_class/pi/nn_rule_train_match/n` `/metrics/leakage_at_0.98/per_class/pi/nn_rule_train_match/denominator` |
| pi: percent | 73.0000 | `reports/metrics/p1_dup_threshold_decision.json` | `/metrics/leakage_at_0.98/per_class/pi/nn_rule_train_match/pct` |
| no: images | 0 / 140 | `reports/metrics/p1_dup_threshold_decision.json` | `/metrics/leakage_at_0.98/per_class/no/nn_rule_train_match/n` `/metrics/leakage_at_0.98/per_class/no/nn_rule_train_match/denominator` |
| no: percent | 0.0000 | `reports/metrics/p1_dup_threshold_decision.json` | `/metrics/leakage_at_0.98/per_class/no/nn_rule_train_match/pct` |
| cause of the best train match: exact_byte_copy | 7 | `reports/metrics/p1_dup_pairs_random.json` | `/metrics/leaked_test_images_cause_of_best_train_match/all_566/exact_byte_copy` |
| cause of the best train match: pixel_identical_reencode | 94 | `reports/metrics/p1_dup_pairs_random.json` | `/metrics/leaked_test_images_cause_of_best_train_match/all_566/pixel_identical_reencode` |
| cause of the best train match: mirrored_or_rotated_copy | 462 | `reports/metrics/p1_dup_pairs_random.json` | `/metrics/leaked_test_images_cause_of_best_train_match/all_566/mirrored_or_rotated_copy` |
| cause of the best train match: same_pixels_different_file_properties | 0 | `reports/metrics/p1_dup_pairs_random.json` | `/metrics/leaked_test_images_cause_of_best_train_match/all_566/same_pixels_different_file_properties` |
| cause of the best train match: near_identical_identity_transform | 3 | `reports/metrics/p1_dup_pairs_random.json` | `/metrics/leaked_test_images_cause_of_best_train_match/all_566/near_identical_identity_transform` |

### CT images in a dataset described as MRI (visually confirmed, D-019 A10/A11)

| quantity | value | file | key |
|---|---|---|---|
| CT images in total | 67 | `reports/metrics/p2_ct_candidates.json` | `/metrics/closure/n_confirmed_total` |
| split/class test/me | 3 | `reports/metrics/p2_ct_candidates.json` | `/metrics/closure/final_counts_by_split_class_incl_c00260/test~1me` |
| split/class test/no | 5 | `reports/metrics/p2_ct_candidates.json` | `/metrics/closure/final_counts_by_split_class_incl_c00260/test~1no` |
| split/class train/me | 3 | `reports/metrics/p2_ct_candidates.json` | `/metrics/closure/final_counts_by_split_class_incl_c00260/train~1me` |
| split/class train/no | 56 | `reports/metrics/p2_ct_candidates.json` | `/metrics/closure/final_counts_by_split_class_incl_c00260/train~1no` |

### Label conflicts, duplicates and outliers

| quantity | value | file | key |
|---|---|---|---|
| label-conflict images excluded, test | 2 | `reports/metrics/p2_dedup_actions.json` | `/metrics/exclusions/per_split_reason/test~1label_conflict` |
| label-conflict images excluded, train | 4 | `reports/metrics/p2_dedup_actions.json` | `/metrics/exclusions/per_split_reason/train~1label_conflict` |
| exact duplicates dropped from the training pool | 38 | `reports/metrics/p2_dedup_actions.json` | `/metrics/n_dropped` |
| images flagged by ≥ 2 outlier methods after preprocessing (%, dev) | 6.9643 | `reports/metrics/p2_outliers_after.json` | `/metrics/verdict/overall_ge2_pct` |
| rubric limit for retained outliers (%) | 5.0000 | `reports/metrics/p2_outliers_after.json` | `/metrics/verdict/threshold_pct` |

### Orientation of dev images: rotated or inverted (visual review, image-level sample)

Approved wording (D-015 A20), cue named: "Orientation cue: tumor-only measures (sensitivity, segmentation, location, Grad-CAM) are not expected to depend on it; no-tumor specificity and overall accuracy may be helped by it"

| quantity | value | file | key |
|---|---|---|---|
| axial, tumor | 0 / 27 | `reports/metrics/p5_orientation_review.json` | `/metrics/summary/planes/axial/tumor/k` `/metrics/summary/planes/axial/tumor/n` |
| axial, no-tumor | 0 / 9 | `reports/metrics/p5_orientation_review.json` | `/metrics/summary/planes/axial/notumor/k` `/metrics/summary/planes/axial/notumor/n` |
| coronal, tumor | 0 / 63 | `reports/metrics/p5_orientation_review.json` | `/metrics/summary/planes/coronal/tumor/k` `/metrics/summary/planes/coronal/tumor/n` |
| coronal, no-tumor | 37 / 45 | `reports/metrics/p5_orientation_review.json` | `/metrics/summary/planes/coronal/notumor/k` `/metrics/summary/planes/coronal/notumor/n` |
| sagittal, tumor | 0 / 63 | `reports/metrics/p5_orientation_review.json` | `/metrics/summary/planes/sagittal/tumor/k` `/metrics/summary/planes/sagittal/tumor/n` |
| sagittal, no-tumor | 41 / 45 | `reports/metrics/p5_orientation_review.json` | `/metrics/summary/planes/sagittal/notumor/k` `/metrics/summary/planes/sagittal/notumor/n` |

## j. App guards and latency (P6)

### Validation (dev fold 0): missed-tumor rotation warning

| quantity | value | file | key |
|---|---|---|---|
| warning threshold t | 0.3000 | `reports/metrics/p6_guard_threshold.json` | `/metrics/selection/chosen_t` |
| false warnings (upright no-tumor images) | 7 / 157 | `reports/metrics/p6_guard_threshold.json` | `/metrics/false_warning/table/0.30/count` `/metrics/false_warning/table/0.30/n` |
| false-warning rate with 95% CI | 0.0446 [0.0135, 0.0805] | `reports/metrics/p6_guard_threshold.json` | `/metrics/false_warning/table/0.30/rate` `/metrics/false_warning/table/0.30/ci_lo` `/metrics/false_warning/table/0.30/ci_hi` |
| rotated tumors predicted no-tumor that the warning catches (by construction) | 160 / 160 | `reports/metrics/p6_guard_threshold.json` | `/metrics/catch/rotation_to_tumor_trigger_alone_pooled/count` `/metrics/catch/rotation_to_tumor_trigger_alone_pooled/n` |

### Latency per image, whole pipeline (ms)

| quantity | value | file | key |
|---|---|---|---|
| GPU (bf16): median | 160.1351 | `reports/metrics/p6_latency.json` | `/metrics/gpu/wall_ms_per_image/median` |
| GPU (bf16): 90th percentile | 169.1263 | `reports/metrics/p6_latency.json` | `/metrics/gpu/wall_ms_per_image/p90` |
| CPU (fp32): median | 1083.9304 | `reports/metrics/p6_latency.json` | `/metrics/cpu/wall_ms_per_image/median` |
| CPU (fp32): 90th percentile | 1127.7846 | `reports/metrics/p6_latency.json` | `/metrics/cpu/wall_ms_per_image/p90` |

## k. Reproducibility (P7)

### R1: fresh clone and environment

| quantity | value | file | key |
|---|---|---|---|
| all environment checks passed | True | `reports/metrics/p7_repro_env.json` | `/metrics/all_passed` |
| package differences from the original freeze | 0 | `reports/metrics/p7_repro_env.json` | `/metrics/freeze_diff/n_package_differences` |
| released files verified by sha256 | 10 / 10 | `reports/metrics/p7_repro_env.json` | `/metrics/weights_download/n_verified` `/metrics/weights_download/n_expected` |

### R2: data pipeline rebuilt from raw

| quantity | value | file | key |
|---|---|---|---|
| raw files matching the P1 manifest | 15591 / 15591 | `reports/metrics/p7_repro_data.json` | `/metrics/raw/n_match` `/metrics/raw/n_files` |
| must-be-identical processed files that differ | 0 / 16801 | `reports/metrics/p7_repro_data.json` | `/metrics/processed/n_class_a_not_identical` `/metrics/processed/n_class_a_files` |
| R2 passed | True | `reports/metrics/p7_repro_data.json` | `/metrics/pass` |

### R3: retrained from scratch, compared on validation only

| quantity | value | file | key |
|---|---|---|---|
| checks within tolerance | 8 | `reports/metrics/p7_repro_retrain.json` | `/metrics/n_pass` |
| checks outside tolerance | 0 | `reports/metrics/p7_repro_retrain.json` | `/metrics/n_outside` |
| checks far outside tolerance | 0 | `reports/metrics/p7_repro_retrain.json` | `/metrics/n_far_outside` |

### R4: released weights reproduce the saved predictions (equality only, nothing scored)

| quantity | value | file | key |
|---|---|---|---|
| overall status | all comparisons within tolerance | `reports/metrics/p7_repro_weights.json` | `/metrics/status` |
| comparisons with verdict EXACT (derived: count of verdicts) | 18 / 18 | `reports/metrics/p7_repro_weights.json` | `/metrics/classifier` `/metrics/plane` `/metrics/segmenter` `/metrics/gradcam` |
| classifier, val | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/classifier/val/verdict` |
| classifier, val_a15 | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/classifier/val_a15/verdict` |
| classifier, internal_test | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/classifier/internal_test/verdict` |
| classifier, official | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/classifier/official/verdict` |
| classifier, clean_t1 | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/classifier/clean_t1/verdict` |
| classifier, clean_t2 | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/classifier/clean_t2/verdict` |
| plane, val | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/plane/val/verdict` |
| plane, internal_test | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/plane/internal_test/verdict` |
| plane, official | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/plane/official/verdict` |
| plane, clean_t1 | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/plane/clean_t1/verdict` |
| plane, clean_t2 | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/plane/clean_t2/verdict` |
| segmenter, val | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/segmenter/val/verdict` |
| segmenter, internal_test | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/segmenter/internal_test/verdict` |
| segmenter, official | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/segmenter/official/verdict` |
| segmenter, clean_t1 | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/segmenter/clean_t1/verdict` |
| segmenter, clean_t2 | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/segmenter/clean_t2/verdict` |
| gradcam, val | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/gradcam/val/verdict` |
| gradcam, internal_test | EXACT | `reports/metrics/p7_repro_weights.json` | `/metrics/gradcam/internal_test/verdict` |

