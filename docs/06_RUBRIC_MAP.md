# Rubric Map — "Rules for Data Preprocessing" → image data → evidence

Rationale for the mapping: D-003. Paths are the planned names; the Builder must use them exactly.
Status: Planned / Done (+ commit) / N/A (with reason). "Demo" = labelled demonstration on tabular metadata,
not a pipeline action.

## Step 1 — Load & explore
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Load data | Index all files into a per-image metadata table; verify against manifest sha256 and paper counts | `data/processed/metadata.parquet`; `reports/metrics/p1_dataset_summary.json` | P1 | Done (P1.1 5a9ba02, P1.2) |
| Shape / types / summary stats | Columns + dtypes; describe() of numeric features (H, W, aspect, channels, file size, mean/std intensity, brain-area fraction, mask area) | `p1_metadata_describe.json`; 04_DATA_AUDIT §1 table | P1 | Done (P1.2) |
| Inspect samples | Grid per class × plane; mask overlays | `reports/figures/p1_sample_grid_class_plane.png`, `p1_sample_masks_overlay.png` | P1 | Done (P1.2) |
| Detect type mismatches | RGB-stored grayscale (identical channels?), colour mode, file format vs extension, folder label vs filename label, plane-code validity, image/mask size mismatch | `p1_type_checks.json` | P1 | Done (P1.2) |

## Step 2 — Duplicates
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Detect on all columns/keys | Exact: sha256/MD5. Near: NCC 64×64 with 8 dihedral transforms (D-005); tier-2 CNN-embedding neighbours | `p1_duplicates_exact.json`, `p1_duplicates_near.json`, `p2_duplicates_tier2.json` | P1, P2 | Done (P1.3 2ec981f, P1.3b) |
| Report count & % | Within-train, within-test, train↔test; per class and plane; threshold sweep 0.90–0.995 | `p1_dup_threshold_sweep.png`, `p1_dup_pairs_random.png`; 04_DATA_AUDIT §2 table | P1 | Done (P1.3 2ec981f, P1.3b, P1.3c) |
| Drop (keep first/last) | Within-split duplicates: keep first by index; train↔test: test images kept but excluded from clean test (D-007) | `p2_dedup_actions.json` | P2 | Planned |
| Investigate causes | Flip/rotation vs identical; classes/planes involved; source overlap; classification vs segmentation copies mapped (not counted) | `p1_dup_pairs_boundary.png`, `p1_dup_causes.json` | P1 | Done (P1.3 2ec981f, P1.3b) |

## Step 3 — Missing values
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| % missing per column | Metadata table missingness; image issues: unreadable/corrupt, tumor image without mask, mask without image, empty mask, non-binary mask values, size-mismatched mask, label conflict | `p1_missing_summary.json`; `p1_missing_heatmap.png` | P1 | Done (P1.4) |
| Delete if < 5% | Drop affected images if < 5% per category; list each | `p2_missing_actions.json` | P2 | Planned |
| Impute (mean/median/mode, KNN) | Demo: 10% MCAR on numeric metadata → mean vs median vs KNN, RMSE compared | `p1_imputation_demo.json`, `p1_imputation_demo.png` | P1 | Done (P1.4) |
| Compare techniques | Demo table above; for real mask issues (if any): repair (nearest resize) vs drop | 04_DATA_AUDIT §3 | P1 | Done (P1.4) |

## Step 4 — Outliers
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Z-score (> 3) | On metadata features (size, aspect, brightness, contrast, brain fraction, mask area %) | `p1_outliers.json` (per feature, per method) | P1 | Done (P1.4) |
| IQR (1.5×IQR) | Same features | `p1_outliers.json` | P1 | Done (P1.4) |
| Isolation Forest | Multivariate on same features | `p1_outliers.json`; `p1_outlier_scatter_iforest.png` | P1 | Done (P1.4) |
| Boxplots / scatter | Per feature by class | `p1_outlier_boxplots.png`; `p1_outlier_gallery.png` (flagged images viewed) | P1 | Done (P1.4) |
| Remove / cap / transform | Transform via standardization (D-004); remove only corrupt/non-brain images | `p2_outliers_after.json`; `p2_outliers_before_after.png` | P2 | Planned |
| Retain < 5% outliers | Flagged share after preprocessing < 5% (or justified) | `p2_outliers_after.json` | P2 | Planned |
| (Image-specific) extreme mask areas | Tiny/huge masks per class | `p1_mask_area_hist.png` | P1 | Done (P1.4) |

## Step 5 — Visualizations (≥ 7 required; 10 planned)
| # | Type | Evidence | Phase | Status |
|---|---|---|---|---|
| 1 | Univariate hist/KDE | `p1_hist_kde_features.png` | P1 | Done (P1.5) |
| 2 | Bivariate scatter | `p1_scatter_size_brightness.png` | P1 | Done (P1.5) |
| 3 | Correlation heatmap | `p1_corr_heatmap.png` | P1 | Done (P1.5) |
| 4 | Multivariate pairplot | `p1_pairplot_by_class.png` | P1 | Done (P1.5) |
| 5 | Class balance bars (class × split, class × plane) | `p1_class_balance_bars.png` | P1 | Done (P1.5) |
| 6 | Missing heatmap | `p1_missing_heatmap.png` | P1 | Done (P1.4) |
| 7 | Outlier boxplots | `p1_outlier_boxplots.png` | P1 | Done (P1.4) |
| 8 | Duplicate flags (pair grid) | `p1_dup_pairs_boundary.png` | P1 | Planned |
| 9 | Mask area distribution | `p1_mask_area_hist.png` | P1 | Done (P1.4) |
| 10 | Tumor centroid heatmap per class | `p1_mask_centroid_heatmap.png` | P1 | Done (P1.5) |

## Step 6 — Imbalance
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Check class % (70/30 rule) | 4-class: 22.9/26.6/29.1/21.3% train → balanced. Binary: 78.7/21.3 train, 86/14 test → imbalanced. Pixel level: tumor fraction per image | `p1_class_balance.json`; `p1_pixel_balance.json`, `p1_pixel_balance.png` | P1 | Done (P1.5) |
| Handle (SMOTE/undersampling/ADASYN/class weights) | Images: none vs class-weighted CE vs WeightedRandomSampler (D-008); threshold (D-011); Dice+BCE for pixels (D-013). SMOTE/ADASYN on shortcut-probe tabular features (valid use) | `p3_imbalance_comparison.json`; `p1_probe_smote.json` | P1, P3, P4 | P1 part (`p1_probe_smote.json`): Done (P1.6); P3/P4 parts: Planned |
| Visualize before/after | Samples seen per class per epoch; probe class counts before/after SMOTE | `p3_imbalance_before_after.png`; `p1_probe_smote_before_after.png` | P1, P3 | P1 part (`p1_probe_smote_before_after.png`): Done (P1.6); P3 part: Planned |

## Step 7 — Over/underfitting
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Train/test gap | Train vs val gap (test never used for this) per model | `p3_train_val_gap.json/.png`; `p4_train_val_gap.json/.png` | P3, P4 | Planned |
| Cross-validation | Grouped 5-fold CV of the chosen recipe | `p3_cv5_<model>.json` | P3 | Planned |
| Learning curves | Epoch curves; training-size curve (10/25/50/100%) | `p3_learning_curve_epochs.png`, `p3_learning_curve_size.png`, `p4_learning_curve_epochs.png` | P3, P4 | Planned |
| Regularization (L1/L2, dropout, pruning) | L2 = weight decay; dropout before head; augmentation; early stopping; label smoothing. "Pruning" (trees) → early stopping as the neural-net analogue, stated | `p3_regularization_ablation.json` (aug vs no-aug at minimum) | P3 | Planned |
| Add complexity if underfitting | Baseline ladder → small CNN → B0 → R50 | `p3_baseline_vs_final.json` | P3 | Planned |

## Step 8 — Metrics
| Rubric requirement | Image-data equivalent | Evidence | Phase | Status |
|---|---|---|---|---|
| Accuracy, precision, recall, F1, ROC-AUC | Full panel, official / clean-t1 / clean-t2, per class, per plane, bootstrap CIs (D-012) | `p3_eval_<testset>.json` | P3 | Planned |
| Confusion matrix / ROC curve | Counts + normalized; per-class ROC; binary ROC + PR | `p3_cm_<testset>.png`, `p3_roc_<testset>.png`, `p3_pr_binary.png` | P3 | Planned |
| Baseline vs final | Ladder table | `p3_baseline_vs_final.json` | P3 | Planned |
| (Added) Calibration | ECE before/after temperature scaling; reliability diagram | `p3_calibration.json`, `p3_reliability.png` | P3 | Planned |
| (Added) Dice / IoU | Per image, per class/plane; BRISC-comparable weighted mIoU; no-tumor FP rate | `p4_seg_metrics.json`, `p4_qualitative.png` | P4 | Planned |
| (Added) Plane classifier | Accuracy, macro-F1, CM | `p3_plane_eval.json`, `p3_plane_cm.png` | P3 | Planned |
| (Added) Grad-CAM vs masks | Pointing game, energy-in-mask vs baselines | `p5_gradcam_eval.json`, `p5_gradcam_overlays.png` | P5 | Planned |
| (Added) Consolidated | Final table from all JSON | `p7_final_results.json` | P7 | Planned |
