# Data Audit — BRISC 2025

Rubric mapping and rationale: D-003, `docs/06_RUBRIC_MAP.md`. Every finding = number + JSON path + figure path.
Status: skeleton (filled in P1, extended in P2).

## 0. Summary of findings
_TBD (P1 final task): 5–10 bullet findings, each with its number and evidence path._

## 1. Load and explore (rubric step 1)
**Expected counts (from paper Table 1, D-001)**
| Class | Train | Test | Total |
|---|---|---|---|
| Glioma | 1,147 | 254 | 1,401 |
| Meningioma | 1,329 | 306 | 1,635 |
| Pituitary | 1,457 | 300 | 1,757 |
| No tumor | 1,067 | 140 | 1,207 |
| **Total** | **5,000** | **1,000** | **6,000** |
Segmentation task: 4,793 image–mask pairs expected (= tumor images).

- Observed counts vs expected: _TBD_ — `reports/metrics/p1_dataset_summary.json`
- Manifest checksum verification: _TBD_ — `p1_dataset_summary.json`
- Classification ↔ segmentation mapping: _TBD_
- Metadata table columns and dtypes: _TBD_ — `data/processed/metadata.parquet`, `p1_metadata_describe.json`
- Summary statistics table: _TBD_
- Sample grids: `reports/figures/p1_sample_grid_class_plane.png`, `p1_sample_masks_overlay.png`
- Type mismatches (colour mode, identical RGB channels, extension vs format, label conflicts, image/mask size): _TBD_ — `p1_type_checks.json`

## 2. Duplicates (rubric step 2)
- Exact duplicates (sha256/MD5): within train _TBD_, within test _TBD_, train↔test _TBD_ — `p1_duplicates_exact.json`
- Near-duplicates (NCC, 8 dihedral transforms): threshold chosen _TBD_ (sweep `p1_dup_threshold_sweep.png`); counts and % within/across splits _TBD_ — `p1_duplicates_near.json`
- Visual review at the threshold boundary: `p1_dup_pairs_boundary.png`
- Causes (flip/rotation vs identical, classes/planes involved): _TBD_ — `p1_dup_causes.json`
- Cropped-image re-run and tier-2 neighbours (P2): _TBD_ — `p2_duplicates_tier2.json`
- Actions taken (P2): _TBD_ — `p2_dedup_actions.json`

## 3. Missing values (rubric step 3)
| Category | Count | % | Action | Evidence |
|---|---|---|---|---|
| Unreadable / corrupt file | _TBD_ | | | `p1_missing_summary.json` |
| Tumor image without mask | _TBD_ | | | |
| Mask without image | _TBD_ | | | |
| Empty mask | _TBD_ | | | |
| Non-binary mask values | _TBD_ | | | |
| Image/mask size mismatch | _TBD_ | | | |
| Label conflict (folder vs filename) | _TBD_ | | | |
| Missing metadata fields | _TBD_ | | | `p1_missing_heatmap.png` |
- Imputation demonstration (simulated MCAR on metadata; mean vs median vs KNN): _TBD_ — `p1_imputation_demo.json`, `p1_imputation_demo.png`

## 4. Outliers (rubric step 4)
| Feature | Z>3 (n, %) | IQR (n, %) | Isolation Forest (n, %) |
|---|---|---|---|
| width / height / aspect | _TBD_ | | |
| mean / std intensity | _TBD_ | | |
| brain-area fraction | _TBD_ | | |
| mask area % (tumor images) | _TBD_ | | |
Evidence: `p1_outliers.json`, `p1_outlier_boxplots.png`, `p1_outlier_scatter_iforest.png`, `p1_outlier_gallery.png`, `p1_mask_area_hist.png`.
After preprocessing (P2): _TBD_ — `p2_outliers_after.json`, `p2_outliers_before_after.png`.

## 5. Visualizations (rubric step 5)
Index of the ≥ 7 figures (see 06_RUBRIC_MAP step 5), each with a one-line takeaway: _TBD_.

## 6. Imbalance (rubric step 6)
- 4-class shares (train): 22.9 / 26.6 / 29.1 / 21.3% (gl/me/pi/nt) → balanced by the 70/30 rule (verify: `p1_class_balance.json`).
- Binary tumor / no-tumor: 78.7 / 21.3 (train), 86.0 / 14.0 (test) → imbalanced (verify: `p1_class_balance.json`).
- Per-plane balance: _TBD_ — `p1_class_balance_bars.png`
- Pixel-level tumor fraction: _TBD_ — `p1_pixel_balance.json`, `p1_pixel_balance.png`
- SMOTE/ADASYN on probe features (tabular, inside training folds): _TBD_ — `p1_probe_smote.json`, `p1_probe_smote_before_after.png`

## 7. Shortcut probe (source confound)
| Probe | Task | Balanced accuracy (raw images) | After standardization (P2) | Chance |
|---|---|---|---|---|
| File metadata (size, aspect, mode, file size, JPEG quality) | binary | _TBD_ | _TBD_ | 0.50 |
| File metadata | 4-class | _TBD_ | _TBD_ | 0.25 |
| 8×8 thumbnail | 4-class | _TBD_ | _TBD_ | 0.25 |
Published reference: header-only probe 0.959 binary / 0.652 4-class on the Nickparvar corpus (arXiv 2610.00421).

## 8. Label sanity
- Folder vs filename label agreement: _TBD_
- Plane-code validity: _TBD_
- (P8, optional) label-noise candidates via out-of-fold confidence: _TBD_

## 9. Preprocessing effects (P2)
- Contour crop success rate, fallbacks, mask pixels lost (must be 0): _TBD_
- Before/after grid: `p2_preprocess_before_after.png`

## 10. Splits and clean test (P2)
- Grouping used (tier-1 or tier-2) and largest cluster size: _TBD_
- Per-fold class shares: _TBD_
- Clean-t1 / clean-t2 counts per class × plane: _TBD_ — `data/processed/clean_test_t1.csv`, `clean_test_t2.csv`

## 11. Conclusions and actions
_TBD (P2 final task)._
