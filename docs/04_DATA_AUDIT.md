# Data Audit — BRISC 2025

Rubric mapping and rationale: D-003, `docs/06_RUBRIC_MAP.md`. Every finding = number + JSON path + figure path.
Status: skeleton (filled in P1, extended in P2).

## 0. Summary of findings
_TBD (P1 final task): 5–10 bullet findings, each with its number and evidence path._

### P1.1 — dataset source, download verification, counts, mapping (run P1-AUD-001 / P1-AUD-002)
Note on class codes: **nt (plan docs) = no (BRISC filenames)**; code, configs and tests use `no`.

- **Source:** Kaggle `briscdataset/brisc2025`, licence CC BY 4.0, Kaggle lastUpdated 2025-11-04 17:11:56.713000. Version: version number not exposed by API; identify the release by lastUpdated + zip sha256. — `reports/metrics/p1_dataset_summary.json` `metrics.source`
- **Zip:** `brisc2025.zip`, 262,284,213 bytes, sha256 `edc2295d0eb6be19aa4ecee74974db0efbb5e088ddcdfde5229e3e2bfb0d010b` — `reports/metrics/p1_dataset_summary.json` `metrics.source.zip_sha256`
- **Release manifest present in the download** (`manifest.csv` / `manifest.json` + sidecar .sha256): 15,586 rows; 15,586 of 15,586 image/mask files verified; sha256 mismatches 0, dimension mismatches 0, file-size mismatches 0, label-field mismatches 0; listed-but-missing 0, on-disk-but-unlisted 0; sidecar hashes match: csv True, json True; json and csv agree: True — `reports/metrics/p1_dataset_summary.json` `metrics.release_manifest`
- **Own manifest:** `data/processed/manifest.csv`, 15,591 files (6,000 classification images, 4,793 segmentation images, 4,793 masks, 5 other); `data_manifest_hash` = `2f7c2bfb18c297c5e158b1d77512fd63fcb99ba2dd130ada903affb9742edc66`; unreadable files 0; filename parse failures 0 — `reports/metrics/p1_dataset_summary.json` `metrics.files_by_task_role`, `metrics.unreadable_files`, `metrics.parse_failures`
- **Class and split counts = paper:** gate class_counts = `match`; train 5,000 / test 1,000 (6,000 images); segmentation 4,793 images = 4,793 masks = tumor-class sum per split (`True`); folder-vs-filename class disagreements 0 — `reports/metrics/p1_dataset_summary.json` `metrics.counts_vs_paper`
- **Plane counts differ from the paper — escalation E-1 (Director, phase end).** Paper plane totals (arXiv 2506.14318v5 class×plane table) vs the release's filename plane codes; gate plane_counts = `differ (listed)`, max |diff| 3.48%. Both sets sum to 5,000 / 1,000. Not a download problem: the release manifest agrees with the files. Per-split class×plane: train 6/12 cells differ (sum |diff| 126), test 4/12 (sum |diff| 22). Net plane shift: gl train: +47 ax, +2 co, -49 sa; pi train: -2 ax, +14 co, -12 sa; me test: +3 ax, -3 co; pi test: +8 ax, -8 co. Class counts are unaffected. Consequence: any later result "by plane" uses the release's filename codes (CLAUDE.md §5), not the paper's table. — `reports/metrics/p1_dataset_summary.json` `metrics.counts_vs_paper.class_plane`; figure `reports/figures/p1_counts_vs_paper.png`

| Cell | Observed | Paper | Diff | % |
|---|---|---|---|---|
| plane:train:ax | 1595 | 1550 | +45 | +2.90 |
| plane:train:co | 1676 | 1660 | +16 | +0.96 |
| plane:train:sa | 1729 | 1790 | -61 | -3.41 |
| plane:test:ax | 398 | 387 | +11 | +2.84 |
| plane:test:co | 305 | 316 | -11 | -3.48 |
| plane:test:sa | 297 | 297 | +0 | +0.00 |

Class × plane, observed / paper (diff):

| Split | Class | ax obs / paper (diff) | co obs / paper (diff) | sa obs / paper (diff) |
|---|---|---|---|---|
| train | gl | 394 / 347 (+47) | 430 / 428 (+2) | 323 / 372 (-49) |
| train | me | 423 / 423 (+0) | 426 / 426 (+0) | 480 / 480 (+0) |
| train | pi | 426 / 428 (-2) | 510 / 496 (+14) | 521 / 533 (-12) |
| train | no | 352 / 352 (+0) | 310 / 310 (+0) | 405 / 405 (+0) |
| test | gl | 85 / 85 (+0) | 81 / 81 (+0) | 88 / 88 (+0) |
| test | me | 137 / 134 (+3) | 86 / 89 (-3) | 83 / 83 (+0) |
| test | pi | 124 / 116 (+8) | 90 / 98 (-8) | 86 / 86 (+0) |
| test | no | 52 / 52 (+0) | 48 / 48 (+0) | 40 / 40 (+0) |

*Figure caption — `reports/figures/p1_counts_vs_paper.png`: grouped bars of images per class × plane for train and test, release (orange) vs paper (blue); numbers above bars are observed − paper.*

- **Classification ↔ segmentation mapping (D-005: a mapping, not duplicates):** all 4,793 segmentation images matched a classification image by file stem (4,793 by stem, 0 by sha256 fallback); byte-identical 4,793; not byte-identical but pixel-identical 0; pixel-different 0; seg images without classification counterpart 0; tumor classification images without a segmentation image 0 of 4,793; no-tumor images with a seg image/mask 0/0; cross-task split mismatches 0 (folder: 0); class mismatches 0; plane mismatches 0 — `reports/metrics/p1_cls_seg_mapping.json`
- **Format facts:** classification/segmentation images JPEG, masks PNG (`reports/metrics/p1_dataset_summary.json` `metrics.image_formats`); 13,889 of 15,586 images/masks are 512×512, the rest vary (`reports/metrics/p1_dataset_summary.json` `metrics.image_sizes`); PIL modes {'image/L': 5732, 'image/RGB': 5061, 'mask/L': 4793}.
- Raw data made read-only (`chmod -R a-w data/raw/brisc2025`); recorded at run time: `reports/metrics/p1_dataset_summary.json` `metrics.raw_dir_read_only_at_run_time` = True.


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

- Observed counts vs expected: class and split counts match; plane counts differ (E-1) — see §0, P1.1 block — `reports/metrics/p1_dataset_summary.json` `metrics.counts_vs_paper`
- Manifest checksum verification: see §0, P1.1 block — `p1_dataset_summary.json` `metrics.release_manifest`
- Classification ↔ segmentation mapping: see §0, P1.1 block — `reports/metrics/p1_cls_seg_mapping.json`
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
- 4-class shares (train): 22.9 / 26.6 / 29.1 / 21.3% (gl/me/pi/nt; nt (plan docs) = no (BRISC filenames)) → balanced by the 70/30 rule (verify: `p1_class_balance.json`).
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
