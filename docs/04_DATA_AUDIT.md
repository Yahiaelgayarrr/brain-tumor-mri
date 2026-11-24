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
- Metadata table columns and dtypes: see the §1 P1.2 block below (data dictionary) — `data/processed/metadata.parquet`, `p1_metadata_describe.json`
- Summary statistics table: see the §1 P1.2 block below — `p1_metadata_describe.json`
- Sample grids: `reports/figures/p1_sample_grid_class_plane.png`, `p1_sample_masks_overlay.png`
- Type mismatches (colour mode, identical RGB channels, extension vs format, label conflicts, image/mask size): see the §1 P1.2 block below — `p1_type_checks.json`


### P1.2 — metadata table, summary statistics, type checks (runs P1-AUD-003, P1-AUD-004)
- **Table:** `data/processed/metadata.parquet`, 6,000 rows × 47 columns (train 5,000, test 1,000); dtypes in `reports/metrics/p1_metadata_describe.json` `metrics.dtypes`. Rows per split × class equal the P1.1 counts (`reports/metrics/p1_metadata_describe.json` `metrics.rows_per_split_class`).

**Data dictionary — `data/processed/metadata.parquet`** (one row per classification image; built by `btmri.data.metadata`; image columns come from PIL/OpenCV on the unmodified file; masks are matched by file stem, D-005)

| Column | dtype | Unit | Meaning / how computed |
|---|---|---|---|
| rel_path, basename | str | – | path relative to `data/raw/brisc2025`; file name |
| split, class_code, plane_code, index | str/int | – | parsed from the file name (`btmri.data.labels`); class `no` = no-tumor |
| folder_label | str | – | classification folder name (compared with class_code in the type checks) |
| sha256, file_bytes, ext | str/int | bytes | from `manifest.csv` (file hash, size, extension) |
| seg_image_rel_path, mask_rel_path | str | – | segmentation copy / mask with the same stem; empty for no-tumor |
| pil_format, format_matches_ext | str/bool | – | PIL-detected format; True if it agrees with the extension |
| width, height, aspect | int/int/float | px, w/h | image size and width/height |
| pil_mode, n_channels | str/int | – | PIL mode (L or RGB), number of bands |
| rgb_identical, rgb_max_channel_diff | bool/int | 0–255 | all channels equal (True for 1-channel); largest per-pixel channel difference |
| jpeg_n_qtables, jpeg_qt_luma_mean, jpeg_qt_chroma_mean | Int/float | – | JPEG quantisation tables: count, mean of table 0 (luma) and table 1 (chroma; NaN if only one table) |
| jpeg_qt_hash | str | – | sha1 of all tables (an export/camera fingerprint) |
| jpeg_subsampling | Int | code | PIL code: 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0, −1 = unknown (grayscale) |
| int_mean, int_std, int_min, int_max, int_p1, int_p99 | float/int | 0–255 | statistics of the greyscale (`convert("L")`) pixels |
| near_black_frac | float | fraction | share of pixels ≤ 10 (`near_black_threshold`) |
| brain_frac | float | fraction of H·W | pixels > 20 (`brain_threshold`) → opening 5×5 → largest 8-connected component area / (H·W). A fixed low threshold is robust on dark-background T1 slices where Otsu can cut dim tissue |
| otsu_threshold | float | 0–255 | Otsu threshold, reference only |
| has_mask | bool | – | a segmentation mask exists for this image |
| mask_area_px, mask_area_pct | Int/float | px, percent of image | foreground = mask > 127 (CLAUDE.md §5); NaN if no mask |
| mask_n_components | Int | count | 8-connected components of the binarised mask |
| mask_n_unique_raw, mask_is_binary_raw | Int/bool | – | number of distinct raw values; raw values ⊆ {0,255} or ⊆ {0,1} |
| mask_nonbinary_px_frac, mask_ambiguous_px | float/Int | fraction, px | extra columns (not in the Brief): share of pixels ∉ {0,255}; pixels with raw value in 32..223 (`mask_ambiguous_band`) |
| mask_size_matches_image | bool | – | mask (H, W) equals image (H, W) |
| mask_centroid_x_norm, mask_centroid_y_norm | float | 0–1 | mean column / width, mean row / height of the binarised mask; NaN if no mask or empty |
| mask_empty | bool | – | has_mask and area 0 (plain bool: False when there is no mask) |

NaN only where expected (jpeg_qt_chroma_mean for single-table grayscale JPEGs; seg/mask columns for no-tumor images). Counts per column: `reports/metrics/p1_metadata_describe.json` `metrics.nan_count_per_column` → seg_image_rel_path 1207, mask_rel_path 1207, jpeg_qt_chroma_mean 2866, mask_area_px 1207, mask_area_pct 1207, mask_n_components 1207, mask_n_unique_raw 1207, mask_is_binary_raw 1207, mask_nonbinary_px_frac 1207, mask_ambiguous_px 1207, mask_size_matches_image 1207, mask_centroid_x_norm 1207, mask_centroid_y_norm 1207.

**Summary statistics (all 6,000 rows; mask columns over the 4,793 tumor rows)** — `reports/metrics/p1_metadata_describe.json` `metrics.describe_overall`

| Column | n | mean | std | min | median | max |
|---|---|---|---|---|---|---|
| width | 6,000 | 473 | 97 | 174 | 512 | 1365 |
| height | 6,000 | 484 | 72 | 195 | 512 | 1427 |
| aspect | 6,000 | 0.969 | 0.110 | 0.507 | 1.000 | 1.610 |
| file_bytes | 6,000 | 23250 | 10022 | 4919 | 22460 | 252827 |
| int_mean | 6,000 | 44.5 | 13.7 | 13.7 | 43.5 | 137.8 |
| int_std | 6,000 | 44.6 | 9.0 | 20.8 | 43.5 | 91.4 |
| int_p1 | 6,000 | 0.3 | 2.1 | 0.0 | 0.0 | 47.0 |
| int_p99 | 6,000 | 173.7 | 28.0 | 82.0 | 173.0 | 255.0 |
| near_black_frac | 6,000 | 0.428 | 0.150 | 0.000 | 0.436 | 0.821 |
| brain_frac | 6,000 | 0.522 | 0.130 | 0.107 | 0.522 | 1.000 |
| otsu_threshold | 6,000 | 49.6 | 13.3 | 21.0 | 48.0 | 166.0 |
| mask_area_px | 4,793 | 4132 | 3749 | 23 | 3199 | 73320 |
| mask_area_pct | 4,793 | 1.69 | 1.50 | 0.01 | 1.26 | 17.35 |
| mask_n_components | 4,793 | 1.06 | 0.27 | 1.00 | 1.00 | 5.00 |
| mask_centroid_x_norm | 4,793 | 0.497 | 0.102 | 0.153 | 0.498 | 0.793 |
| mask_centroid_y_norm | 4,793 | 0.461 | 0.121 | 0.124 | 0.462 | 0.794 |

Train medians per class — `reports/metrics/p1_metadata_describe.json` `metrics.describe_by_split_class`

| split/class | n | file_bytes | brain_frac | int_mean | mask_area_pct |
|---|---|---|---|---|---|
| train/gl | 1147 | 18,701 | 0.440 | 31.9 | 1.56 |
| train/me | 1329 | 22,286 | 0.485 | 40.7 | 1.67 |
| train/no | 1067 | 17,209 | 0.520 | 50.0 | – |
| train/pi | 1457 | 28,810 | 0.631 | 49.8 | 0.90 |

- **Brain-area estimate:** 24 images have brain_frac < 0.20 (candidates for the P2 crop fallback, D-004) — `reports/metrics/p1_metadata_describe.json` `metrics.brain_frac_below_0.20`.
- **Colour mode / type mismatches** — `reports/metrics/p1_type_checks.json`:
  - All 6,000 classification files are JPEG and agree with their extension (format mismatches 0); folder-vs-filename class mismatches 0; invalid plane codes 0.
  - 3,134 of 3,134 RGB-stored images have identical channels (non-identical RGB: 0; largest channel difference 0), so colour carries no information, but the **storage mode itself differs by class** (table below).
  - Masks: size mismatches 0; empty masks 0; no-tumor images with a mask 0; tumor images without a mask 0; masks with more than one component 238 (max 5).
  - **Raw masks are not strictly binary:** 4,793 of 4,793 masks contain 10–18 distinct values (PNG edge ringing near 0 and 255; at most 4.70% of pixels). Masks with a pixel in the ambiguous band [32, 223]: 0, so binarising at 127 is stable. P2 must binarise (D-013 / CLAUDE.md §5); nothing is repaired in `data/raw`.

| split | class | L (greyscale) | RGB |
|---|---|---|---|
| train | gl | 1038 | 109 |
| train | me | 549 | 780 |
| train | pi | 697 | 760 |
| train | no | 0 | 1067 |
| test | gl | 189 | 65 |
| test | me | 160 | 146 |
| test | pi | 233 | 67 |
| test | no | 0 | 140 |

- **Shortcut check on file properties (RED FLAGS, reported not fixed)** — `reports/metrics/p1_type_checks.json` `metrics.shortcut_check`. Cramér's V of the property against the 4-class label (train / test); overlap = histogram intersection of no-tumor vs pooled tumor distribution (1 = identical):

| Property | distinct values (train / test) | Cramér's V | V bias-corrected | no-tumor vs tumor overlap |
|---|---|---|---|---|
| width | 116 / 79 | 0.471 / 0.598 | 0.446 / 0.530 | 0.342 / 0.168 |
| height | 116 / 80 | 0.471 / 0.607 | 0.447 / 0.538 | 0.343 / 0.164 |
| size_pair | 167 / 101 | 0.478 / 0.607 | 0.442 / 0.518 | 0.337 / 0.164 |
| pil_mode | 2 / 2 | 0.606 / 0.523 | 0.606 / 0.520 | 0.419 / 0.323 |
| jpeg_qt_hash | 4 / 4 | 0.607 / 0.595 | 0.607 / 0.593 | 0.054 / 0.000 |
| jpeg_subsampling | 3 / 3 | 0.443 / 0.570 | 0.442 / 0.567 | 0.419 / 0.190 |
| pil_format | 1 / 1 | 0.000 / 0.000 | 0.000 / 0.000 | 1.000 / 1.000 |

  - `size_differs_by_class` = **True** (rule: size_differs_by_class = any size variable (width, height, width x height) with Cramér's V >= 0.3 (plain, per split) OR no-tumor vs tumor size-pair overlap < 0.5 in any split). The bias-corrected V also exceeds 0.3 (`size_differs_by_class_bias_corrected_V_only` = True), so the flag does not come from sparse tables.
  - JPEG quantisation tables and chroma subsampling separate no-tumor from tumor images almost completely (table overlap 0.054 train / 0.000 test); colour mode V is 0.606 / 0.523. Image width, height and file bytes also differ by class (next table). These are properties of how the images were exported, not of anatomy, so a network could learn them. Quantifying this with probes is the later P1 shortcut-probe task; P2 standardisation (crop, resize, re-encode) must be designed with it in mind. Statistical significance here only says the classes differ; V and overlap say by how much.

| Property | split | gl median (IQR) | me | pi | no | Kruskal–Wallis p |
|---|---|---|---|---|---|---|
| file_bytes | train | 18,701.0 (5,299.0) | 22,286.0 (7,395.0) | 28,810.0 (8,181.0) | 17,209.0 (17,127.0) | 0.00e+00 |
| file_bytes | test | 20,220.5 (5,005.8) | 20,248.0 (6,838.5) | 26,490.0 (4,458.0) | 12,660.0 (7,335.0) | 5.35e-77 |
| jpeg_qt_luma_mean | train | 29.0 (0.0) | 9.2 (19.8) | 9.2 (19.8) | 29.0 (17.5) | 5.44e-191 |
| jpeg_qt_luma_mean | test | 29.0 (19.8) | 29.0 (19.8) | 29.0 (0.0) | 29.0 (0.0) | 1.41e-17 |

*Figure captions:*
- `reports/figures/p1_sample_grid_class_plane.png` — 3 random train images per class (rows) × plane (column groups); tile = name, width×height, PIL mode. The no-tumor images visibly differ from the tumor images in size (several smaller, non-square crops) and contrast.
- `reports/figures/p1_sample_masks_overlay.png` — 2 random train images per tumor class × plane with the mask contour (vermillion) and centroid (blue ×); tile = mask area as % of image. Masks follow the visible lesion; some glioma masks have several parts.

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
