# Data Audit — BRISC 2025

Rubric mapping and rationale: D-003, `docs/06_RUBRIC_MAP.md`. Every finding = number + JSON path + figure path.
Status: P1 complete (§0–§8 filled in P1.7); §9–§12 are filled in P2.

## 0. Summary of findings
_Phase 1 final (P1.7). Eight findings in order of importance; each has its number and its evidence path (JSON under `reports/metrics/`, figure under `reports/figures/`). Detail is in §1–§8; the rebuild from `data/raw` reproduces every P1 JSON (`reports/metrics/p1_reproducibility_check.json`)._

1. **Official train↔test leakage: 56.6% of the official test images (566 / 1,000) have a near-duplicate in the official train set** (NCC ≥ 0.98, all 8 flips/rotations). Per class: glioma 27.2%, meningioma 90.8%, pituitary 73.0%, no-tumor 0%. 81.6% of the leaked images are mirrored copies (462 of 566) and 16.6% are pixel-identical re-encodes (94). The share is flat from threshold 0.97 to 0.995 (56.9% → 56.5%). → **D-018: the internal grouped hold-out is the headline test; the official test is reported as "paper-comparable, leakage-affected".** — `p1_dup_threshold_decision.json` `metrics.leakage_at_0.98`, `p1_dup_pairs_random.json` `metrics.leaked_test_images_cause_of_best_train_match`; figures `p1_dup_threshold_sweep.png`, `p1_dup_pairs_random.png` (§2).
2. **File-property shortcut — red flag.** Probes that never see anatomy separate the classes: the binary file-metadata probe reaches balanced accuracy 0.997 in grouped CV and 0.933 on the official test (chance 0.50). Four-class: up to 0.837 CV with metadata + global intensity (HGB), and 0.915 CV / 0.936 official with an 8×8 grayscale thumbnail (HGB), against chance 0.25 and the 0.80 red-flag line. Label-shuffle and Dummy rows sit at chance (0.503 and 0.495–0.500), so the pipelines are sound. The 8×8 thumbnail result mixes layout/plane with possible neighbouring-slice leakage inside the E1 folds, so it is not a pure shortcut. — `p1_probe_cv.json` `metrics.configs`, `p1_probe_test_audit.json` `metrics.runs`; figure `p1_probe_results.png` (§7).
3. **The shortcut is fragile.** On the official test the binary header probes call 115 meningioma images "no tumor" (all of their errors are meningioma; meningioma recall 0.624). Exactly 115 official-test meningioma images carry JPEG chroma subsampling 4:4:4 (all RGB, all with the same chroma quantization mean 13.92), a setting that in train appears only on no-tumor images (52 of 52 train 4:4:4 images are no-tumor; no test no-tumor image has it). The two counts are equal and the 4:4:4 setting is a feature the probes use (JPEG settings dominate the permutation importance), so this is the explanation that fits. **Limit:** the E2 audit saved confusion counts, not per-image predictions, so the image-by-image overlap is not computed (it would need a second scoring of the official test, which L5 forbids without asking). 97 of the 115 also have a train near-duplicate. — `p1_probe_error_analysis.json` `metrics.verified`, `metrics.test_meningioma`, `metrics.train_images_with_444` (§7).
4. **Label conflicts: 3 pairs / 6 images** — the same picture (NCC 0.9999, mirrored) under two tumor labels (meningioma vs pituitary): 2 pairs in train, 1 in test. They are excluded from training, dev folds, internal-test and clean sets (D-018). — `p1_dup_threshold_decision.json` `metrics.label_conflicts`; `data/processed/label_conflicts.csv`; figure `p1_dup_label_conflicts.png` (§2).
5. **Suspected non-MRI / non-T1-CE content (visual impression, not measured).** One cluster, c00260 (4 images: train_01303, train_01384, test_00261, test_00314), looks like a CT scan (flat grey brain, thick white skull); recommended for exclusion, **Director decision pending**. One meningioma image looks FLAIR-like, and three no-tumor images look non-contrast T1/FLAIR-like (a possible sequence-level shortcut, RF-1). — `p1_outlier_gallery.json` `metrics.tiles[].visual_verdict`, `p1_outliers.json` `metrics.recommended_p2_actions`; figure `p1_outlier_gallery.png` (§4).
6. **Plane labels are not fully reliable.** The release's filename plane codes differ from the paper's class × plane table (5 of 6 plane-total cells differ, largest 3.48%; escalation E-1) and 43 images sit in the 29 cross-plane duplicate pairs (the same slice labelled with two planes). Class counts are not affected. — `p1_dataset_summary.json` `metrics.counts_vs_paper`, `p1_missing_summary.json` `metrics.image_issue_categories`; figure `p1_counts_vs_paper.png` (§1, §3).
7. **Data integrity is clean.** 0 unreadable files; 15,586 of 15,586 release-manifest files verified (0 sha256 mismatches); 0 missing, empty or size-mismatched masks; 0 folder-vs-filename label disagreements; 0 truly missing metadata cells. The raw masks have PNG edge ringing (10–18 distinct values) but 0 pixels in the ambiguous band 32–223, so binarizing at 127 is stable. — `p1_dataset_summary.json`, `p1_cls_seg_mapping.json`, `p1_type_checks.json`, `p1_missing_summary.json` (§1, §3).
8. **Class balance.** The 4 classes are balanced (largest share 29.1% in train); tumor vs no-tumor is imbalanced (78.7% / 21.3% train, 86.0% / 14.0% test). At pixel level the tumor is small: background : foreground = 61.5 : 1 on train tumor images (about 1 : 61 foreground to background). — `p1_class_balance.json` `metrics.binary_tumor_vs_no_tumor`, `p1_pixel_balance.json` `metrics.pooled_pixel_shares`; figures `p1_class_balance_bars.png`, `p1_pixel_balance.png` (§6).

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
**Key finding: official train↔test leakage** (tier-1 duplicates, NCC ≥ 0.98 with all 8 dihedral transforms, threshold locked in P1.3b)
- **566 of 1,000 official test images (56.6%) have a near-duplicate in the official train set** — `reports/metrics/p1_dup_threshold_decision.json` `metrics.leakage_at_0.98`. A clean-t1 subset would keep 434 images (preview; final lists are P2). The result is flat across thresholds (table below). → **D-018: the internal grouped hold-out is the headline test; the official test is reported as "paper-comparable, leakage-affected".**

| Class | test images | with a train match at 0.98 | clean-t1 preview: kept |
|---|---|---|---|
| glioma | 254 | 69 / 254 = 27.2% | 185 |
| meningioma | 306 | 278 / 306 = 90.8% | 28 |
| pituitary | 300 | 219 / 300 = 73.0% | 81 |
| no tumor | 140 | 0 / 140 = 0.0% | 140 |
| **all test** | 1000 | 566 / 1000 = 56.6% | 434 |

- **No-tumor: 0 of 140**, a natural control: consistent with the no-tumor images coming from a different source than the tumor classes (D-018; §1 shows different sizes, storage mode and JPEG tables), they were never copied between train and test. The source itself is not proven by this audit. Meningioma (90.8%) and pituitary (73.0%) are the most affected, glioma the least (27.2%).
- **Cause of the leak** (for each leaked test image, the cause of its best train match; `reports/metrics/p1_dup_pairs_random.json` `metrics.leaked_test_images_cause_of_best_train_match`; the split into pair categories is in `p1_dup_causes.json`):

| Cause | leaked test images | gl | me | pi | no |
|---|---|---|---|---|---|
| exact byte copy (same file) | 7 (1.2%) | 0 | 2 | 5 | 0 |
| pixel-identical, different bytes (re-encode) | 94 (16.6%) | 0 | 94 | 0 | 0 |
| mirrored copy (flipH) | 462 (81.6%) | 69 | 179 | 214 | 0 |
| same pixels, other size/mode/JPEG table | 0 (0.0%) | 0 | 0 | 0 | 0 |
| near-identical, identity transform (rescaled / re-cropped) | 3 (0.5%) | 0 | 3 | 0 | 0 |

  Most leaked test images (462 of 566) are **horizontally mirrored copies** of a train image; 101 are pixel-identical to a train image (the same picture stored with different file bytes; measured: for these train↔test pairs size, colour mode (RGB/RGB) and JPEG tables are identical, so only file-level bytes differ — D-018's context text says "L vs RGB", which this measurement does not show; flagged to the Director). All 94 pixel-identical-but-not-byte-identical leaked images are meningioma. The wider NCC audit (visual verdicts in the block below) found no rotated copies at ≥ 0.97.
- **Sensitivity to the threshold** — `reports/metrics/p1_dup_threshold_decision.json` `metrics.sensitivity`:

| NCC ≥ | test images with a train match |
|---|---|
| 0.97 | 569 / 1000 = 56.9% |
| 0.98 | 566 / 1000 = 56.6% |
| 0.99 | 566 / 1000 = 56.6% |

- **Evidence figures:** `reports/figures/p1_dup_pairs_random.png` (random, unselected sample of 24 of the 566 leaked test images, seed 42: test image | train image as stored | difference after alignment; class mix of the sample {'gl': 3, 'me': 10, 'pi': 11, 'no': 0} vs population {'gl': 69, 'me': 278, 'pi': 219, 'no': 0} — `reports/metrics/p1_dup_pairs_random.json` `metrics.class_distribution`), `p1_dup_pairs_boundary.png` and `p1_dup_pairs_reference.png` (sheets used to choose the threshold), `p1_dup_threshold_sweep.png`, `p1_dup_nn_hist.png`.

**Label conflicts (D-018 item 2)** — the same picture under two tumor labels; `data/processed/label_conflicts.csv` (6 rows = both members of 3 pairs at NCC ≥ 0.98, built by `btmri.audit.label_conflicts`; path and basenames also in `reports/metrics/p1_dup_threshold_decision.json` `metrics.label_conflicts`; figure `reports/figures/p1_dup_label_conflicts.png`). D-018 excludes these images from training, dev folds, internal-test and clean sets; nothing is removed in P1. `transform` = transform that maps the partner onto this image.

| basename | split | folder label | class | plane | partner | partner class | NCC | transform | mode |
|---|---|---|---|---|---|---|---|---|---|
| `brisc2025_test_00426_me_co_t1.jpg` | test | meningioma | me | co | `brisc2025_test_00826_pi_co_t1.jpg` | pi | 0.9999 | flipH | L |
| `brisc2025_test_00826_pi_co_t1.jpg` | test | pituitary | pi | co | `brisc2025_test_00426_me_co_t1.jpg` | me | 0.9999 | flipH | RGB |
| `brisc2025_train_01447_me_ax_t1.jpg` | train | meningioma | me | ax | `brisc2025_train_03595_pi_ax_t1.jpg` | pi | 0.9999 | flipH | L |
| `brisc2025_train_01544_me_ax_t1.jpg` | train | meningioma | me | ax | `brisc2025_train_03551_pi_ax_t1.jpg` | pi | 0.9999 | flipH | L |
| `brisc2025_train_03551_pi_ax_t1.jpg` | train | pituitary | pi | ax | `brisc2025_train_01544_me_ax_t1.jpg` | me | 0.9999 | flipH | RGB |
| `brisc2025_train_03595_pi_ax_t1.jpg` | train | pituitary | pi | ax | `brisc2025_train_01447_me_ax_t1.jpg` | me | 0.9999 | flipH | RGB |

**Split-grouping inputs (D-018 item 1)** — union-find at looser thresholds, exact pairs always included, on the graph over all 6,000 images and on official-train images only (train-train edges). D-018 revisit trigger: largest group > 2% of train (100 images). `reports/metrics/p1_duplicates_near.json` `metrics.split_grouping_inputs`. Any threshold above the trigger: **none** (largest group over all thresholds 22 images, 0.44% of train).

| NCC ≥ | all images: largest group (% of train) | train in non-singleton groups | non-singleton groups | groups > 10 images | train only: largest group (% of train) | train in non-singleton groups | non-singleton groups | groups > 10 images | > 2% of train? |
|---|---|---|---|---|---|---|---|---|---|
| 0.93 | 22 (0.44%) | 3146 (62.9%) | 1382 | 26 | 19 (0.38%) | 2787 (55.7%) | 1027 | 5 | no |
| 0.94 | 17 (0.34%) | 3075 (61.5%) | 1537 | 13 | 13 (0.26%) | 2649 (53.0%) | 1103 | 2 | no |
| 0.95 | 14 (0.28%) | 3001 (60.0%) | 1638 | 1 | 8 (0.16%) | 2530 (50.6%) | 1150 | 0 | no |
| 0.96 | 12 (0.24%) | 2940 (58.8%) | 1718 | 1 | 6 (0.12%) | 2431 (48.6%) | 1176 | 0 | no |
| 0.97 | 6 (0.12%) | 2899 (58.0%) | 1735 | 0 | 5 (0.10%) | 2376 (47.5%) | 1172 | 0 | no |
| 0.98 | 6 (0.12%) | 2882 (57.6%) | 1732 | 0 | 3 (0.06%) | 2357 (47.1%) | 1168 | 0 | no |

At 0.98 the all-image numbers equal the P1.3 / P1.3b numbers (largest group 6; 2,882 train images in non-singleton clusters). The train-only graph is smaller (2,357 train images, largest group 3) because it drops all edges that go through test images: a train image whose only partner is a test image is a singleton there. The 2,357 equals the number of train images with another train image at ≥ 0.98 (`p1_duplicates_near.json` sweep). For the split groups of P2 the all-image graph is the relevant one, so that no copy crosses the internal-test boundary.

---

- **Threshold status: LOCKED at 0.98 in P1.3b (Sub-Director; see the P1.3b block below).** In P1.3 it was provisional; the numbers in this section were computed for all candidate thresholds, candidate clusters at 0.97 / 0.98 / 0.985 / 0.99 are saved in `data/processed/dup_clusters_t1_candidates.parquet`. Method: 64×64 grayscale (INTER_AREA, non-square images squashed), mean-centred, L2-normalised, maximum NCC over the 8 dihedral transforms, float32 on GPU with TF32 off, self-pairs excluded, 6,000 classification images only (the segmentation copies are a mapping, D-005); zero-norm images: 0; max-over-D4 symmetry check max |S[i,j]−S[j,i]| = 1.2e-07 on 1000 pairs (limit 1e-05); GPU time 0.9 s — `reports/metrics/p1_duplicates_near.json` `metrics.method`, `metrics.symmetry_check`.

- **RED FLAG / escalation (D-001 "revisit if > 5% train↔test near-duplicates").** At the provisional 0.98, **566 of 1,000 test images (56.6%) have a train match**, against a 5% limit — `reports/metrics/p1_duplicates_near.json` `metrics.sweep[threshold=0.98].test_with_train_match`. The count is almost the same at every threshold from 0.97 to 0.995 (56.9% → 56.5%), so the verdict does not depend on the threshold. I verified a random sample of 30 train↔test pairs independently at 256×256 with cubic interpolation and float64: minimum NCC 0.9965, median 0.9997 (one-off check, see `PHASE_1_LOG.md`; not a saved metric).

- **Exact duplicates (D-005 tier 1)** — `reports/metrics/p1_duplicates_exact.json`:

| Key | groups | images in groups | pairs train-train | pairs test-test | pairs train↔test | test images with a train twin | cross-class groups | cross-plane groups |
|---|---|---|---|---|---|---|---|---|
| file sha256 | 46 | 96 | 41 | 5 | 9 | 7 / 1000 = 0.7% | 0 | 13 |
| decoded grayscale pixels | 134 | 278 | 41 | 8 | 110 | 101 / 1000 = 10.1% | 0 | 13 |

  94 pixel-identical groups are not byte-identical. For the pairs between them the size, mode and JPEG table are identical, so only file-level bytes differ; 101 of the 104 such pairs straddle train and test. These are certain duplicates at any threshold. 7 test images (0.7%) have a byte-identical train twin, 101 (10.1%) a pixel-identical one.

- **Near-duplicates: threshold sweep** (counts of pairs with NCC ≥ threshold; % recomputed from counts, e.g. at 0.98: 566/1000 = 56.6%; "cluster" = connected component of pairs ≥ threshold plus exact pairs) — `reports/metrics/p1_duplicates_near.json` `metrics.sweep`:

| NCC ≥ | pairs train-train | test-test | train↔test | cross-class | cross-plane | test with a train match | train with another train match | train in non-singleton cluster | test in non-singleton cluster | clusters spanning train↔test | largest cluster (size, % of train) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.90 | 4530 | 137 | 2025 | 131 | 66 | 727/1000 = 72.7% | 66.2% | 71.0% | 77.7% | 521 | 97 (1.94%) |
| 0.92 | 3215 | 115 | 1518 | 39 | 44 | 677/1000 = 67.7% | 59.1% | 65.5% | 72.5% | 538 | 22 (0.44%) |
| 0.94 | 2014 | 90 | 1028 | 10 | 33 | 631/1000 = 63.1% | 53.0% | 61.5% | 68.4% | 549 | 17 (0.34%) |
| 0.95 | 1622 | 75 | 841 | 7 | 33 | 612/1000 = 61.2% | 50.6% | 60.0% | 66.8% | 557 | 14 (0.28%) |
| 0.96 | 1325 | 63 | 680 | 3 | 29 | 582/1000 = 58.2% | 48.6% | 58.8% | 65.4% | 555 | 12 (0.24%) |
| 0.97 | 1230 | 59 | 626 | 3 | 29 | 569/1000 = 56.9% | 47.5% | 58.0% | 64.9% | 551 | 6 (0.12%) |
| 0.98 (locked) | 1210 | 58 | 616 | 3 | 29 | 566/1000 = 56.6% | 47.1% | 57.6% | 64.4% | 549 | 6 (0.12%) |
| 0.985 | 1202 | 58 | 615 | 3 | 29 | 566/1000 = 56.6% | 46.9% | 57.4% | 64.4% | 549 | 6 (0.12%) |
| 0.99 | 1200 | 56 | 611 | 3 | 29 | 566/1000 = 56.6% | 46.8% | 57.4% | 64.4% | 551 | 6 (0.12%) |
| 0.995 | 1199 | 52 | 608 | 3 | 29 | 565/1000 = 56.5% | 46.8% | 57.4% | 63.9% | 552 | 6 (0.12%) |

  Nearest-neighbour NCC quantiles — `reports/metrics/p1_duplicates_near.json` `metrics.nn_ncc_quantiles` (values marginally above 1 are float32 rounding, max 1.000007):

| Series | p50 | p90 | p95 | p99 | max |
|---|---|---|---|---|---|
| train_any | 0.9999 | 0.9999 | 1.0000 | 1.0000 | 1.0000 |
| test_any | 0.9999 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| train_vs_other_train | 0.9535 | 0.9999 | 0.9999 | 1.0000 | 1.0000 |
| test_vs_train | 0.9999 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

  The distribution has three parts: a continuum of ordinary neighbours up to about 0.96, an almost empty gap between 0.97 and 0.995, and a very large spike at ≈ 1.0. The sweep curve is therefore flat from 0.97 to 0.995 (pairs 1915 → 1859), and the choice inside the allowed range 0.97–0.99 changes the pair count by 48 (2.5%). It moves the cluster membership of only the boundary pairs.

- **Causes at 0.98** — `reports/metrics/p1_dup_causes.json` `metrics.by_threshold`:
  - Transforms: flipH 1660, id 224. **1660 of 1884 pairs (88%) are horizontally mirrored copies**, 477 of them across train and test. No rotated copy exists at NCC ≥ 0.97 (only `id` and `flipH`); 17 rot180-type pairs appear only between 0.90 and 0.97 (count from `data/processed/dup_pairs_t1.parquet`, not a saved metric). The mirrored copies point at flip augmentation upstream of BRISC, which the exact-hash deduplication it advertises cannot see.
  - Class pairs: gl-gl 170, me-me 867, me-pi 3, pi-pi 830, no-no 14. Plane pairs: ax-ax 657, ax-co 15, ax-sa 8, co-co 611, co-sa 6, sa-sa 587.
  - **Cross-class pairs (3, all me↔pi, NCC ≈ 0.9999 — the same picture under two labels = label-conflict signal; red flag):**
  - `brisc2025_test_00426_me_co_t1.jpg` (me) ↔ `brisc2025_test_00826_pi_co_t1.jpg` (pi): NCC 0.9999, transform flipH, test-test
  - `brisc2025_train_01447_me_ax_t1.jpg` (me) ↔ `brisc2025_train_03595_pi_ax_t1.jpg` (pi): NCC 0.9999, transform flipH, train-train
  - `brisc2025_train_01544_me_ax_t1.jpg` (me) ↔ `brisc2025_train_03551_pi_ax_t1.jpg` (pi): NCC 0.9999, transform flipH, train-train
  - Cross-plane pairs: 29 (e.g. an axial slice labelled `ax` in test and `co` in train; reference pair R1). The plane code in the file name is therefore not always reliable, which is consistent with the plane-count difference E-1 in §0 (not proven to be the same cause).
  - Cause categories, count (train-train / test-test / train↔test) at each candidate threshold:

| Cause | 0.97 | 0.98 | 0.985 | 0.99 |
|---|---|---|---|---|
| exact byte copy | 55 (41/5/9) | 55 (41/5/9) | 55 (41/5/9) | 55 (41/5/9) |
| pixel-identical re-encode (bytes differ) | 104 (0/3/101) | 104 (0/3/101) | 104 (0/3/101) | 104 (0/3/101) |
| mirrored / rotated copy | 1669 (1153/35/481) | 1660 (1148/35/477) | 1659 (1147/35/477) | 1659 (1147/35/477) |
| same pixels, different size/mode/JPEG table | 35 (10/8/17) | 35 (10/8/17) | 35 (10/8/17) | 35 (10/8/17) |
| near-identical, identity transform (adjacent slice / re-crop?) | 52 (26/8/18) | 30 (11/7/12) | 22 (4/7/11) | 14 (2/5/7) |

- **Visual review material for the threshold decision** (verdicts are in the P1.3b block below; originally listed in `reports/metrics/p1_dup_boundary_pairs.json`, field `verdict`): band [0.96,0.97): 8 pairs (5 train-test, 0 cross-class); band [0.97,0.98): 8 pairs (4 train-test, 0 cross-class); band [0.98,0.99): 8 pairs (4 train-test, 0 cross-class). Builder's description only: in [0.96, 0.98) the pairs show the same anatomy with visible slice-to-slice differences (adjacent slices of one patient, difference maps with structure); in [0.98, 0.99) pairs #17–#22 are the same slice re-exported at other sizes (difference maps nearly black), #23–#24 are less clear.
- **Figures** (all in `reports/figures/`):
  - `p1_dup_threshold_sweep.png` — left: pair counts vs threshold (log y) for the three pair types; right: % of test images with a train match and % of images in non-singleton clusters; dashed lines at 0.97 / 0.98 / 0.99.
  - `p1_dup_nn_hist.png` — each image's nearest-neighbour NCC (train, test, test→train), full range and 0.90–1.00 zoom, log y.
  - `p1_dup_pairs_boundary.png` — 24 numbered pairs (#1–#24) in bands [0.96, 0.97), [0.97, 0.98), [0.98, 0.99): A | T(B) | z-scored difference | B original, caption with NCC, transform, split/class/plane.
  - `p1_dup_pairs_reference.png` — R1–R4 (NCC ≥ 0.995, "certainly same") and R5–R8 (NCC 0.93–0.95, "certainly different").
- Done in P1.3b: final threshold and the `dup_cluster_t1` columns in `metadata.parquet` (block below). Not done (P2): drop actions.

#### P1.3b — locked threshold, verdicts, leakage breakdown, clean-t1 preview (run P1-AUD-009 `0.98`)
- **Threshold locked: tier-1 NCC = 0.98** (allowed 0.97–0.99). Decision text, verbatim (Sub-Director, 2026-11-24): "Tier-1 NCC threshold = 0.98 (allowed 0.97–0.99). Reason: visual review of p1_dup_pairs_boundary.png — all 16 pairs in 0.96–0.98 (#1–#16) are different images (neighbouring slices, several with consecutive file indices → likely same patient, tier-2 matter); all 8 pairs in 0.98–0.99 (#17–#24) are the same image rescaled/re-cropped (B sizes 214×216 … 552×527); reference R1–R4 same, R5–R8 different. 0.98 is the lowest threshold at which reviewed pairs are consistently the same image; NN-NCC histogram shows a gap ~0.965–0.995; sensitivity: % test with train match 56.9% (0.97) / 56.6% (0.98) / 56.6% (0.99)." — `reports/metrics/p1_dup_threshold_decision.json` `metrics.decision`, `metrics.reason`.
- **Escalation E-2** (recorded, no action taken by the Builder): 566/1,000 official test images (56.6%) have a train near-duplicate at 0.98; limit 5%. Escalated by the Sub-Director to the Director on 2026-11-24 ~22:40. The Director's response is amendment A8 / D-018 (internal grouped hold-out as headline test). — `reports/metrics/p1_dup_threshold_decision.json` `metrics.escalation_E2`.
- **Cluster columns** `dup_cluster_t1`, `dup_cluster_t1_size`, `dup_cluster_t1_has_train`, `dup_cluster_t1_has_test`, `dup_cluster_t1_spans_splits`, `test_has_train_match_t1` were added to `data/processed/metadata.parquet` by `btmri.audit.assign_clusters` (runs after `metadata` in `make audit`; the 47 P1.2 columns are unchanged, checked by column hashes). `test_has_train_match_t1` is NA for train rows. P2 will union these clusters with cropped-image clusters and the wider split groups (D-005, D-018).

**Sensitivity of the verdict to the threshold** — `reports/metrics/p1_dup_threshold_decision.json` `metrics.sensitivity` (copied from `p1_duplicates_near.json`):

| NCC ≥ | pairs train-train / test-test / train↔test | test with a train match | train in non-singleton cluster | cross-class pairs | largest cluster (size, % of train) |
|---|---|---|---|---|---|
| 0.97 | 1230 / 59 / 626 | 569/1000 = 56.9% | 58.0% | 3 | 6 (0.12%) |
| 0.98 | 1210 / 58 / 616 | 566/1000 = 56.6% | 57.6% | 3 | 6 (0.12%) |
| 0.99 | 1200 / 56 / 611 | 566/1000 = 56.6% | 57.4% | 3 | 6 (0.12%) |

**Visual verdicts** (reviewer: Sub-Director (visual), 2026-11-24; sheets `p1_dup_pairs_boundary.png` #1–#24 and `p1_dup_pairs_reference.png` R1–R8) — `reports/metrics/p1_dup_boundary_pairs.json` (`verdict`, `verdict_summary`). Caption check: all 32 shown pairs match `metadata.parquet` (mismatches 0).

| Pair | Band | NCC | T(B) | Type | Verdict |
|---|---|---|---|---|---|
| #1 | [0.96,0.97) | 0.9678 | id | train-train | different images (neighbouring slice; likely same patient) |
| #2 | [0.96,0.97) | 0.9640 | id | train-train | different images (neighbouring slice; likely same patient) |
| #3 | [0.96,0.97) | 0.9638 | flipH | train-test | different images (neighbouring slice; likely same patient) |
| #4 | [0.96,0.97) | 0.9634 | flipH | train-test | different images (neighbouring slice; likely same patient) |
| #5 | [0.96,0.97) | 0.9618 | id | train-test | different images (neighbouring slice; likely same patient) |
| #6 | [0.96,0.97) | 0.9617 | id | train-train | different images (neighbouring slice; likely same patient) |
| #7 | [0.96,0.97) | 0.9612 | id | train-test | different images (neighbouring slice; likely same patient) |
| #8 | [0.96,0.97) | 0.9612 | flipH | train-test | different images (neighbouring slice; likely same patient) |
| #9 | [0.97,0.98) | 0.9796 | id | train-test | different images (neighbouring slice; likely same patient) |
| #10 | [0.97,0.98) | 0.9792 | id | train-train | different images (neighbouring slice; likely same patient) |
| #11 | [0.97,0.98) | 0.9747 | id | train-test | different images (neighbouring slice; likely same patient) |
| #12 | [0.97,0.98) | 0.9743 | flipH | train-test | different images (neighbouring slice; likely same patient) |
| #13 | [0.97,0.98) | 0.9734 | flipH | train-test | different images (neighbouring slice; likely same patient) |
| #14 | [0.97,0.98) | 0.9731 | id | train-train | different images (neighbouring slice; likely same patient) |
| #15 | [0.97,0.98) | 0.9720 | id | train-train | different images (neighbouring slice; likely same patient) |
| #16 | [0.97,0.98) | 0.9703 | flipH | train-train | different images (neighbouring slice; likely same patient) |
| #17 | [0.98,0.99) | 0.9878 | id | train-test | same image (rescaled/re-cropped copy) |
| #18 | [0.98,0.99) | 0.9878 | id | train-train | same image (rescaled/re-cropped copy) |
| #19 | [0.98,0.99) | 0.9878 | id | test-test | same image (rescaled/re-cropped copy) |
| #20 | [0.98,0.99) | 0.9872 | id | train-test | same image (rescaled/re-cropped copy) |
| #21 | [0.98,0.99) | 0.9872 | id | train-train | same image (rescaled/re-cropped copy) |
| #22 | [0.98,0.99) | 0.9872 | id | train-test | same image (rescaled/re-cropped copy) |
| #23 | [0.98,0.99) | 0.9836 | id | train-test | same image (rescaled/re-cropped copy) |
| #24 | [0.98,0.99) | 0.9832 | id | train-train | same image (rescaled/re-cropped copy) |
| R1 | [0.995,1.0] | 0.9999 | flipH | train-test | same image (mirrored copy) |
| R2 | [0.995,1.0] | 0.9999 | flipH | train-train | same image (mirrored copy) |
| R3 | [0.995,1.0] | 0.9999 | flipH | train-train | same image (mirrored copy) |
| R4 | [0.995,1.0] | 0.9999 | flipH | test-test | same image (mirrored copy) |
| R5 | [0.93,0.95] | 0.9373 | id | train-test | different images |
| R6 | [0.93,0.95] | 0.9353 | id | train-train | different images |
| R7 | [0.93,0.95] | 0.9316 | id | train-test | different images |
| R8 | [0.93,0.95] | 0.9312 | id | train-test | different images |

**Leakage at 0.98 by class and plane** (test images; both rules give the same count) — `reports/metrics/p1_dup_threshold_decision.json` `metrics.leakage_at_0.98`:

| Class | test images | direct train match (nn rule) | tier-1 cluster contains a train image (D-007 rule) | clean-t1 PREVIEW: kept | removed |
|---|---|---|---|---|---|
| glioma | 254 | 69 (27.2%) | 69 (27.2%) | 185 (72.8%) | 69 |
| meningioma | 306 | 278 (90.8%) | 278 (90.8%) | 28 (9.2%) | 278 |
| pituitary | 300 | 219 (73.0%) | 219 (73.0%) | 81 (27.0%) | 219 |
| no tumor | 140 | 0 (0.0%) | 0 (0.0%) | 140 (100.0%) | 0 |
| **all test** | 1000 | 566 (56.6%) | 566 (56.6%) | 434 (43.4%) | 566 |

| Plane | test images | direct train match (nn rule) | tier-1 cluster contains a train image (D-007 rule) | clean-t1 PREVIEW: kept | removed |
|---|---|---|---|---|---|
| axial | 398 | 235 (59.0%) | 235 (59.0%) | 163 (41.0%) | 235 |
| coronal | 305 | 173 (56.7%) | 173 (56.7%) | 132 (43.3%) | 173 |
| sagittal | 297 | 158 (53.2%) | 158 (53.2%) | 139 (46.8%) | 158 |
| **all test** | 1000 | 566 (56.6%) | 566 (56.6%) | 434 (43.4%) | 566 |

The nearest-neighbour rule and the cluster rule coincide: 0 test images are in a train-containing cluster without a direct train match (no chain-only cases) — `metrics.leakage_at_0.98.chain_explanation`. The no-tumor class has no train match at all (0 of 140): it comes from a different source and acts as a natural control.

**Clean-t1 PREVIEW** (label: preview — final clean lists are P2; rule: a test image is kept iff its tier-1 cluster contains no train image; nothing is removed) — `reports/metrics/p1_dup_threshold_decision.json` `metrics.clean_t1_preview`: 434 of 1,000 test images would be kept. Kept / total per class × plane:

| Class | ax | co | sa |
|---|---|---|---|
| glioma | 51 / 85 | 53 / 81 | 81 / 88 |
| meningioma | 14 / 137 | 11 / 86 | 3 / 83 |
| pituitary | 46 / 124 | 20 / 90 | 15 / 86 |
| no tumor | 52 / 52 | 48 / 48 | 40 / 40 |

Transforms of the train↔test pairs at 0.98, per class (pairs, not images) — `metrics.leakage_at_0.98.train_test_pair_transforms_per_class`:

| Class | flipH | id | other |
|---|---|---|---|
| glioma | 69 | 0 | 0 |
| meningioma | 183 | 132 | 0 |
| pituitary | 225 | 7 | 0 |
| no tumor | 0 | 0 | 0 |
| all | 477 | 139 | 0 |

**Label conflicts at ≥ 0.98** (3 pairs, 6 images; the same picture under two labels; none crosses train↔test; nothing removed here; the 6 images go to `label_conflicts.csv` in P2 per D-018) — `reports/metrics/p1_dup_threshold_decision.json` `metrics.label_conflicts`; figure `reports/figures/p1_dup_label_conflicts.png` (A | T(B) | z-scored difference | B original, one row per pair):

| # | Pair | NCC | T(B) | Type | modes (A / B) | sizes (A / B) |
|---|---|---|---|---|---|---|
| LC1 | `brisc2025_test_00426_me_co_t1.jpg` (me) ↔ `brisc2025_test_00826_pi_co_t1.jpg` (pi) | 0.9999 | flipH | test-test | L / RGB | 512x512 / 512x512 |
| LC2 | `brisc2025_train_01447_me_ax_t1.jpg` (me) ↔ `brisc2025_train_03595_pi_ax_t1.jpg` (pi) | 0.9999 | flipH | train-train | L / RGB | 512x512 / 512x512 |
| LC3 | `brisc2025_train_01544_me_ax_t1.jpg` (me) ↔ `brisc2025_train_03551_pi_ax_t1.jpg` (pi) | 0.9999 | flipH | train-train | L / RGB | 512x512 / 512x512 |

In each pair one copy is stored as greyscale (L) and the other as RGB; the two labels are different tumor classes (me vs pi).

**Cross-plane pairs at ≥ 0.98:** 29 pairs — per plane combination {'ax-co': 15, 'ax-sa': 8, 'co-sa': 6}, per type {'train-train': 18, 'train-test': 8, 'test-test': 3} — `reports/metrics/p1_dup_threshold_decision.json` `metrics.cross_plane_pairs` (full list there). The same slice carries two different plane codes in the file names, so the filename plane code is not always reliable.

**Caption check for reference pair R4:** the figure caption comes from the pairs table, which is built from `metadata.parquet`; all 32 captions were verified against the metadata (0 mismatches); R4 is `pi/ax` for both images. The committed figure is correct; the "pi/sa" reading came from an earlier render in which the "A" tile title overprinted the caption line (fixed before the P1.3 commit).

**For the P1.4 outlier review** (list only, no conclusions) — `reports/metrics/p1_dup_threshold_decision.json` `metrics.flag_for_outlier_review`:
  - cluster `c00260` (size 4): `test_00261_me_ax` RGB 530×526 int_mean 87.8 int_std 76.7 near_black 0.140 brain_frac 0.714; `test_00314_me_ax` RGB 214×216 int_mean 87.8 int_std 76.8 near_black 0.140 brain_frac 0.673; `train_01303_me_ax` RGB 214×216 int_mean 87.8 int_std 76.8 near_black 0.140 brain_frac 0.673; `train_01384_me_ax` RGB 530×526 int_mean 87.8 int_std 76.7 near_black 0.140 brain_frac 0.714
  - cluster `c00264` (size 4): `test_00265_me_ax` RGB 441×427 int_mean 63.0 int_std 50.8 near_black 0.041 brain_frac 0.612; `test_00305_me_ax` RGB 224×219 int_mean 62.9 int_std 50.3 near_black 0.050 brain_frac 0.609; `train_01250_me_ax` RGB 441×427 int_mean 63.0 int_std 50.8 near_black 0.041 brain_frac 0.612; `train_01294_me_ax` RGB 224×219 int_mean 62.9 int_std 50.3 near_black 0.050 brain_frac 0.609

*Figure captions:* `p1_dup_label_conflicts.png` — the three label-conflict pairs, each as A | T(B) | z-scored difference (fixed 0–2 SD scale; near-black = identical content) | B at original resolution, caption with both labels.

- Cropped-image re-run and tier-2 neighbours (P2): done, see §9.3 — the cropped pass adds pairs the raw pass misses and vice versa, tier-2 (centered cosine ≥ 0.87) adds 287 pool-pool pairs beyond NCC 0.93, 0% cross-class (`reports/metrics/p2_split_groups.json` → `metrics.final_choice.n_tier2_pairs_added_pool_pool_beyond_ncc_0.93`, `added_cross_class_share`); sweeps in `reports/metrics/p2_duplicates_tier2.json`, figure `reports/figures/p2_tier2_sweep.png`.
- Actions taken (P2): done, see §9.1 — 38 exact duplicates flagged `dedup_drop` (keep first by index), 43 `plane_label_noisy` images flagged, nothing else deleted (`reports/metrics/p2_dedup_actions.json` → `metrics.n_dropped`, `metrics.plane_label_noisy.n_images`); near-duplicates are handled by split groups and clean lists (§9.3, §10).

## 3. Missing values (rubric step 3)

_P1.4, runs P1-AUD-011 (missing), P1-AUD-012 (imputation demo). Nothing deleted or modified; every action is a recommendation for P2._

**Metadata cells.** 6000 rows × 53 columns: true missing cells = **0**; structural NA cells (do not apply) = 22,350 (`reports/metrics/p1_missing_summary.json` → `metrics.total_true_missing_cells`, `metrics.metadata_columns`).

| Column with NA | NA n | NA % | structural n | true missing n | why structural |
|---|---|---|---|---|---|
| `seg_image_rel_path` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `mask_rel_path` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `jpeg_qt_chroma_mean` | 2,866 | 47.8 | 2,866 | 0 | grayscale (mode L) JPEG has no chroma quantisation table |
| `mask_area_px` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `mask_area_pct` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `mask_n_components` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `mask_n_unique_raw` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `mask_is_binary_raw` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `mask_nonbinary_px_frac` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `mask_ambiguous_px` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `mask_size_matches_image` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `mask_centroid_x_norm` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `mask_centroid_y_norm` | 1,207 | 20.1 | 1,207 | 0 | no-tumor image: no mask exists (D-013 generates empty masks later) |
| `test_has_train_match_t1` | 5,000 | 83.3 | 5,000 | 0 | question applies to test images only (NA on train rows) |

Source: `reports/metrics/p1_missing_summary.json` → `metrics.metadata_columns`. All other columns have 0 NA.

**Image-issue categories** (population = all 6,000 images, or the 4,793 tumor images for mask checks; "rubric <5%" = would the rubric's delete-if-<5% rule allow deletion; the recommended action follows our decisions):

| Category | n | % of population | rubric <5% rule | Recommended P2 action |
|---|---|---|---|---|
| unreadable_or_corrupt_image | 0 | 0.00 (of 6,000) | nothing to delete | none found; if any: exclude and list (D-003) |
| tumor_image_without_mask | 0 | 0.00 (of 4,793) | nothing to delete | none found; if any: exclude from segmentation only |
| mask_without_image | 0 | 0.00 (of 4,793) | nothing to delete | none found |
| empty_mask_on_tumor_image | 0 | 0.00 (of 4,793) | nothing to delete | none found; D-013 generates empty masks for no-tumor images in data/processed/ only |
| raw_mask_non_binary_ringing | 4,793 | 100.00 (of 4,793) | rule does NOT allow deletion | resolved by binarizing at 127 (CLAUDE.md §5); 0 ambiguous pixels in the 32-223 band |
| mask_ambiguous_pixels | 0 | 0.00 (of 4,793) | nothing to delete | none found |
| mask_image_size_mismatch | 0 | 0.00 (of 4,793) | nothing to delete | none found |
| folder_vs_filename_label_disagreement | 0 | 0.00 (of 6,000) | nothing to delete | none found; if any: list, never silently fix (CLAUDE.md §5) |
| label_conflict_same_picture_two_labels | 6 | 0.10 (of 6,000) | rule allows deletion | exclude from training, dev folds, internal-test and clean sets (D-018); stay in the official test row only |
| plane_label_inconsistency_cross_plane_pair_ge_0.98 | 43 | 0.72 (of 6,000) | rule allows deletion | none in P2 (no relabelling); flag for the D-014 plane evaluation |
| brain_frac_below_0.20 | 24 | 0.40 (of 6,000) | rule allows deletion | D-004 crop-fallback candidates: check the fallback fires and the crop is sane in P2 |
| mask_multi_component | 238 | 4.97 (of 4,793) | rule allows deletion | informational: relevant for the D-015 location description (largest component vs union) |

Source: `reports/metrics/p1_missing_summary.json` → `metrics.image_issue_categories` (per split × class counts and ≤10 examples per category are in the same JSON). Files verified by opening every image and mask with PIL: 6,000 images, 4,793 masks, 0 unreadable, 0 orphan masks. The non-binary-mask row is the known JPEG-like ringing in the PNG masks: resolved by binarizing at 127 (0 ambiguous pixels in the 32–223 band). `plane_label_inconsistency` counts the images (not pairs) involved in the 29 cross-plane pairs at NCC ≥ 0.98 (`p1_dup_threshold_decision.json`).

![missing heatmap](../reports/figures/p1_missing_heatmap.png)

*Figure `reports/figures/p1_missing_heatmap.png`: category × split/class counts, every cell annotated; 0 = checked and clean; blue rows = structural NA, orange rows = image issues (log colour scale).*

### Imputation DEMONSTRATION on simulated MCAR — the real metadata has 0 true missing values

Train rows only (n=5,000), 10 numeric features, MCAR rates 5/10/20%, seeds [42, 0, 1], scikit-learn Pipeline(StandardScaler → imputer), KNN k=5; scored on the hidden cells only; nRMSE = RMSE / feature std. Overall nRMSE (mean ± std over seeds; mean of the 10 features):

| MCAR rate | mean | median | KNN (k=5) | best |
|---|---|---|---|---|
| 5% | 1.005 ± 0.064 | 1.027 ± 0.067 | 0.349 ± 0.037 | knn5 |
| 10% | 0.995 ± 0.034 | 1.014 ± 0.036 | 0.475 ± 0.021 | knn5 |
| 20% | 0.990 ± 0.013 | 1.010 ± 0.014 | 0.778 ± 0.005 | knn5 |

Source: `reports/metrics/p1_imputation_demo.json` → `metrics.results_by_rate` (per-feature RMSE and nRMSE are in the same JSON).

![imputation demo](../reports/figures/p1_imputation_demo.png)

*Figure `reports/figures/p1_imputation_demo.png`: DEMONSTRATION on simulated MCAR. Left: nRMSE per feature at 10% (error bars = seed std). Right: overall nRMSE vs rate.*

Reading: mean and median give nRMSE ≈ 1 by construction (a constant guess is as wrong as the feature's spread); KNN uses the other columns and is clearly better, and degrades as more cells are hidden because fewer complete neighbours remain. This is a demonstration of the technique only; no value is imputed anywhere in the pipeline.

## 4. Outliers (rubric step 4)

_P1.4, runs P1-AUD-013 (`p1_outliers.json`) and P1-AUD-014 (`p1_outlier_gallery.json`). Z/IQR limits and the IsolationForest are fitted on TRAIN only and applied to test (L1/L4). Nothing removed or capped._

| Feature | population | Z>3 limits (train) | Z train n (%) | Z test n (%) | IQR limits (train) | IQR train n (%) | IQR test n (%) |
|---|---|---|---|---|---|---|---|
| width | all images | [194, 757] | 29 (0.6%) | 2 (0.2%) | [512, 512] | 880 (17.6%) | 239 (23.9%) |
| height | all images | [278, 694] | 134 (2.7%) | 59 (5.9%) | [512, 512] | 880 (17.6%) | 239 (23.9%) |
| aspect | all images | [0.647, 1.29] | 336 (6.7%) | 81 (8.1%) | [1, 1] | 483 (9.7%) | 176 (17.6%) |
| file_bytes | all images | [-7.65e+03, 5.47e+04] | 20 (0.4%) | 4 (0.4%) | [1.08e+03, 4.48e+04] | 56 (1.1%) | 10 (1.0%) |
| int_mean | all images | [4.44, 84] | 76 (1.5%) | 39 (3.9%) | [9.78, 77.1] | 114 (2.3%) | 49 (4.9%) |
| int_std | all images | [18.1, 70.9] | 105 (2.1%) | 38 (3.8%) | [25.7, 61.8] | 249 (5.0%) | 76 (7.6%) |
| near_black_frac | all images | [-0.022, 0.88] | 0 (0.0%) | 0 (0.0%) | [-0.000255, 0.863] | 0 (0.0%) | 0 (0.0%) |
| brain_frac | all images | [0.135, 0.907] | 18 (0.4%) | 15 (1.5%) | [0.149, 0.892] | 21 (0.4%) | 16 (1.6%) |
| mask_area_pct | tumor images only | [-2.52, 5.81] | 73 (1.9%) | 36 (4.2%) | [-1.34, 4.17] | 228 (5.8%) | 95 (11.0%) |
| mask_n_components | tumor images only | [0.276, 1.84] | 193 (4.9%) | 45 (5.2%) | [1, 1] | 193 (4.9%) | 45 (5.2%) |

Note: Z on log(file_bytes): train 26 (0.5%), test 6 (0.6%). `mask_n_components` has IQR = 0, so IQR flags every multi-component mask. Per-class breakdowns: `p1_outliers.json` → `metrics.per_feature.<feature>.{zscore,iqr}.<split>.per_class`.

**IsolationForest** (StandardScaler → IsolationForest, contamination 0.02, random_state 42, 8 features, fit on train): flagged train 100/5000 (2.00%), test 63/1000 (6.30%). Per class (train / test %): gl 0.0 / 0.0; me 4.7 / 18.0; pi 0.3 / 0.0; no 3.2 / 5.7. Top-20 train and top-10 test lists: `metrics.isolation_forest.top20_train / top10_test`.

**Union of methods** (any-feature Z, any-feature IQR, IsolationForest), % of split:

| Rule | train n (%) | test n (%) |
|---|---|---|
| zscore_any_feature | 806 (16.1%) | 232 (23.2%) |
| iqr_any_feature | 1371 (27.4%) | 329 (32.9%) |
| isolation_forest | 100 (2.0%) | 63 (6.3%) |
| flagged_by_ge1_method | 1371 (27.4%) | 329 (32.9%) |
| flagged_by_ge2_methods | 814 (16.3%) | 238 (23.8%) |

Source: `p1_outliers.json` → `metrics.overall_flags`.

**Class concentration** (flagged % by class; chi-square p of flag vs class, descriptive):

| Rule | split | gl | me | pi | no | p | concentrates (p<0.001 and top/overall ≥ 1.5) |
|---|---|---|---|---|---|---|---|
| zscore_any_feature | train | 11.1 | 10.2 | 6.2 | 42.4 | 2.6e-152 | True (top: no) |
| zscore_any_feature | test | 15.7 | 30.7 | 4.3 | 60.7 | 1.5e-40 | True (top: no) |
| iqr_any_feature | train | 15.3 | 17.4 | 7.7 | 79.9 | <1e-300 | True (top: no) |
| iqr_any_feature | test | 21.3 | 42.5 | 5.7 | 91.4 | 9.2e-75 | True (top: no) |
| isolation_forest | train | 0.0 | 4.7 | 0.3 | 3.2 | 7.9e-22 | True (top: me) |
| isolation_forest | test | 0.0 | 18.0 | 0.0 | 5.7 | 3.0e-23 | True (top: me) |
| flagged_by_ge1_method | train | 15.3 | 17.4 | 7.7 | 79.9 | <1e-300 | True (top: no) |
| flagged_by_ge1_method | test | 21.3 | 42.5 | 5.7 | 91.4 | 9.2e-75 | True (top: no) |
| flagged_by_ge2_methods | train | 11.1 | 10.8 | 6.2 | 42.5 | 1.2e-150 | True (top: no) |
| flagged_by_ge2_methods | test | 15.7 | 32.7 | 4.3 | 60.7 | 5.4e-41 | True (top: no) |

Source: `p1_outliers.json` → `metrics.class_concentration`. Outliers are NOT spread evenly over classes: no-tumor images are flagged most by Z/IQR (they include many small, non-square images, the same file-property differences as the RF-1 shortcut, `p1_type_checks.json` → `shortcut_check`), and IsolationForest flags meningioma and no-tumor almost exclusively. Any outlier removal would therefore change class balance and is not recommended by count alone.

**P1.3b review clusters** (members with train z-scores, IQR flags, IF score): `p1_outliers.json` → `metrics.p1_3b_review_list`. Cluster c00260 members are flagged on int_mean/int_std (high brightness/contrast, RGB), c00264 members mostly not.

**Mask-area extremes** (tumor images; tiny < 0.1 %, huge > 10 % of the image; Z/IQR limits from train):

| split | class | n | min % | median % | max % | tiny | huge | Z flagged | IQR flagged |
|---|---|---|---|---|---|---|---|---|---|
| train | gl | 1147 | 0.053 | 1.56 | 8.89 | 2 | 0 | 35 | 75 |
| train | me | 1329 | 0.009 | 1.67 | 17.35 | 1 | 4 | 37 | 136 |
| train | pi | 1457 | 0.058 | 0.90 | 6.49 | 2 | 0 | 1 | 17 |
| test | gl | 254 | 0.095 | 1.28 | 9.77 | 3 | 0 | 9 | 24 |
| test | me | 306 | 0.208 | 2.07 | 15.45 | 0 | 6 | 27 | 69 |
| test | pi | 300 | 0.082 | 0.70 | 4.88 | 1 | 0 | 0 | 2 |

Source: `p1_outliers.json` → `metrics.mask_area_extremes` (Z upper limit 5.81 %, IQR upper 4.17 %).

![p1_outlier_boxplots](../reports/figures/p1_outlier_boxplots.png)

*Figure `reports/figures/p1_outlier_boxplots.png`: one panel per feature, boxes by class (train), log-y for file_bytes, dashed = train IQR limits.*

![p1_outlier_scatter_iforest](../reports/figures/p1_outlier_scatter_iforest.png)

*Figure `reports/figures/p1_outlier_scatter_iforest.png`: 2-D PCA (fitted on train) of the 8 standardized features; colour = IF flag, marker = class.*

![p1_mask_area_hist](../reports/figures/p1_mask_area_hist.png)

*Figure `reports/figures/p1_mask_area_hist.png`: mask area per tumor class, train vs test, linear and log x, with train Z/IQR limits and the tiny cut-off.*

![p1_outlier_gallery](../reports/figures/p1_outlier_gallery.png)

<!-- p1.6-gallery:start -->
*Figure `reports/figures/p1_outlier_gallery.png`: 36 numbered tiles #O1–#O36 in sections (a)–(e) (IF top-12 train + top-6 test; (b) 4 most extreme bright/high-contrast (z of int_mean/int_std); (c) 4 lowest brain_frac; (d) one member each of clusters c00260 and c00264; (e) 2 typical train images per class).*

**Visual verdicts** (Sub-Director, looking at the gallery; recorded in P1.6; source: `reports/metrics/p1_outlier_gallery.json` → `metrics.tiles[].visual_verdict`; these are visual impressions, not confirmed by any metadata). Nothing is removed in P1; the CT candidate is escalated to the Director at phase end.

| tile | image | class / plane | size | why shown | visual verdict (Sub-Director) |
|---|---|---|---|---|---|
| #O1 | `brisc2025_train_01396_me_ax_t1.jpg` | me / ax | 825×993 | IF top-1 train | genuine MRI; the same meningioma slice at 4 resolutions (rescaled copies across train/test; already clustered); O1 has burned-in text annotations |
| #O2 | `brisc2025_train_01287_me_ax_t1.jpg` | me / ax | 201×251 | IF top-2 train | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization |
| #O3 | `brisc2025_train_03991_pi_co_t1.jpg` | pi / co | 1365×1365 | IF top-3 train | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization |
| #O4 | `brisc2025_train_01296_me_ax_t1.jpg` | me / ax | 200×235 | IF top-4 train | genuine MRI; the same meningioma slice at 4 resolutions (rescaled copies across train/test; already clustered) |
| #O5 | `brisc2025_train_01282_me_ax_t1.jpg` | me / ax | 273×326 | IF top-5 train | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization |
| #O6 | `brisc2025_train_01387_me_ax_t1.jpg` | me / ax | 298×354 | IF top-6 train | genuine MRI; the same meningioma slice at 4 resolutions (rescaled copies across train/test; already clustered) |
| #O7 | `brisc2025_train_02016_me_sa_t1.jpg` | me / sa | 226×214 | IF top-7 train | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization |
| #O8 | `brisc2025_train_01670_me_co_t1.jpg` | me / co | 238×212 | IF top-8 train | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization |
| #O9 | `brisc2025_train_01395_me_ax_t1.jpg` | me / ax | 226×223 | IF top-9 train | FLAIR-like appearance - possibly not T1-CE; flag only |
| #O10 | `brisc2025_train_01657_me_co_t1.jpg` | me / co | 201×207 | IF top-10 train | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization |
| #O11 | `brisc2025_train_02841_no_co_t1.jpg` | no / co | 201×244 | IF top-11 train | no-tumor: appears non-contrast T1 / FLAIR-like - possible sequence-level shortcut (RF-1); visual impression, not confirmed |
| #O12 | `brisc2025_train_01249_me_ax_t1.jpg` | me / ax | 472×546 | IF top-12 train | genuine MRI; the same meningioma slice at 4 resolutions (rescaled copies across train/test; already clustered) |
| #O13 | `brisc2025_test_00307_me_ax_t1.jpg` | me / ax | 200×235 | IF top-1 test | genuine MRI; the same meningioma slice at 4 resolutions (rescaled copies across train/test; already clustered) |
| #O14 | `brisc2025_test_00296_me_ax_t1.jpg` | me / ax | 200×236 | IF top-2 test | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization |
| #O15 | `brisc2025_test_00298_me_ax_t1.jpg` | me / ax | 201×251 | IF top-3 test | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization |
| #O16 | `brisc2025_test_00290_me_ax_t1.jpg` | me / ax | 273×326 | IF top-4 test | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization |
| #O17 | `brisc2025_test_00399_me_co_t1.jpg` | me / co | 201×207 | IF top-5 test | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization |
| #O18 | `brisc2025_test_00264_me_ax_t1.jpg` | me / ax | 472×546 | IF top-6 test | genuine MRI; the same meningioma slice at 4 resolutions (rescaled copies across train/test; already clustered) |
| #O19 | `brisc2025_test_00414_me_co_t1.jpg` | me / co | 315×315 | bright/high-contrast: z(int_mean)=7.1, z(int_std)=3.4 | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization; another train<->test copy |
| #O20 | `brisc2025_train_01666_me_co_t1.jpg` | me / co | 315×315 | bright/high-contrast: z(int_mean)=7.1, z(int_std)=3.4 | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization; another train<->test copy |
| #O21 | `brisc2025_train_01387_me_ax_t1.jpg` | me / ax | 298×354 | bright/high-contrast: z(int_mean)=5.7, z(int_std)=1.7 | genuine MRI; the same meningioma slice at 4 resolutions (rescaled copies across train/test; already clustered) |
| #O22 | `brisc2025_train_01249_me_ax_t1.jpg` | me / ax | 472×546 | bright/high-contrast: z(int_mean)=5.6, z(int_std)=1.9 | genuine MRI; the same meningioma slice at 4 resolutions (rescaled copies across train/test; already clustered) |
| #O23 | `brisc2025_train_03135_no_co_t1.jpg` | no / co | 216×369 | lowest brain_frac=0.107 | genuine MRI; narrow-frame vertex/orbit-level slice (brain_frac 0.11-0.13); D-004 crop fallback (<30% -> full image) would keep the black frame - P2 must check; labelled coronal but appears axial (plane-label doubt, cf. E-1) |
| #O24 | `brisc2025_train_02544_no_ax_t1.jpg` | no / ax | 216×369 | lowest brain_frac=0.108 | genuine MRI; narrow-frame vertex/orbit-level slice (brain_frac 0.11-0.13); D-004 crop fallback (<30% -> full image) would keep the black frame - P2 must check |
| #O25 | `brisc2025_test_00589_no_ax_t1.jpg` | no / ax | 216×369 | lowest brain_frac=0.120 | genuine MRI; narrow-frame vertex/orbit-level slice (brain_frac 0.11-0.13); D-004 crop fallback (<30% -> full image) would keep the black frame - P2 must check |
| #O26 | `brisc2025_test_00659_no_co_t1.jpg` | no / co | 216×369 | lowest brain_frac=0.130 | genuine MRI; narrow-frame vertex/orbit-level slice (brain_frac 0.11-0.13); D-004 crop fallback (<30% -> full image) would keep the black frame - P2 must check; labelled coronal but appears axial (plane-label doubt, cf. E-1) |
| #O27 | `brisc2025_train_01303_me_ax_t1.jpg` | me / ax | 214×216 | P1.3b review cluster c00260 | appears to be a CT scan, not MRI (flat grey brain, thick uniformly white skull, homogeneous lesion) - content outside dataset definition; recommend exclusion - Director decision (phase-end escalation) |
| #O28 | `brisc2025_train_01250_me_ax_t1.jpg` | me / ax | 441×427 | P1.3b review cluster c00264 | genuine MRI; low-res / high-contrast / saturated; handled by D-004 standardization |
| #O29 | `brisc2025_train_00202_gl_ax_t1.jpg` | gl / ax | 512×512 | typical (no method flags it) | typical |
| #O30 | `brisc2025_train_00975_gl_sa_t1.jpg` | gl / sa | 512×512 | typical (no method flags it) | typical |
| #O31 | `brisc2025_train_01197_me_ax_t1.jpg` | me / ax | 512×512 | typical (no method flags it) | typical |
| #O32 | `brisc2025_train_01874_me_co_t1.jpg` | me / co | 512×512 | typical (no method flags it) | typical |
| #O33 | `brisc2025_train_03848_pi_ax_t1.jpg` | pi / ax | 512×512 | typical (no method flags it) | typical |
| #O34 | `brisc2025_train_03823_pi_ax_t1.jpg` | pi / ax | 512×512 | typical (no method flags it) | typical |
| #O35 | `brisc2025_train_03523_no_sa_t1.jpg` | no / sa | 512×512 | typical (no method flags it) | no-tumor: appears non-contrast T1 / FLAIR-like - possible sequence-level shortcut (RF-1); visual impression, not confirmed |
| #O36 | `brisc2025_train_03539_no_sa_t1.jpg` | no / sa | 512×512 | typical (no method flags it) | no-tumor: appears non-contrast T1 / FLAIR-like - possible sequence-level shortcut (RF-1); visual impression, not confirmed |
<!-- p1.6-gallery:end -->

**Degenerate IQR (P1.5 follow-up).** On TRAIN, Q1 = Q3 for width (Q1 = Q3 = 512), height (Q1 = Q3 = 512), aspect (Q1 = Q3 = 1), mask_n_components (Q1 = Q3 = 1): IQR = 0, so every value ≠ Q1 is flagged and the IQR rule is not informative for these features (it only says "not the usual 512×512 / square / single-component"). Recomputed without them (IQR-any, and ≥ 2 of Z-any / IQR-any / IsolationForest), % of split (n flagged), per class %:

| Rule | split | all | gl | me | pi | no |
|---|---|---|---|---|---|---|
| IQR-any (no degenerate features) | train | 9.6 (481) | 7.8 | 13.2 | 1.9 | 17.6 |
| IQR-any (no degenerate features) | test | 15.7 (157) | 9.8 | 35.0 | 1.3 | 15.0 |
| ≥ 2 methods (IQR without degenerate features) | train | 5.8 (289) | 3.6 | 7.6 | 0.8 | 12.7 |
| ≥ 2 methods (IQR without degenerate features) | test | 12.1 (121) | 4.3 | 28.8 | 0.0 | 15.7 |

Source: `p1_outliers.json` → `metrics.degenerate_iqr_features`, `metrics.overall_flags_excluding_degenerate_iqr`. The earlier IQR-any and ≥ 1-method rates above are the uncorrected values (kept for traceability); use these corrected rates when quoting how many images are "outliers".

**Why does IsolationForest flag more test meningioma?** `metrics.iforest_test_me_check`: IsolationForest flags 0 of the 512x512 test and 0 of the 512x512 train meningioma images; every flagged meningioma is a non-512x512 image, and non-512x512 images are 38.6% of test meningioma but 9.6% of train meningioma (flag rate among them is similar in both splits), so the higher test flag rate follows from the size mix, not from having a train look-alike. Counts (flagged / n): test non-512 with train match 48/98, without 7/20; train non-512 62/128.

Recommended P2 actions (no deletion): `p1_outliers.json` → `metrics.recommended_p2_actions` — size/mode/JPEG outliers are handled by D-004 standardization and re-measured in P2; content outliers reviewed visually (verdict table above, P1.6): the CT candidate (#O27, cluster c00260) is recommended for exclusion pending the Director's decision, #O9/#O11/#O35/#O36 are flagged only, #O23–#O26 need the D-004 crop-fallback check in P2; extreme mask areas kept.

After preprocessing (P2): done, see §11.1 — 6.96% of the 3,920 dev images are flagged by ≥ 2 methods (273 images), so the "< 5%" target is not met and a justification is given (`reports/metrics/p2_outliers_after.json` → `metrics.overall.flagged_by_ge2_methods.pct`, `metrics.verdict`); figure `reports/figures/p2_outliers_before_after.png` (caption in §11.1).


## 5. Visualizations (rubric step 5)
_P1.3–P1.5. Ten figures (rubric step 5 #1–#10); fixed class colours everywhere (gl blue, me orange, pi green, no pink). Sample sizes, correlation matrix and centroid counts: `reports/metrics/p1_visualizations.json` (P1-AUD-017)._

![p1_hist_kde_features](../reports/figures/p1_hist_kde_features.png)

*#1 `reports/figures/p1_hist_kde_features.png`: Histogram + KDE per class (train) of int_mean, int_std, brain_frac, log10(file_bytes), aspect and near_black_frac: the class curves differ in brightness and file size, and aspect is a single spike except for no-tumor and some meningioma images.*

![p1_scatter_size_brightness](../reports/figures/p1_scatter_size_brightness.png)

*#2 `reports/figures/p1_scatter_size_brightness.png`: Image area (log) against mean intensity, colour = class, marker = split: most images sit in the 512×512 vertical band, while the other sizes are dominated by no-tumor and meningioma.*

![p1_corr_heatmap](../reports/figures/p1_corr_heatmap.png)

*#3 `reports/figures/p1_corr_heatmap.png`: Spearman correlation (train) of 12 features plus the indicators is_no_tumor and is_grayscale_stored: the indicator rows show file-property ↔ label association (RF-1); correlation is not causation and uses train only.*

![p1_pairplot_by_class](../reports/figures/p1_pairplot_by_class.png)

*#4 `reports/figures/p1_pairplot_by_class.png`: Pairplot of aspect, log10(file_bytes), int_mean, int_std, brain_frac on a stratified sample (split × class, seed 42): classes separate on simple intensity/size features without any anatomy.*

![p1_class_balance_bars](../reports/figures/p1_class_balance_bars.png)

*#5 `reports/figures/p1_class_balance_bars.png`: Class × split counts and shares, binary tumor/no-tumor shares and class × plane counts, with the 70% reference line: 4-class and plane are balanced, binary is not.*

![p1_missing_heatmap](../reports/figures/p1_missing_heatmap.png)

*#6 `reports/figures/p1_missing_heatmap.png`: Missing-value heatmap of the metadata columns: no true missing cells, only structural NA (JPEG chroma on grayscale files, mask columns on no-tumor images).*

![p1_outlier_boxplots](../reports/figures/p1_outlier_boxplots.png)

*#7 `reports/figures/p1_outlier_boxplots.png`: Boxplots of the 10 features by class with the train IQR limits: size and intensity outliers concentrate in no-tumor and meningioma.*

![p1_dup_pairs_boundary](../reports/figures/p1_dup_pairs_boundary.png)

*#8 `reports/figures/p1_dup_pairs_boundary.png`: Pair grid of train↔test image pairs around the NCC threshold (boundary pairs with the reviewer's verdicts), showing mirrored and identical copies.*

![p1_mask_area_hist](../reports/figures/p1_mask_area_hist.png)

*#9 `reports/figures/p1_mask_area_hist.png`: Mask area per tumor class, train vs test, with train Z/IQR limits: tumors are small, with a long right tail for meningioma.*

![p1_mask_centroid_heatmap](../reports/figures/p1_mask_centroid_heatmap.png)

*#10 `reports/figures/p1_mask_centroid_heatmap.png`: 3 × 3 grid (class × plane) of tumor centroid positions in the image frame, shared (square-root) colour scale: pituitary is tightly centred, glioma and meningioma are spread, and position is only comparable within a plane.*

Pairplot sample: 1500 images, every split × class present (`p1_visualizations.json` → `pairplot_sample.n_per_stratum`). Correlation: Spearman, train; constant columns: none.

## 6. Imbalance (rubric step 6)
_P1.5, runs P1-AUD-015 (`p1_class_balance.json`) and P1-AUD-016 (`p1_pixel_balance.json`). Rule: imbalanced iff the majority share is > 70%. Counts are the released set (label-conflict images counted; D-018 excludes them from dev/internal-test only in P2). Plane counts come from filename codes and differ from the paper (E-1). Final dev/internal-test shares are measured in P2 (D-018 revisit if they differ > 2 pp)._

| View | split | counts | shares % | max share % | max/min | verdict (70/30) |
|---|---|---|---|---|---|---|
| 4-class (gl/me/pi/no) | train | 1147 / 1329 / 1457 / 1067 | 22.9 / 26.6 / 29.1 / 21.3 | 29.1 | 1.37 | **balanced** |
| 4-class (gl/me/pi/no) | test | 254 / 306 / 300 / 140 | 25.4 / 30.6 / 30.0 / 14.0 | 30.6 | 2.19 | **balanced** |
| 4-class (gl/me/pi/no) | all | 1401 / 1635 / 1757 / 1207 | 23.4 / 27.3 / 29.3 / 20.1 | 29.3 | 1.46 | **balanced** |
| binary (tumor/no-tumor) | train | 3933 / 1067 | 78.7 / 21.3 | 78.7 | 3.69 | **imbalanced** |
| binary (tumor/no-tumor) | test | 860 / 140 | 86.0 / 14.0 | 86.0 | 6.14 | **imbalanced** |
| binary (tumor/no-tumor) | all | 4793 / 1207 | 79.9 / 20.1 | 79.9 | 3.97 | **imbalanced** |
| plane (ax/co/sa) | train | 1595 / 1676 / 1729 | 31.9 / 33.5 / 34.6 | 34.6 | 1.08 | **balanced** |
| plane (ax/co/sa) | test | 398 / 305 / 297 | 39.8 / 30.5 / 29.7 | 39.8 | 1.34 | **balanced** |
| plane (ax/co/sa) | all | 1993 / 1981 / 2026 | 33.2 / 33.0 / 33.8 | 33.8 | 1.02 | **balanced** |

| split | class | ax / co / sa counts | plane share % within class | plane verdict |
|---|---|---|---|---|
| train | gl | 394 / 430 / 323 | 34.4 / 37.5 / 28.2 | balanced |
| train | me | 423 / 426 / 480 | 31.8 / 32.1 / 36.1 | balanced |
| train | pi | 426 / 510 / 521 | 29.2 / 35.0 / 35.8 | balanced |
| train | no | 352 / 310 / 405 | 33.0 / 29.1 / 38.0 | balanced |
| test | gl | 85 / 81 / 88 | 33.5 / 31.9 / 34.6 | balanced |
| test | me | 137 / 86 / 83 | 44.8 / 28.1 / 27.1 | balanced |
| test | pi | 124 / 90 / 86 | 41.3 / 30.0 / 28.7 | balanced |
| test | no | 52 / 48 / 40 | 37.1 / 34.3 / 28.6 | balanced |

| split | set | n images | foreground share % | background share % | 1 : N |
|---|---|---|---|---|---|
| train | tumor images | 3933 | 1.599 | 98.401 | 1 : 62 |
| train | whole dataset | 5000 | 1.370 | 98.630 | 1 : 72 |
| test | tumor images | 860 | 1.717 | 98.283 | 1 : 57 |
| test | whole dataset | 1000 | 1.583 | 98.417 | 1 : 62 |
| all | tumor images | 4793 | 1.620 | 98.380 | 1 : 61 |
| all | whole dataset | 6000 | 1.404 | 98.596 | 1 : 70 |

| split | class | n | tumor fraction of image: mean / median / p5 / p95 (%) | of brain: mean / median / p5 / p95 (%) |
|---|---|---|---|---|
| train | gl | 1147 | 1.85 / 1.56 / 0.29 / 4.71 | 4.26 / 3.51 / 0.71 / 10.66 |
| train | me | 1329 | 2.10 / 1.67 / 0.37 / 5.02 | 4.44 / 3.51 / 0.83 / 10.60 |
| train | pi | 1457 | 1.07 / 0.90 / 0.26 / 2.33 | 1.75 / 1.50 / 0.43 / 3.82 |
| train | all_tumor | 3933 | 1.65 / 1.26 / 0.29 / 4.38 | 3.39 / 2.42 / 0.53 / 9.24 |
| test | gl | 254 | 1.94 / 1.28 / 0.30 / 4.94 | 4.36 / 3.07 / 0.67 / 11.85 |
| test | me | 306 | 2.87 / 2.07 / 0.52 / 7.80 | 5.25 / 4.34 / 1.08 / 12.50 |
| test | pi | 300 | 0.89 / 0.70 / 0.23 / 1.97 | 1.49 / 1.23 / 0.37 / 3.48 |
| test | all_tumor | 860 | 1.91 / 1.24 / 0.29 / 5.63 | 3.67 / 2.39 / 0.52 / 10.91 |

Source: `p1_class_balance.json`, `p1_pixel_balance.json`; figures `p1_class_balance_bars.png` (#5) and `p1_pixel_balance.png`.

![p1_pixel_balance](../reports/figures/p1_pixel_balance.png)

*Figure `reports/figures/p1_pixel_balance.png`: left, ECDF of tumor fraction of the image per class (log x; solid train, dashed test); right, pooled foreground vs background share with the 1 : N ratio.*

**Handling (no resampling decision is made here):**
- Images, 4-class: balanced by the 70/30 rule → D-008 compares none vs class-weighted CE vs WeightedRandomSampler in P3 (no SMOTE/ADASYN on pixels).
- Binary tumor/no-tumor: imbalanced → handled by the operating threshold, D-011.
- Pixels: foreground is a small share of all pixels → Dice + BCE, D-013.
<!-- p1.6-smote:start -->
- **SMOTE / ADASYN / class_weight / none — DEMONSTRATION on the binary file-metadata probe** (run P1-PRB-014; valid use: rows of a table of probe features, inside the training folds only, never on images — D-008). The same E1 grouped folds as the probes; imputation + scaling + encoding come first, then the sampler, inside an imblearn Pipeline (the sampler runs in `fit` only; the validation rows are unchanged, asserted for every fold). Fold-0 training class counts, no-tumor / tumor: before 853 / 3144; after SMOTE 3144 / 3144; after ADASYN 3145 / 3144. CV mean ± std over 5 folds (source: `reports/metrics/p1_probe_smote.json` → `metrics.results`):

| model | method | balanced accuracy | sensitivity (tumor) | specificity (no-tumor) |
|---|---|---|---|---|
| LogisticRegression | none | 0.9974 ± 0.0012 | 0.9985 ± 0.0015 | 0.9963 ± 0.0019 |
| LogisticRegression | class_weight="balanced" | 0.9969 ± 0.0015 | 0.9985 ± 0.0015 | 0.9953 ± 0.0030 |
| LogisticRegression | SMOTE (k=5) | 0.9969 ± 0.0015 | 0.9985 ± 0.0015 | 0.9953 ± 0.0030 |
| LogisticRegression | ADASYN (n=5) | 0.9882 ± 0.0014 | 0.9784 ± 0.0034 | 0.9981 ± 0.0023 |
| HistGradientBoosting | none | 0.9976 ± 0.0010 | 0.9990 ± 0.0010 | 0.9963 ± 0.0019 |
| HistGradientBoosting | class_weight="balanced" | 0.9975 ± 0.0010 | 0.9987 ± 0.0008 | 0.9963 ± 0.0019 |
| HistGradientBoosting | SMOTE (k=5) | 0.9976 ± 0.0010 | 0.9990 ± 0.0010 | 0.9963 ± 0.0019 |
| HistGradientBoosting | ADASYN (n=5) | 0.9974 ± 0.0016 | 0.9985 ± 0.0020 | 0.9963 ± 0.0019 |

![p1_probe_smote_before_after](../reports/figures/p1_probe_smote_before_after.png)

*Figure `reports/figures/p1_probe_smote_before_after.png`: left, class counts in the fold-0 training data before and after SMOTE and ADASYN; right, balanced accuracy by method and model (zoomed axis).*
<!-- p1.6-smote:end -->

*Reading (no numbers here; see the table).* The binary metadata probe is already near-saturated, so resampling cannot help it: the four methods are within a fraction of a point of each other, except that ADASYN with logistic regression is about one point lower (it trades sensitivity for specificity). This is a labelled demonstration of the technique on a valid target (a table of features, training folds only); it is not a decision for the image models, which keep D-008 (class weights / sampler / augmentation, never SMOTE on pixels).


## 7. Shortcut probe (source confound)
<!-- p1.6-probes:start -->
_P1.6, runs P1-PRB-001 (`reports/metrics/p1_probe_cv.json`) and P1-PRB-002…013 (`reports/metrics/p1_probe_test_audit.json`). Generated by `btmri.audit.probe_docs` from the JSON; do not edit by hand._

**Design.** 3 feature sets × 2 tasks × 2 models = 12 probes, each a scikit-learn Pipeline (imputer/scaler/encoder/model fitted on training rows only), `class_weight="balanced"`, metric = balanced accuracy. Grouped 5-fold CV inside official train (exception E1: `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, groups = `dup_cluster_t1`, stratified on the 4-class label, 4996 images after excluding the 4 train label-conflict images). One fit-on-train / score-on-official-test audit per probe (exception E2; 1000 test images, the 2 test label-conflict images kept as released), labelled "paper-comparable, leakage-affected". Feature sets: (a) file metadata (width, height, aspect, log10 file bytes, is_L, channels, JPEG table count, JPEG quantization luma/chroma means, JPEG chroma subsampling); (b) (a) + global intensity summaries; (c) 8×8 grayscale thumbnail. `jpeg_qt_hash` is excluded (an encoder identifier).

**Balanced accuracy, 3 feature sets × 2 tasks × 2 models** (CV mean ± std over 5 folds | official test; source: `reports/metrics/p1_probe_cv.json` → `metrics.configs.<probe>.mean/std.balanced_accuracy`, `reports/metrics/p1_probe_test_audit.json` → `metrics.runs[].metrics.balanced_accuracy`):

| Probe | binary: CV mean ± std | binary: official test | 4-class: CV mean ± std | 4-class: official test |
|---|---|---|---|---|
| (a) file metadata · LogisticRegression | 0.997 ± 0.001 | 0.933 | 0.770 ± 0.010 | 0.624 |
| (a) file metadata · HistGradientBoosting | 0.997 ± 0.001 | 0.933 | 0.769 ± 0.011 | 0.618 |
| (b) metadata + intensity · LogisticRegression | 0.996 ± 0.003 | 0.933 | 0.808 ± 0.012 | 0.682 |
| (b) metadata + intensity · HistGradientBoosting | 0.997 ± 0.001 | 0.933 | 0.837 ± 0.015 | 0.740 |
| (c) 8x8 thumbnail · LogisticRegression | 0.869 ± 0.013 | 0.903 | 0.761 ± 0.016 | 0.747 |
| (c) 8x8 thumbnail · HistGradientBoosting | 0.961 ± 0.004 | 0.985 | 0.915 ± 0.011 | 0.936 |
| Dummy `most_frequent` (random_state 42) | 0.500 ± 0.000 | — | 0.250 ± 0.000 | — |
| Dummy `stratified` (random_state 42) | 0.495 ± 0.000 | — | 0.231 ± 0.000 | — |
| analytic chance | 0.50 | 0.50 | 0.25 | 0.25 |
| label-shuffle sanity, (a) · LR, binary (5 shuffles of the whole pool) | 0.503 ± 0.011 | — | — | — |
| published header-only probe, OTHER corpus (Nickparvar; arXiv 2610.00421) | 0.959 | — | 0.652 | — |

**Full metric panel** (D-012: balanced accuracy, accuracy, macro-F1, ROC-AUC; binary ROC-AUC uses the tumor score, 4-class is macro one-vs-rest):

| Probe | task | CV bal-acc | CV acc | CV macro-F1 | CV ROC-AUC | test bal-acc | test acc | test macro-F1 | test ROC-AUC | run (test) |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) file metadata · LogisticRegression | binary | 0.997 ± 0.001 | 0.998 ± 0.001 | 0.997 ± 0.002 | 0.999 ± 0.001 | 0.933 | 0.885 | 0.819 | 0.980 | P1-PRB-002 |
| (a) file metadata · HistGradientBoosting | binary | 0.997 ± 0.001 | 0.998 ± 0.001 | 0.997 ± 0.001 | 1.000 ± 0.000 | 0.933 | 0.885 | 0.819 | 0.998 | P1-PRB-003 |
| (a) file metadata · LogisticRegression | 4-class | 0.770 ± 0.010 | 0.758 ± 0.012 | 0.760 ± 0.010 | 0.919 ± 0.005 | 0.624 | 0.560 | 0.545 | 0.809 | P1-PRB-004 |
| (a) file metadata · HistGradientBoosting | 4-class | 0.769 ± 0.011 | 0.758 ± 0.012 | 0.763 ± 0.010 | 0.917 ± 0.006 | 0.618 | 0.554 | 0.551 | 0.815 | P1-PRB-005 |
| (b) metadata + intensity · LogisticRegression | binary | 0.996 ± 0.003 | 0.995 ± 0.003 | 0.993 ± 0.005 | 0.999 ± 0.001 | 0.933 | 0.885 | 0.819 | 0.990 | P1-PRB-006 |
| (b) metadata + intensity · HistGradientBoosting | binary | 0.997 ± 0.001 | 0.998 ± 0.001 | 0.997 ± 0.002 | 1.000 ± 0.000 | 0.933 | 0.885 | 0.819 | 0.998 | P1-PRB-007 |
| (b) metadata + intensity · LogisticRegression | 4-class | 0.808 ± 0.012 | 0.800 ± 0.013 | 0.806 ± 0.013 | 0.946 ± 0.007 | 0.682 | 0.631 | 0.630 | 0.856 | P1-PRB-008 |
| (b) metadata + intensity · HistGradientBoosting | 4-class | 0.837 ± 0.015 | 0.833 ± 0.015 | 0.837 ± 0.014 | 0.960 ± 0.004 | 0.740 | 0.699 | 0.693 | 0.891 | P1-PRB-009 |
| (c) 8x8 thumbnail · LogisticRegression | binary | 0.869 ± 0.013 | 0.897 ± 0.007 | 0.853 ± 0.011 | 0.922 ± 0.011 | 0.903 | 0.885 | 0.811 | 0.947 | P1-PRB-010 |
| (c) 8x8 thumbnail · HistGradientBoosting | binary | 0.961 ± 0.004 | 0.975 ± 0.004 | 0.962 ± 0.006 | 0.996 ± 0.001 | 0.985 | 0.990 | 0.979 | 0.999 | P1-PRB-011 |
| (c) 8x8 thumbnail · LogisticRegression | 4-class | 0.761 ± 0.016 | 0.764 ± 0.015 | 0.759 ± 0.017 | 0.908 ± 0.009 | 0.747 | 0.722 | 0.715 | 0.893 | P1-PRB-012 |
| (c) 8x8 thumbnail · HistGradientBoosting | 4-class | 0.915 ± 0.011 | 0.916 ± 0.010 | 0.915 ± 0.011 | 0.988 ± 0.002 | 0.936 | 0.932 | 0.935 | 0.992 | P1-PRB-013 |

**Official test split by leakage status** (balanced accuracy of the SAME single prediction set; leaked = the test image has a train image at NCC ≥ 0.98, `test_has_train_match_t1`; clean-t1 preview = its tier-1 cluster has no train image; no-tumor images are never leaked, so on the leaked subset only the tumor classes are present and balanced accuracy averages over those; source: `reports/metrics/p1_probe_test_audit.json` → `metrics.runs[].leaked / non_leaked / clean_t1_preview`):

| Probe | task | all test | leaked (n) | non-leaked (n) | clean-t1 preview (n) |
|---|---|---|---|---|---|
| (a) file metadata · LogisticRegression | binary | 0.933 (1000) | 0.829 (566) | 0.969 (434) | 0.969 (434) |
| (a) file metadata · HistGradientBoosting | binary | 0.933 (1000) | 0.829 (566) | 0.969 (434) | 0.969 (434) |
| (a) file metadata · LogisticRegression | 4-class | 0.624 (1000) | 0.382 (566) | 0.641 (434) | 0.641 (434) |
| (a) file metadata · HistGradientBoosting | 4-class | 0.618 (1000) | 0.386 (566) | 0.607 (434) | 0.607 (434) |
| (b) metadata + intensity · LogisticRegression | binary | 0.933 (1000) | 0.829 (566) | 0.969 (434) | 0.969 (434) |
| (b) metadata + intensity · HistGradientBoosting | binary | 0.933 (1000) | 0.829 (566) | 0.969 (434) | 0.969 (434) |
| (b) metadata + intensity · LogisticRegression | 4-class | 0.682 (1000) | 0.536 (566) | 0.653 (434) | 0.653 (434) |
| (b) metadata + intensity · HistGradientBoosting | 4-class | 0.740 (1000) | 0.669 (566) | 0.674 (434) | 0.674 (434) |
| (c) 8x8 thumbnail · LogisticRegression | binary | 0.903 (1000) | 0.850 (566) | 0.930 (434) | 0.930 (434) |
| (c) 8x8 thumbnail · HistGradientBoosting | binary | 0.985 (1000) | 1.000 (566) | 0.977 (434) | 0.977 (434) |
| (c) 8x8 thumbnail · LogisticRegression | 4-class | 0.747 (1000) | 0.701 (566) | 0.725 (434) | 0.725 (434) |
| (c) 8x8 thumbnail · HistGradientBoosting | 4-class | 0.936 (1000) | 0.950 (566) | 0.842 (434) | 0.842 (434) |

**Recall per source class on the official test** (fraction of each folder class predicted correctly for the task; source: `reports/metrics/p1_probe_test_audit.json` → `metrics.runs[].per_source_class_recall`):

| Probe | task | gl | me | pi | no-tumor |
|---|---|---|---|---|---|
| (a) file metadata · LogisticRegression | binary | 1.000 | 0.624 | 1.000 | 1.000 |
| (a) file metadata · HistGradientBoosting | binary | 1.000 | 0.624 | 1.000 | 1.000 |
| (a) file metadata · LogisticRegression | 4-class | 0.638 | 0.101 | 0.757 | 1.000 |
| (a) file metadata · HistGradientBoosting | 4-class | 0.614 | 0.154 | 0.703 | 1.000 |
| (b) metadata + intensity · LogisticRegression | binary | 1.000 | 0.624 | 1.000 | 1.000 |
| (b) metadata + intensity · HistGradientBoosting | binary | 1.000 | 0.624 | 1.000 | 1.000 |
| (b) metadata + intensity · LogisticRegression | 4-class | 0.646 | 0.324 | 0.760 | 1.000 |
| (b) metadata + intensity · HistGradientBoosting | 4-class | 0.689 | 0.418 | 0.853 | 1.000 |
| (c) 8x8 thumbnail · LogisticRegression | binary | 0.980 | 0.722 | 0.950 | 0.929 |
| (c) 8x8 thumbnail · HistGradientBoosting | binary | 1.000 | 0.977 | 1.000 | 0.979 |
| (c) 8x8 thumbnail · LogisticRegression | 4-class | 0.768 | 0.438 | 0.897 | 0.886 |
| (c) 8x8 thumbnail · HistGradientBoosting | 4-class | 0.882 | 0.899 | 0.987 | 0.979 |
| _test images per class_ | | 254 | 306 | 300 | 140 |

**Permutation importance** (HistGradientBoosting; drop in balanced accuracy when one feature is shuffled; validation folds only, 5 repeats, mean over folds; source: `reports/metrics/p1_probe_cv.json` → `metrics.permutation_importance`):

| Probe (HGB) | task | top-10 features by drop in balanced accuracy when shuffled (mean over validation folds) |
|---|---|---|
| (a) file metadata | binary | `jpeg_qt_chroma_mean` (0.486), `jpeg_subsampling` (0.026), `aspect` (0.001), `log10_file_bytes` (0.000), `width` (0.000), `jpeg_qt_luma_mean` (0.000), `n_channels` (0.000), `is_L` (0.000), `jpeg_n_qtables` (0.000), `height` (-0.000) |
| (a) file metadata | 4-class | `jpeg_qt_chroma_mean` (0.213), `log10_file_bytes` (0.213), `is_L` (0.074), `jpeg_subsampling` (0.058), `width` (0.030), `aspect` (0.018), `height` (0.017), `jpeg_qt_luma_mean` (0.004), `n_channels` (0.001), `jpeg_n_qtables` (0.000) |
| (b) metadata + intensity | binary | `jpeg_qt_chroma_mean` (0.467), `jpeg_subsampling` (0.029), `aspect` (0.000), `log10_file_bytes` (0.000), `int_std` (0.000), `otsu_threshold` (0.000), `brain_frac` (0.000), `int_max` (0.000), `width` (0.000), `jpeg_n_qtables` (0.000) |
| (b) metadata + intensity | 4-class | `log10_file_bytes` (0.159), `jpeg_qt_chroma_mean` (0.153), `is_L` (0.068), `int_mean` (0.065), `near_black_frac` (0.059), `otsu_threshold` (0.051), `int_p99` (0.049), `int_std` (0.033), `jpeg_subsampling` (0.023), `brain_frac` (0.018) |

**Key readings (computed from the JSON):**
- binary: CV balanced accuracy 0.869–0.997 over the 6 probes; official test 0.903–0.985; chance 0.50.
- 4-class: CV balanced accuracy 0.761–0.915 over the 6 probes; official test 0.618–0.936; chance 0.25.
- Largest CV-minus-test gap: a-4class-hgb (0.769 CV vs 0.618 test).
- Label-shuffle sanity (binary, (a) · LR): 0.503 ± 0.011 over 5 shuffles (expected range 0.45–0.55).
- RED FLAGS (4-class balanced accuracy ≥ 0.80): CV b-4class-lr: 4-class balanced accuracy 0.808 >= 0.80; CV b-4class-hgb: 4-class balanced accuracy 0.837 >= 0.80; CV c-4class-hgb: 4-class balanced accuracy 0.915 >= 0.80; official test c-4class-hgb: 4-class balanced accuracy 0.936 >= 0.80

![p1_probe_results](../reports/figures/p1_probe_results.png)

*Figure `reports/figures/p1_probe_results.png`: balanced accuracy of the 12 probes, grouped-CV mean (error bar = std over folds) next to the official-test audit, per task, with chance and the published other-corpus references.*

![p1_probe_importance](../reports/figures/p1_probe_importance.png)

*Figure `reports/figures/p1_probe_importance.png`: top-10 permutation importances of the HGB probes on feature sets (a) and (b), binary and 4-class.*
<!-- p1.6-probes:end -->

**Error analysis of the binary header probes on the official test (P1.7, run P1-AUD-018; no re-fit, no new test evaluation)** — `reports/metrics/p1_probe_error_analysis.json`. Computed only from `metadata.parquet` and the saved E2 audit (CLAUDE.md L5 untouched).

| Fact | Value | Path |
|---|---|---|
| Official-test meningioma called "no tumor" by the binary (a)/(b) probes (all four runs agree) | 115 | `metrics.tumor_called_no_tumor_counts_distinct` |
| … errors in any other source class (glioma, pituitary, no-tumor) | 0 | `metrics.all_errors_are_meningioma` = True |
| Official-test meningioma with JPEG chroma subsampling 4:4:4 | 115 of 306 | `metrics.test_meningioma.with_444` |
| … of these RGB, with chroma quantization mean 13.92 | 115, 115 | `metrics.test_meningioma.with_444_pil_mode`, `.with_444_jpeg_qt_chroma_mean` |
| … of these with a train near-duplicate (tier 1) | 97 | `metrics.test_meningioma.with_444_and_leaked_t1` |
| Train images with 4:4:4 (all classes) | 52, all no-tumor | `metrics.train_images_with_444` |
| Test images with 4:4:4 | 115, all meningioma | `metrics.test_images_with_444` |
| Count identity: 4:4:4 meningioma = errors | True | `metrics.verified.n_444_test_meningioma_equals_n_errors` |
| Image-by-image overlap computed | False | `metrics.verified.image_level_overlap_computed` |

Reading: in train, 4:4:4 never occurs on a tumor image, so a header probe learns "4:4:4 ⇒ no-tumor". On the official test, 115 meningioma images carry exactly that setting, and the probe misses 115 meningioma images. The equality of the two counts, and the fact that all errors are meningioma, make the 4:4:4 setting the explanation that fits; the image-level overlap is not shown because the audit did not save per-image predictions. This also means the shortcut probe works on train mainly because the tumor and no-tumor images were exported differently, and stops working where the export differs.

**Interpretation (plain words; every number is in the tables above).**
- *The probes are real, not a pipeline artefact.* The Dummy baselines and the label-shuffle run sit at chance, so the pipelines carry no leak of their own; everything above chance comes from the features. (The Dummy `stratified` std is ≈ 0 only because the fixed seed draws the same random predictions in every fold; read it as one chance draw.) A first label-shuffle variant that scrambled only the training labels gave a single far-from-chance draw because the features separate the true labels almost perfectly (a random coefficient sign flips a fold); the repeated version of that variant averages to chance (`metrics.label_shuffle.train_only_variant`), and the whole-pool shuffle is the pass/fail row.
- *Binary, tumor vs no-tumor.* A balanced accuracy ≥ 0.90 from the file header alone was expected and is reported, not hidden. Permutation importance shows one feature does almost all the work: the JPEG chroma quantization level (`jpeg_qt_chroma_mean`; it is missing for grayscale JPEGs), then the chroma subsampling code. That is an encoder/source fingerprint: the no-tumor images were saved with different JPEG settings than the tumor images, i.e. they come from a different source. This is a **source shortcut**, not anatomy.
- *The official test is lower than CV for the header probes.* The recall table shows why: the header probe calls a share of test meningioma "no tumor" (meningioma is the weak class), so the shortcut is a strong tendency, not a rule, and CV on train is optimistic about how well it transfers. We did not investigate those images further in P1 (open for P2).
- *4-class.* Headers alone are far above chance in CV and clearly above chance on test; headers plus global intensity are higher; the 8×8 thumbnail with boosted trees is highest. **RED FLAG (4-class balanced accuracy ≥ 0.80):** it fires for probe (b) in CV and for the thumbnail HGB probe in CV and on the official test; the exact list is under "Key readings". A model that has to type tumors can therefore do much of the job without looking at tumor anatomy. The thumbnail probe is a mix, not a pure shortcut: an 8×8 blur still carries coarse head layout and slice plane, which differ by class, and in E1 the groups are tier-1 clusters only, so neighbouring slices of the same patient (similarity 0.95–0.98) can sit on both sides of a fold. That contribution has not been measured here; P2 re-runs the probes on D-018 folds (split groups at ≥ 0.95) and on internal-test to quantify it.
- *Leaked vs non-leaked test images.* The non-leaked subset is exactly the clean-t1 preview (the two columns are the same 434 images). The leaked subset contains no no-tumor images, so balanced accuracy there averages over fewer classes and is **not comparable** with the other columns; read the per-class recall table instead. For the thumbnail HGB probe the leaked images score higher than the non-leaked ones, which fits memorising copies; the header probes score lower on the leaked images, which mostly reflects that this subset is tumor-only (and that the header probe misses part of the meningioma class).
- *Versus the published probe (other corpus).* Our header-only CV numbers are higher on both tasks; our official-test numbers are a little lower on both. The reference is a different corpus and is context only, not a target.
- **Implication for D-004 / P2.** Standardization (decode, resize/pad to 256², one channel, a fixed intensity normalization) removes the header features by construction, so the file-metadata probes (a) should fall toward chance after it. It cannot remove source information that lives in the pixels (global brightness, contrast, layout). P2 must therefore re-run all three probe sets on the standardized images, on D-018 dev folds and internal-test, and fill the "After standardization" column; if probes (b)/(c) stay high, the classifier can still shortcut on the pixels and the report must say so. The 4-class red flag is escalated to the Director in the SUMMARY (not a stop condition).


<!-- p2-probes-s7:begin -->
**After standardization (P2.5 / P2.5b / P2.5c, runs P2-PRB-001/003/004/005/006/007; details in §9.4).** **A12 criterion (ii*), zeroed images, dev CV (run P2-PRB-007):** binary LR 0.529, HGB 0.549 (limit 0.65); 4-class LR 0.267, HGB 0.274 (limit 0.40) → **PASS**. The A9 definition (ii) is kept as history: unzeroed binary max 0.919 / 4-class 0.720 → FAIL; zeroed binary max 0.709 / 4-class 0.375 → FAIL (superseded). The scale-locked part is a **documented residual shortcut (A12)**: scale-only probe binary LR 0.781, HGB 0.804. Official-test audit (P2.5c, run P2-PRB-006-01..24, audit probes, not models; leakage-affected): (ii*) all 1,000 binary LR 0.517, HGB 0.537; 4-class LR 0.259, HGB 0.338; scale-only binary LR 0.815, HGB 0.844 (`reports/metrics/p2_probe_test_audit.json`). The file-metadata probe (i) fell from P1 and (i0) is exactly at chance; JPEG traces survive: **partly**. Evidence: `reports/metrics/p2_probe_cv.json`, `reports/metrics/p2_jpeg_traces.json`, `reports/metrics/p2_probe_test_audit.json`, `reports/figures/p2_probe_comparison.png`. The internal-test is untouched by every probe (no feature, fit or prediction). (The original placeholder named a probe JSON for the internal-test; the brief and A9 forbid any probe on the internal-test, so none exists.)
<!-- p2-probes-s7:end -->

## 8. Label sanity and recommendations for Phase 2
### 8.1 Label sanity
- **Folder vs filename label agreement:** 0 disagreements in 6,000 images; labels come from the folder name and the filename code only (CLAUDE.md §5) — `reports/metrics/p1_type_checks.json` `metrics.folder_vs_filename_class_mismatch.n`, `reports/metrics/p1_dataset_summary.json` `metrics.counts_vs_paper.cls_folder_vs_filename_class_disagreements`.
- **Plane-code validity:** 0 invalid plane codes — `p1_type_checks.json` `metrics.invalid_plane_codes`. Validity is not reliability: the plane counts differ from the paper's table (E-1; §1) and 43 images lie in the 29 cross-plane duplicate pairs, i.e. the same slice carries two plane codes (`p1_missing_summary.json` `metrics.image_issue_categories`, category `plane_label_inconsistency_cross_plane_pair_ge_0.98`; `p1_duplicates_near.json` `metrics.sweep[threshold=0.98].cross_plane_pairs`). Plane labels are treated as noisy.
- **Cross-class label conflicts:** 3 pairs / 6 images (finding 4, §2) — `data/processed/label_conflicts.csv`.
- (P8, optional) label-noise candidates via out-of-fold confidence: not done in P1.

### 8.2 Recommendations for Phase 2 (answers Brief question 7; nothing was removed in P1)
Each item lists the evidence. Items marked **Director** need a decision before P2 applies them.

| # | Recommendation | Evidence |
|---|---|---|
| R1 | **Split groups (D-018).** Candidate: build the groups with the union-find over all 6,000 images at NCC ≥ 0.95 (D-018 range 0.93–0.97; tier-1 links plus looser links so neighbouring slices also stay together); the final value is chosen in P2 from the sweep and visual review. Largest group at 0.95: 14 images (0.28% of train), far below the 2% revisit trigger (100 images); 0.93–0.98 all stay below it. Exact pairs always included. | `p1_duplicates_near.json` `metrics.split_grouping_inputs` (table in §2) |
| R2 | **Label conflicts.** Exclude the 6 images of `label_conflicts.csv` from training, dev folds, internal-test and clean sets; they stay only in the official-test row (D-018). | `p1_dup_threshold_decision.json` `metrics.label_conflicts`; `data/processed/label_conflicts.csv` |
| R3 | **CT candidate — Director.** Cluster c00260 (4 images; train_01303, train_01384, test_00261, test_00314) appears to be CT, not MRI; recommend excluding it from training/dev/internal-test/clean sets if the Director agrees. | `p1_outliers.json` `metrics.recommended_p2_actions.ct_candidate_cluster_c00260`; figure `p1_outlier_gallery.png` tile #O27 |
| R4 | **D-004 crop fallback on narrow frames.** 24 images have `brain_frac` < 0.20 (narrow-frame no-tumor slices such as 216×369 vertex/orbit-level images). The D-004 fallback (brain < 30% of the image → keep the full image) would keep the black frame on them; check in P2 that the crop fires or that the full-image fallback is acceptable, and report mask pixels lost (must be 0). | `p1_metadata_describe.json` `metrics.brain_frac_below_0.20`; `p1_outliers.json` `metrics.recommended_p2_actions.narrow_frame_slices` |
| R5 | **Re-run the probes after standardization**, on D-018 dev folds and internal-test, and add a thumbnail probe on the cropped images, so that layout (head shape, slice plane) can be separated from anatomy and from neighbouring-slice leakage. Fill the "After standardization" slot in §7. | `p1_probe_cv.json`; §7 interpretation |
| R6 | **JPEG re-encoding traces stay inside the pixels.** Standardization removes the header features (file size, JPEG tables, subsampling, mode) by construction but not the compression artefacts and global intensity that the original encoder left in the pixels (D-004 consequence). Measure it in P2 with probes (b) and (c) and report it. | §7 "Implication for D-004 / P2"; `p1_probe_error_analysis.json` (JPEG settings differ by source) |
| R7 | **Plane classifier evaluation.** Treat filename plane labels as noisy (E-1, 43 images in cross-plane pairs): report per-plane results with that caveat and exclude the cross-plane pairs from the plane-label evaluation or list them separately. | `p1_missing_summary.json` `metrics.image_issue_categories`; `p1_dataset_summary.json` `metrics.counts_vs_paper` |
| R8 | **Possible sequence shortcut (RF-1).** Look at the no-tumor class in P2 (3 gallery tiles look non-contrast T1/FLAIR-like) and at the one FLAIR-like meningioma; visual impressions only. | `p1_outlier_gallery.json` `metrics.tiles[].visual_verdict` |

## 9. Preprocessing effects (P2)
**Summary (P2).** 73 images are excluded (6 label conflicts, 4 + 63 confirmed CT) and 38 exact duplicates dropped, leaving a 4,899-image train pool; all 6,000 images are standardized with 0 fallbacks and 0 mask pixels lost; split groups use NCC 0.93 plus tier-2 centered cosine 0.87 (largest group 34, limit 97); the source-trace criterion (ii*) passes after background zeroing (binary 0.529 / 0.549, four-class 0.267 / 0.274) while a resolution fingerprint remains and is reported as a residual shortcut (§9.4). Evidence per subsection below; every number carries its JSON path.
<!-- p2-91:begin (generated by btmri.preprocessing.split_groups_docs) -->
### 9.1 Exclusions, plane flags and exact-duplicate drop (P2.1 + P2.1b, runs P2-PRE-001/002/004)
Nothing is deleted: `data/processed/exclusions.csv` lists images, and six metadata columns carry flags (`is_excluded`, `exclusion_reason`, `plane_label_noisy`, `dedup_group`, `dedup_drop`, `dedup_kept_basename`).
- **Exclusions (D-019 + A10/A11):** 73 images; per split/reason {'test/label_conflict': 2, 'test/non_mri_ct': 8, 'train/label_conflict': 4, 'train/non_mri_ct': 59} — `data/processed/exclusions.csv`, `p2_dedup_actions.json` → `metrics.exclusions`. The 4 original CT-like images are the members of cluster c00260; the other CT images were confirmed one by one in the class-blind screen (`configs/ct_review.yaml`, §9.3b), never by filename range.
- **plane_label_noisy:** 43 images in 29 cross-plane pairs at NCC ≥ 0.98; per split {'train': 34, 'test': 9} (unchanged by P2.1b). Kept for the tumor tasks, excluded from plane training/evaluation (D-019 item 2).
- **Exact duplicates (D-019 item 3, interpretation C1):** pool = official train, not excluded (4937 images). Groups: sha256 35, pixel-identical 35, union 35; pixel-identity adds 0 groups beyond sha256 and 0 beyond P1's pixel_hash groups (134 over all 6,000 images). Keep smallest `index`: **38 images flagged `dedup_drop`** (me: ax 4, co 7, sa 6; pi: co 5, sa 7; no: sa 9). Evidence: `reports/metrics/p2_dedup_actions.json`.
- **Effect of the A11 CT exclusions on the duplicate groups:** 0 exact groups contained a newly excluded image, so nothing changed (rule if one had: exclusion wins, remaining members regroup, keeper = smallest index). The 6 excluded images that have an exact pixel twin form train↔test pairs of which every member is excluded (checked in `p2_dedup_actions.json` → `metrics.p2_1b_exclusion_change`).
- **Counts:** official train 5000 = 63 excluded + 38 dropped + 4899 remaining; official test 1000 untouched (0 dropped; 10 excluded rows stay as released).
- **Masks of dropped vs kept tumor images (binarized at 127):** 15 identical, 14 different (the kept copy's mask is used), 9 no-tumor (no mask).
- **Record only:** exact groups inside the official test: 5 (kept as released); train↔test exact groups: 98 covering 101 test images (handled by clean lists, P2.4).
- **Missing values (rubric step 3):** Nothing is dropped for missing or corrupt data beyond the 73 D-019 exclusions (6 label conflicts, 67 non-MRI CT incl. A10/A11); unreadable, mask-less, empty-mask, ambiguous-mask and size-mismatch categories are all 0. Exact duplicates are a separate action (p2_dedup_actions.json). Exclusions by reason × split × class: {'label_conflict': {'test/me': 1, 'test/pi': 1, 'train/me': 2, 'train/pi': 2}, 'non_mri_ct': {'test/me': 3, 'test/no': 5, 'train/me': 3, 'train/no': 56}}. Table: `reports/metrics/p2_missing_actions.json`.
- **Class-share effect (P2-PRE-004, `reports/metrics/p2_exclusion_effect.json`):** train per-class counts before → pool: gl 1147 → 1147 (22.94% → 23.41%), me 1329 → 1307 (26.58% → 26.68%), pi 1457 → 1443 (29.14% → 29.45%), no 1067 → 1002 (21.34% → 20.45%); binary no-tumor share 21.34% → 20.45%. Projected internal-test (pool / 5): min 200.4 per class (≥ 150: True).
<!-- p2-91:end -->

### 9.2 Standardization (P2.2, run P2-PRE-003)
D-004 as amended: grayscale → threshold 20 → 5 px elliptical open+close → largest external contour → bbox + 5 px margin → centred zero-pad to square → resize 256 (INTER_AREA shrinking, INTER_LINEAR enlarging) → PNG. The crop is computed from the image alone; the mask is used only to check that no tumor pixel is cut. Applied identically to all 6000 images (incl. excluded, dropped and official-test; nothing fitted); 4793 mask PNGs. Evidence: `reports/metrics/p2_preprocess.json`; files `data/processed/crops/{images,masks}/`.
- **Fallbacks:** 0 (reasons none). The margin box never cut a tumor pixel and no contour was below 5% of the image, so no image fell back to the full image.
- **Mask pixels lost to cropping:** 0; **masks emptied by the resize:** 0. Area ratio mask_px_processed / (mask_px_raw × scale²): min 0.872, median 1.0000, max 1.047 (0 outside 0.8–1.25).
- **Scale:** 0.19–1.67, median 0.57. Interpolation: 5791 area, 197 linear, 12 none (side already 256).
- **Crop is a near no-op (box > 95% of image), per split × class:** train gl 9/me 62/pi 277/no 56; test gl 4/me 46/pi 46/no 2 (total 502). The share differs strongly by class (pituitary has many full-frame images), so it is a potential source fingerprint; it feeds the P2.5 probes (reported, not acted on).
- **Brain parts outside the largest contour (fg_outside_crop_frac):** 98 images > 1%, 12 > 5% (max 0.120); per split × class > 1%: train gl 21/me 24/pi 2/no 36; test gl 1/me 11/pi 1/no 2. Top five: _train_02732_no_ax (0.120), _train_03461_no_sa (0.076), _train_03457_no_sa (0.075), _train_03140_no_sa (0.073), _train_03139_no_sa (0.073).
- **The 24 images with brain_frac < 0.2:** all 24 cropped normally (fallback: 0), mask pixels outside crop: 0; most are small heads inside a wide black frame, which the crop removes.
- **Annotation agreement on identical images** (an upper reference for segmentation Dice, not a model result): 29 dropped-vs-kept tumor pairs from P2.1, Dice mean 0.978, median 1.000, min 0.893 (IoU mean 0.959, min 0.806); the 14 differing pairs: Dice mean 0.955, median 0.965, min 0.893. List in `p2_preprocess.json` → `metrics.annotation_agreement.differing_list`.
- **Idempotence:** a re-run of 20 seeded images reproduces the PNG bytes (True).
- **Figures.** `reports/figures/p2_preprocess_before_after.png` — caption: raw image with the crop box (orange) and mask contour (blue) beside the processed image, for 1 random image per class × plane, the worst fg_outside_crop_frac images (no fallback occurred). `reports/figures/p2_lowbrain_review.png` — caption: all 24 images with brain_frac < 0.2, before with the crop box and after; the crops are tight on the head and keep every tumor.

- **Crop success rate, fallbacks, mask pixels lost:** 6,000 of 6,000 images cropped by the contour rule, fallbacks 0, mask pixels lost 0 (`reports/metrics/p2_preprocess.json` → `metrics.n_images_processed`, `metrics.fallback.n`, `metrics.mask_pixels_lost_total`). Before/after grid: `reports/figures/p2_preprocess_before_after.png` (caption above).

<!-- p2-groups:begin (generated by btmri.preprocessing.split_groups_docs) -->
<!-- p2-zero:begin -->
**Background zeroing (P2.5b, run P2-PRE-005, D-004 amendment A9; `reports/metrics/p2_zeroing.json`).** Every pixel further than d px from the head mask of the processed image is set to 0; head mask = threshold 20 + 5 px elliptical open+close + largest contour filled (the P2.2 rule, image-only, so the app applies it unchanged; `btmri.preprocessing.zero_background`, called from `standardize_one` behind `standardize.zero_background.enabled`). Masks are unchanged (`crops/masks/`). Zeroed images: `data/processed/crops_z/images/`; metadata columns `processed_z_path`, `zeroed_px_frac` (share of the image forced to 0); `data.image_variant: zeroed` is the default for loaders.

| d (px) | tumor pixels outside the dilated head (all 4,793 masks) | images affected | mean fraction of image zeroed (gl / me / pi / no) |
|---|---|---|---|
| 5 | 124 | 1 | 0.300 / 0.276 / 0.223 / 0.352 |
| 10 | 0 | 0 | 0.249 / 0.226 / 0.175 / 0.303 |
| 15 | 0 | 0 | 0.203 / 0.182 / 0.135 / 0.259 |

**d = 10 px is FIXED (A12 item 5; `configs/preprocess.yaml`, asserted by the code; no code path chooses it from masks).** History (P2.5b): d = 10 was the smallest candidate (A9 range 5–15) with 0 tumor pixels zeroed in every image. At d = 5, 1 image loses 124 tumor pixels (brisc2025_train_00687_gl_co_t1.jpg [internal_test]); the train-side masks alone would have allowed d = 5. **Disclosure (L1; recorded as the protocol deviation in A12 item 6 and in `reports/metrics/p2_zeroing.json` → `metrics.protocol_deviation`):** the P2.5b rule read every mask including test-role masks, so the internal-test mask of that image decided between d = 5 and d = 10; it is a safety constraint (never zero a tumor pixel), not a performance criterion, and no image or label of the test sets entered any fit. Check on the written images: tumor pixels zeroed = 0 over 4793 masks; idempotent on a seeded sample of 20: True. Groups, folds, internal-test and clean lists are unchanged (hashes asserted in `tests/test_p2_zeroing.py`).

**Figure caption — `reports/figures/p2_zeroing_review.png`.** Processed image (left of each pair) and zeroed image (right) with the tumor mask contour (blue), for 1 random dev image per class × plane (12) and the 4 dev images with the largest zeroed fraction (all no-tumor coronal slices with a small head in a large frame; the largest zeroed share is 62% of the image). The head, skull and every tumor contour stay intact; only the frame is blanked.
<!-- p2-zero:end -->

### 9.3 Split groups — final (P2.3b, runs P2-SPL-001 sweeps / P2-SPL-003 final groups)
Status: **final** (NCC 0.93, tier-2 ON, centered cosine 0.87); limit-rule branch fired: **configured_cosine**. Chosen by the Sub-Director after visual review of `p2_split_pairs_review.png` and `p2_tier2_pairs_review.png` (verdict text stored in `configs/splits.yaml` → `groups.decision_evidence`). All numbers below are generated from `reports/metrics/p2_duplicates_tier2.json` and `reports/metrics/p2_split_groups.json` by `btmri.preprocessing.split_groups_docs`.
Pool for the 2% limit: 4899 images (official train − 63 excluded − 38 exact duplicates) → limit **97** images. Group size = pool images in the group (+ official-test images in the all-6,000 graph); excluded and dropped images only act as bridges. `split_group` uses official-train images only (C2); `split_group_all` uses all 6,000 and serves clean-t2 and the official-test cluster bootstrap only. A split-grouping pair at threshold t is raw NCC ≥ t **or** cropped NCC ≥ t (C4).

**Cropped tier-1 (NCC ≥ 0.98 on the processed 256² images, `data/processed/dup_pairs_crop.parquet`).**

| Pairs ≥ 0.98 | train-train | test-test | train-test | total |
|---|---|---|---|---|
| raw (P1) | 1210 | 58 | 616 | 1884 |
| cropped | 1197 | 56 | 609 | 1862 |
| union raw ∪ cropped | 1217 | 63 | 630 | 1910 |
| found on both | 1190 | 51 | 595 | 1836 |
| raw only | 20 | 7 | 21 | 48 |
| cropped only | 7 | 5 | 14 | 26 |

Source: `reports/metrics/p2_duplicates_tier2.json` → `metrics.cropped_tier1`. The raw counts reproduce P1 (check = True; reconstructed raw clusters identical to `dup_cluster_t1` = True). Tier-1 union clusters (`dup_cluster_t1u`, all 6,000): 1730 non-singleton, largest 6 images (0.12% of train).

| Official-test images with a train tier-1 match | all | gl | me | pi | no |
|---|---|---|---|---|---|
| raw only (P1) | 566/1000 (56.6%) | 69/254 (27.2%) | 278/306 (90.8%) | 219/300 (73.0%) | 0/140 (0.0%) |
| union raw ∪ cropped | 569/1000 (56.9%) | 69/254 (27.2%) | 280/306 (91.5%) | 219/300 (73.0%) | 1/140 (0.7%) |

**Split-grouping sweep** (`p2_split_groups.json` → `metrics.ncc_sweep`; (a) official-train graph, (b) all-6,000 graph):

| NCC t | (a) groups | (a) largest | (a) % pool non-singleton | (b) largest (images / pool) | (b) test images linked to train | (a) histogram 1/2/3–5/6–10/11–20/21–50/>50 |
|---|---|---|---|---|---|---|
| 0.93 | 2966 | 19 (0.39%) | 59.5% | 22 / 19 | 687 (68.7%) | 1984 / 713 / 160 / 93 / 16 / 0 / 0 |
| 0.94 | 3219 | 16 (0.33%) | 56.1% | 19 / 16 | 656 (65.6%) | 2150 / 860 / 141 / 62 / 6 / 0 / 0 |
| 0.95 | 3471 | 10 (0.20%) | 52.2% | 14 / 12 | 627 (62.7%) | 2340 / 1012 / 86 / 33 / 0 / 0 / 0 |
| 0.96 | 3656 | 7 (0.14%) | 49.0% | 12 / 10 | 589 (58.9%) | 2497 / 1121 / 31 / 7 / 0 / 0 / 0 |
| 0.97 | 3727 | 5 (0.10%) | 47.5% | 6 / 3 | 573 (57.3%) | 2570 / 1147 / 10 / 0 / 0 / 0 / 0 |

**NCC bands** (pool-pool pairs not already ≥ 0.98; baseline = 10,000 random pool pairs, seed 42: cross-class 74.0%, cross-plane 66.1%, adjacent file index (|Δ| ≤ 5) 0.2%):

| Band | pairs | cross-class | cross-plane | adjacent index ≤ 5 | source both / raw only / crop only |
|---|---|---|---|---|---|
| 0.93–0.94 | 665 | 2.1% (14) | 0.0% (0) | 46.3% | 148 / 306 / 211 |
| 0.94–0.95 | 535 | 0.6% (3) | 0.0% (0) | 48.0% | 223 / 186 / 126 |
| 0.95–0.96 | 399 | 1.0% (4) | 0.0% (0) | 47.9% | 212 / 124 / 63 |
| 0.96–0.97 | 128 | 0.0% (0) | 0.0% (0) | 54.7% | 92 / 30 / 6 |
| 0.97–0.98 | 23 | 0.0% (0) | 0.0% (0) | 65.2% | 19 / 3 / 1 |

**Final groups** (NCC 0.93, tier-2 centered cosine 0.87): `split_group` has 2816 groups over the pool, largest 34 images (0.69% of the pool; limit 97, within limit = True); 63.2% of pool images sit in non-singleton groups; histogram {1: 1802, 2: 726, 3-5: 170, 6-10: 100, 11-20: 16, 21-50: 2, >50: 0}. With tier-2 off (same NCC edges) the largest group would be 19 and 59.5% non-singleton; tier-2 adds 287 pool-pool pairs beyond NCC ≥ 0.93 (0.0% cross-class, 0.0% cross-plane). Limit-rule trace: configured_cosine → 34. `split_group_all` as of P2.3b (NCC edges only; replaced in P2.3c, see below): largest 57 images, 703 official-test images (70.3%) share a group with a train image (per class: gl 108/254, me 282/306, pi 279/300, no 34/140).

**P2.3c: tier-2 edges added to `split_group_all`** (run P2-SPL-004, `reports/metrics/p2_split_groups.json` → `metrics.split_group_all_tier2`; centered tier-2 cosine >= 0.87 over all 6,000 images (train-train, train-test, test-test); `split_group` unchanged, sha256 `e08aacbfcf5c…`). 1389 tier-2 edges over all 6,000 images, 396 of them train-test; every such pair now shares a group = True.

| `split_group_all` | largest group (images) | test images linked to train | gl | me | pi | no |
|---|---|---|---|---|---|---|
| before (NCC only) | 22 | 687/1000 (68.7%) | 107/254 | 282/306 | 279/300 | 19/140 |
| after (NCC ∪ tier-2) | 57 | 703/1000 (70.3%) | 108/254 | 282/306 | 279/300 | 34/140 |

Official-test images with no train image in their `split_group_all` (clean-t2 basis, before the CT exclusions): 313 → 297 (per class after: {'gl': 146, 'me': 24, 'pi': 21, 'no': 106}).

**P2.1b: pool after the A10/A11 CT exclusions** (run P2-SPL-005, `reports/metrics/p2_split_groups.json` → `metrics.after_a11_exclusions`). Edges unchanged, `split_group` / `split_group_all` byte-identical to P2.3c (sha256 `e08aacbfcf5c…` / `eb156e994bee…`; excluded images stay bridges).

| Pool | images | 2% limit | largest group | % pool non-singleton | within limit |
|---|---|---|---|---|---|
| before (10 exclusions) | 4956 | 99 | 34 (0.69%) | 63.40% | True |
| after (73 exclusions) | 4899 | 97 | 34 (0.69%) | 63.22% | True |

Groups that contain more than one tumor class: 4 (64 pool images; 4 without tier-2): they arise from the few cross-class NCC links, never from tier-2.

**The 5 largest `split_group`s** (`p2_split_groups.json` → `metrics.five_largest_groups`; pool images):

| group | size | gl / me / pi / no | ax / co / sa | file index range |
|---|---|---|---|---|
| g00007 | 34 | 34 / 0 / 0 / 0 | 34 / 0 / 0 | 8–378 |
| g00029 | 25 | 7 / 18 / 0 / 0 | 25 / 0 / 0 | 36–1564 |
| g01580 | 20 | 0 / 0 / 0 / 20 | 20 / 0 / 0 | 2569–2820 |
| g00062 | 19 | 2 / 17 / 0 / 0 | 19 / 0 / 0 | 144–1567 |
| g02678 | 19 | 0 / 0 / 19 / 0 | 0 / 0 / 19 | 4581–4991 |

Largest group g00007: 34 images, classes {'gl': 34, 'me': 0, 'pi': 0, 'no': 0}, planes {'ax': 34, 'co': 0, 'sa': 0}.

**Tier-2** (timm `resnet50`, weight tag `a1_in1k`, frozen, GAP 2048-d, 256² input, grayscale ×3, ImageNet mean/std; centering mean over 4994 official-train images (frozen set, see `tier2.centering_index`), then L2-normalised). Centered cosine, `reports/metrics/p2_duplicates_tier2.json` → `metrics.sweep.rows.centered`:

| cosine c | pool-pool pairs | added beyond NCC ≥ 0.93 | added cross-class | added cross-plane | largest group, tier-2 alone | largest group, NCC 0.93 ∪ tier-2 |
|---|---|---|---|---|---|---|
| 0.85 | 1194 | 478 | 0.0% | 0.0% | 64 | 115 |
| 0.86 | 951 | 366 | 0.0% | 0.0% | 36 | 92 |
| 0.87 | 748 | 287 | 0.0% | 0.0% | 20 | 34 |
| 0.88 | 579 | 217 | 0.0% | 0.0% | 20 | 25 |
| 0.89 | 411 | 152 | 0.0% | 0.0% | 20 | 20 |
| 0.90 | 281 | 91 | 0.0% | 0.0% | 15 | 19 |
| 0.91 | 195 | 60 | 0.0% | 0.0% | 13 | 19 |
| 0.92 | 132 | 27 | 0.0% | 0.0% | 4 | 19 |
| 0.93 | 79 | 11 | 0.0% | 0.0% | 4 | 19 |
| 0.94 | 50 | 5 | 0.0% | 0.0% | 4 | 19 |
| 0.95 | 28 | 4 | 0.0% | 0.0% | 4 | 19 |
| 0.96 | 16 | 2 | 0.0% | 0.0% | 4 | 19 |
| 0.97 | 8 | 0 | — | — | 2 | 19 |

Raw (uncentered) cosine, for comparison (`metrics.sweep.rows.raw`):

| cosine c | pool-pool pairs | added | added cross-class | largest alone | largest combined |
|---|---|---|---|---|---|
| 0.85 | 105006 | 102160 | 20.4% | 4336 | 4337 |
| 0.86 | 63785 | 60978 | 16.7% | 4159 | 4162 |
| 0.87 | 36934 | 34188 | 13.2% | 2285 | 2286 |
| 0.88 | 20812 | 18188 | 10.4% | 1237 | 1252 |
| 0.89 | 11453 | 8995 | 7.9% | 1083 | 1132 |
| 0.90 | 6554 | 4338 | 6.0% | 318 | 607 |
| 0.91 | 4046 | 2101 | 4.4% | 205 | 403 |
| 0.92 | 2731 | 1096 | 1.9% | 140 | 302 |
| 0.93 | 2020 | 635 | 0.5% | 43 | 74 |
| 0.94 | 1569 | 407 | 0.0% | 20 | 21 |
| 0.95 | 1146 | 238 | 0.0% | 20 | 20 |
| 0.96 | 564 | 89 | 0.0% | 12 | 20 |
| 0.97 | 129 | 20 | 0.0% | 4 | 19 |

Lowest cosine at which the combined largest group is ≤ 97: centered **0.86**, raw **0.93** (`None` = never within the swept range). Tier-2 is used in the final `split_group` (centered, cosine 0.87).

**Figures (captions).**
- `reports/figures/p2_split_threshold_sweep.png` — (a) largest group and (b) share of pool images in non-singleton groups versus the split-grouping NCC threshold, official-train and all-6,000 graphs, with the 2% limit and the chosen threshold marked; (c) cross-class share of pairs in each NCC band versus 10,000 random pairs.
- `reports/figures/p2_split_pairs_review.png` — 6 random official-train pairs in each of the five NCC bands 0.93–0.98 (seed 42), processed images side by side, labelled B<band>-<k> with NCC, source, class and plane (for the Sub-Director's visual verdict).
- `reports/figures/p2_tier2_sweep.png` — (a) largest group versus cosine for tier-2 alone and combined with the chosen NCC, centered and raw (log scale, 2% limit, chosen cosine marked); (b) cross-class share of the pairs tier-2 adds beyond NCC ≥ 0.93, versus random pairs.
- `reports/figures/p2_tier2_pairs_review.png` — 6 random tier-2-added pairs (no NCC ≥ 0.93 link) in each of four centered-cosine bands, labelled T<band>-<k>, with cosine, class and plane.

Review pair lists (basenames, scores) are stored in `p2_split_groups.json` → `metrics.review_pairs` and `p2_duplicates_tier2.json` → `metrics.review_pairs`.
<!-- p2-groups:end -->

<!-- p2-ct:begin (generated by btmri.preprocessing.split_groups_docs) -->
### 9.3b Class-blind CT screen (D-019 A10/A11): closed, 73 exclusions applied
Runs P2-AUD-002 (round 1), P2-AUD-003 (rounds 2-3), P2-AUD-004 (closure), `reports/metrics/p2_ct_candidates.json`; verdicts in `configs/ct_review.yaml`, scores in `data/processed/ct_scores.parquet` (all 6,000 images, every class, train and test; full table in `metrics.all_images`). Selection is by per-image visual verdict only; no filename-range rule (A11 condition 3). Exclusions were applied in P2.1b (`exclusions.csv`, reason `non_mri_ct`, per-image evidence = round, tile, figure, ring score, cosine, nearest confirmed).

**Closure table.** A11 closure rule: review rounds of the next >= 50 highest-scoring unreviewed candidates (class-blind) until a round yields 0 new confirmed CT; per-round yield reported; no filename-range rule (A11 condition 3).

| Round | reviewed | new CT | ids of new CT |
|---|---|---|---|
| 1 | 54 | 45 | C01…C54 (45 tiles) |
| 2 | 105 | 18 | D01, D02, D03, D04, D05, D06, D07, D08, D09, D10, D11, D12, D13, D15, D23, D24, D25, D38 |
| 3 | 160 | 0 | — |

round 3 (160 highest-cosine unreviewed candidates, all classes) yielded 0 new CT, so the screen is closed; 562 lower-scoring round-3 candidates (cosine < 0.54) stay unreviewed.

| Confirmed CT incl. the 4 c00260 images | n |
|---|---|
| test/me | 3 |
| test/no | 5 |
| train/me | 3 |
| train/no | 56 |
| **total** | **67** |

**A11 limit (≤ 10% of any class):** train/me 3/1329 = 0.23%; train/no 56/1067 = 5.25%; test/me 3/306 = 0.98%; test/no 5/140 = 3.57%; all/me 6/1635 = 0.37%; all/no 61/1207 = 5.05% — all within limit = True.

**Class-share effect** (`reports/metrics/p2_exclusion_effect.json`): no-tumor share of the train side 21.34% → 20.45% (pool 4899 images); projected internal-test min 200.4 per class.

**Observation only (not a selection rule).** The confirmed CT images lie in contiguous filename ranges, consistent with one or two CT batches in the release: test: 8 images, indices 261–605; train: 59 images, indices 1252–2828. Full sorted lists in the JSON.

**Round 1** (`p2_ct_candidates.png`): {'ct': 45, 'not_ct': 5, 'ref_excluded': 4}. **Round 2** (`p2_ct_candidates_r2.png` / `_r2b.png`, 105 tiles): {'not_ct': 87, 'ct': 18}. **Round 3** (`p2_ct_candidates_r3.png` / `_r3b.png`, tiles E01–E160 of 722 candidates with cosine ≥ 0.40): 0 CT; cosine bins {'[0.40, 0.50)': 511, '[0.50, 0.60)': 201, '[0.60, 1.00]': 10}; 562 lower-scoring candidates unreviewed.

**Captions.** `p2_ct_candidates*.png` — numbered tiles of the processed 256² images with class-plane, ring score and cosine to the nearest confirmed CT (C = round 1, D = round 2, E = round 3); red title = official-test. `p2_largest_groups.png` — members of g00007 and g00029.
<!-- p2-ct:end -->

<!-- p2-probes:begin (generated by btmri.audit.probes_p2_docs) -->
### 9.4 Shortcut probes and JPEG traces (P2.5 / P2.5b / P2.5c, runs P2-PRB-001, 003, 004, 005, 006 (blur diagnostics), 007 (A12 CV), 006-01..24 (official audit), P2-PRE-006)
_Generated from `reports/metrics/p2_probe_cv.json` (P2-PRB-001, zeroed block P2-PRB-005/006), `reports/metrics/p2_jpeg_traces.json` (P2-PRB-003), `reports/metrics/p2_probe_comparison.json` (run P2-PRB-004); per-image out-of-fold predictions: `reports/metrics/p2_probe_predictions_cv.parquet`. Do not edit by hand._

**Design.** Features were computed only for dev (3,920) and the official test (1,000; scored only in the P2.5c audit); the internal-test was never opened (`internal_test_rows_in_feature_table` = 0). Probes are scikit-learn Pipelines (imputer, scaler, model fitted on training folds only, L4), `class_weight="balanced"`, on `folds.csv` (L2/L7), metric = balanced accuracy (chance 0.50 binary, 0.25 4-class), mean ± std over the 5 folds. "Outside" = further than 10 px from the brain mask (threshold 20 + the P2.2 morphology + largest contour filled).

**Criterion verdict, UNZEROED images (P2.5; A9 definition, probe (ii), both models, dev CV mean; superseded by A12, history).** binary LR 0.903, HGB 0.919 (limit 0.65); 4-class LR 0.677, HGB 0.720 (limit 0.40) → **FAIL** (`metrics.criterion` in `reports/metrics/p2_probe_cv.json`).

Official-test audit: run `P2-PRB-006`, see `reports/metrics/p2_probe_test_audit.json` and the A12 block below; the A9 verdicts in this subsection are history (superseded by A12).

**Fixed d = 10 px and safety check per role (A12 item 5, run P2-PRE-006; `reports/metrics/p2_zeroing.json` → `metrics.safety_after_fixing`).** d is a constant of `configs/preprocess.yaml`; no code path chooses it from masks. Check done after the choice, reported separately per role (CLAUDE.md L1):

| role | masks checked | tumor px zeroed (written images) | tumor px outside the dilated head |
|---|---|---|---|
| dev | 3118 | 0 | 0 |
| internal_test | 779 | 0 | 0 |
| official_test | 860 | 0 | 0 |
| excluded | 7 | 0 | 0 |
| dropped_duplicate | 29 | 0 | 0 |

Total tumor pixels zeroed: 0; outside the dilated head: 0 (expected 0).

**L1 protocol deviation (A12 item 6; `reports/metrics/p2_zeroing.json` → `metrics.protocol_deviation`).** In P2.5b the dilation d was chosen with the brief's rule 'smallest d in {5, 10, 15} with 0 tumor pixels zeroed in every image', evaluated on the masks of ALL roles. That read one internal-test mask (train_00687_gl_co): at d = 5 it loses 124 tumor pixels, so d = 10 was chosen instead of 5 (the train-side masks alone would have allowed d = 5). CLAUDE.md L1 (as tightened in A12) forbids choosing or checking any parameter with internal-test or official-test masks. A12 item 5/6: d = 10 px is kept (the more conservative value) and is now FIXED in configs/preprocess.yaml; no code path chooses d from masks. Impact: nil on fitted objects and scores: nothing was fitted, scored or selected on any internal-test image or label; d is a safety margin that can only keep more of the image, and no model had been trained when it was chosen. The only test-role information used was the single fact 'd = 5 would clip one image'.

**A12 criterion (D-004 amendment A12 item 1; run P2-PRB-007; `reports/metrics/p2_probe_cv.json` → `metrics.criterion_a12`).** (ii*) = background features (outside the 10-px-dilated head) + 8-px-grid blockiness features measured at the processed image's own grid; every projected-grid feature (blk_proj_*) removed (D-004 amendment A12 item 1). Dev grouped CV balanced accuracy <= 0.65 binary and <= 0.40 4-class for BOTH LR and HGB. Result on the zeroed images, dev CV balanced accuracy: binary LR 0.529, HGB 0.549 (limit 0.65); 4-class LR 0.267, HGB 0.274 (limit 0.40) → **PASS**. Label shuffle of (ii*): binary-lr 0.497, binary-hgb 0.503, 4class-lr 0.250, 4class-hgb 0.252 (chance 0.50 / 0.25).

History, clearly superseded: the A9 definition on (ii) (with projected-grid features) gave 0.919 / 0.720 on unzeroed images (`metrics.criterion`) and binary 0.709 / 4-class 0.375 on zeroed images (`metrics.criterion_zeroed`); both carry `superseded_by` in the JSON.

**Documented residual shortcut (A12 item 2; `reports/metrics/p2_probe_cv.json` → `metrics.residual_shortcut`).** _documented residual shortcut (A12): original-resolution fingerprint; P3 baseline row + resolution counterfactual test._ The 8-px-grid ratio of the original JPEG, projected into the processed image, tracks the resize scale (corr 0.66) and not the raw blockiness (corr 0.017); the scale itself reveals the source because the no-tumor images are smaller. This is intrinsic to the pixels (D-004 A12). Dev CV balanced accuracy (binary LR / HGB | 4-class LR / HGB):

| probe | feature | binary LR / HGB | 4-class LR / HGB |
|---|---|---|---|
| scale only (`ref_scale`) | resize scale = 256 / original crop side | 0.781 / 0.804 | 0.509 / 0.556 |
| log original crop side (`res_logside`) | log10 of the original crop side (px) | 0.774 / 0.804 | 0.501 / 0.557 |
| projected grid only (`res_projgrid`) | blk_proj_h/v/all | 0.715 / 0.707 | 0.375 / 0.340 |

Next: P3: scale-only probe as a baseline row next to the CNN; resolution counterfactual test on internal-test tumor images (D-004 A12 item 3); resolution-randomizing augmentation (D-010 A12).

**Official-test audit (run P2-PRB-006-01..24; `reports/metrics/p2_probe_test_audit.json`; per-image predictions `reports/metrics/p2_probe_predictions_official.parquet`).** "Audit probe, not a model": each of the 24 configurations is fitted on all 3,920 dev images (zeroed) and scores the 1,000 official images once; all 1,000 / 990 non-excluded / clean-t1 (424) / clean-t2 (294) come from the same predictions. Official numbers are labelled paper-comparable, leakage-affected. Balanced accuracy, LR / HGB (the dev-CV column is the matching `metrics.zeroed.configs` / `metrics.a12.configs` value):

| probe (binary) | dev CV | all 1,000 | 990 non-excluded | clean-t1 | clean-t2 |
|---|---|---|---|---|---|
| (i) processed-file metadata | 0.588 / 0.648 | 0.682 / 0.728 | 0.688 / 0.735 | 0.671 / 0.739 | 0.644 / 0.752 |
| (ii*) removable source trace: background + 8-px-grid blockiness [A12 CRITERION] | 0.529 / 0.549 | 0.517 / 0.537 | 0.515 / 0.537 | 0.520 / 0.553 | 0.513 / 0.530 |
| (ii) A9 source trace [superseded by A12; diagnostic] | 0.709 / 0.702 | 0.724 / 0.730 | 0.739 / 0.742 | 0.750 / 0.742 | 0.758 / 0.767 |
| (iii) processed 8x8 thumbnail | 0.923 / 0.937 | 0.933 / 0.960 | 0.950 / 0.978 | 0.972 / 0.978 | 0.968 / 0.979 |
| (iv) resampling/texture diagnostic | 0.809 / 0.790 | 0.774 / 0.790 | 0.779 / 0.794 | 0.813 / 0.806 | 0.781 / 0.779 |
| scale only (residual shortcut) | 0.781 / 0.804 | 0.815 / 0.844 | 0.827 / 0.859 | 0.861 / 0.891 | 0.909 / 0.933 |

| probe (4-class) | dev CV | all 1,000 | 990 non-excluded | clean-t1 | clean-t2 |
|---|---|---|---|---|---|
| (i) processed-file metadata | 0.444 / 0.490 | 0.489 / 0.519 | 0.491 / 0.524 | 0.454 / 0.464 | 0.486 / 0.504 |
| (ii*) removable source trace: background + 8-px-grid blockiness [A12 CRITERION] | 0.267 / 0.274 | 0.259 / 0.338 | 0.259 / 0.340 | 0.236 / 0.314 | 0.207 / 0.286 |
| (ii) A9 source trace [superseded by A12; diagnostic] | 0.375 / 0.356 | 0.393 / 0.482 | 0.400 / 0.487 | 0.377 / 0.480 | 0.344 / 0.493 |
| (iii) processed 8x8 thumbnail | 0.745 / 0.840 | 0.720 / 0.870 | 0.730 / 0.879 | 0.723 / 0.831 | 0.743 / 0.842 |
| (iv) resampling/texture diagnostic | 0.530 / 0.528 | 0.505 / 0.604 | 0.506 / 0.606 | 0.476 / 0.519 | 0.451 / 0.550 |
| scale only (residual shortcut) | 0.509 / 0.556 | 0.539 / 0.556 | 0.545 / 0.564 | 0.530 / 0.491 | 0.600 / 0.563 |

Binary per-source-class recall (tumor classes: share called tumor; no: share called no-tumor; all 1,000):

| binary config | run | recall gl | recall me | recall pi | recall no |
|---|---|---|---|---|---|
| i-binary-lr | P2-PRB-006-01 | 0.445 | 0.618 | 0.960 | 0.679 |
| i-binary-hgb | P2-PRB-006-02 | 0.909 | 0.853 | 0.813 | 0.600 |
| ii_a12-binary-lr | P2-PRB-006-05 | 0.591 | 0.526 | 0.557 | 0.479 |
| ii_a12-binary-hgb | P2-PRB-006-06 | 0.681 | 0.650 | 0.710 | 0.393 |
| ii-binary-lr | P2-PRB-006-09 | 0.744 | 0.595 | 0.803 | 0.736 |
| ii-binary-hgb | P2-PRB-006-10 | 0.846 | 0.755 | 0.897 | 0.629 |
| iii-binary-lr | P2-PRB-006-13 | 0.988 | 0.784 | 0.987 | 0.950 |
| iii-binary-hgb | P2-PRB-006-14 | 1.000 | 0.958 | 1.000 | 0.936 |
| iv-binary-lr | P2-PRB-006-17 | 0.890 | 0.585 | 0.833 | 0.786 |
| iv-binary-hgb | P2-PRB-006-18 | 0.894 | 0.654 | 0.873 | 0.779 |
| ref_scale-binary-lr | P2-PRB-006-21 | 0.846 | 0.542 | 0.987 | 0.843 |
| ref_scale-binary-hgb | P2-PRB-006-22 | 0.937 | 0.670 | 0.987 | 0.829 |

**P1's 115-meningioma question, answered image by image (`reports/metrics/p2_probe_test_audit.json` → `metrics.meningioma_444`).** P1 found 115 official-test meningioma with raw JPEG chroma 4:4:4 and 115 binary errors (all meningioma) for its header probes. Here 115 official meningioma carry 4:4:4; no P2 probe sees the header (the processed PNGs have none). The number of 4:4:4 meningioma called "no tumor" by ALL 12 binary configurations is 0, by ANY of them 114:

| binary config | run | 4:4:4 meningioma called no-tumor | other meningioma called no-tumor |
|---|---|---|---|
| i-binary-lr | P2-PRB-006-01 | 37/115 (0.322) | 80/191 (0.419) |
| i-binary-hgb | P2-PRB-006-02 | 19/115 (0.165) | 26/191 (0.136) |
| ii_a12-binary-lr | P2-PRB-006-05 | 50/115 (0.435) | 95/191 (0.497) |
| ii_a12-binary-hgb | P2-PRB-006-06 | 38/115 (0.330) | 69/191 (0.361) |
| ii-binary-lr | P2-PRB-006-09 | 82/115 (0.713) | 42/191 (0.220) |
| ii-binary-hgb | P2-PRB-006-10 | 44/115 (0.383) | 31/191 (0.162) |
| iii-binary-lr | P2-PRB-006-13 | 50/115 (0.435) | 16/191 (0.084) |
| iii-binary-hgb | P2-PRB-006-14 | 11/115 (0.096) | 2/191 (0.010) |
| iv-binary-lr | P2-PRB-006-17 | 78/115 (0.678) | 49/191 (0.257) |
| iv-binary-hgb | P2-PRB-006-18 | 67/115 (0.583) | 39/191 (0.204) |
| ref_scale-binary-lr | P2-PRB-006-21 | 93/115 (0.809) | 47/191 (0.246) |
| ref_scale-binary-hgb | P2-PRB-006-22 | 76/115 (0.661) | 25/191 (0.131) |

Reading: for the (ii*) criterion probe the 4:4:4 meningioma are not called "no tumor" more often than the other meningioma, so the P1 header coincidence (115 = 115) does not carry over to removable traces. The scale-only probe, the texture probe and (ii) call far more of them "no tumor" than the other meningioma, consistent with the 4:4:4 images belonging to the lower-resolution source (the residual fingerprint); this is a description, not a tested cause.


**Criterion verdict, ZEROED images (P2.5b, A9 definition (ii), superseded by A12 (history); run P2-PRB-005, d = 10 px; `metrics.criterion_zeroed` in `reports/metrics/p2_probe_cv.json`).** binary LR 0.709, HGB 0.702 (limit 0.65); 4-class LR 0.375, HGB 0.356 (limit 0.40) → **FAIL**. Same code, same folds, same features (incl. the 10-px outside dilation) as P2.5; only the pixels differ. Label shuffle of (ii) on zeroed images: binary-lr 0.499, binary-hgb 0.499, 4class-lr 0.254, 4class-hgb 0.249 (chance 0.50 / 0.25).

Balanced accuracy, unzeroed vs zeroed (dev CV mean ± std; `reports/metrics/p2_probe_cv.json` → `metrics.configs` and `metrics.zeroed.configs`):

| Probe | binary LR | binary HGB | 4-class LR | 4-class HGB |
|---|---|---|---|---|
| (i) processed-file metadata — unzeroed | 0.594 ± 0.020 | 0.642 ± 0.026 | 0.450 ± 0.020 | 0.514 ± 0.016 |
| (i) processed-file metadata — zeroed | 0.588 ± 0.019 | 0.648 ± 0.010 | 0.444 ± 0.024 | 0.490 ± 0.010 |
| (i0) file metadata without PNG bytes — unzeroed | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 |
| (i0) file metadata without PNG bytes — zeroed | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 |
| (ii) A9 source trace [superseded by A12; diagnostic] — unzeroed | 0.903 ± 0.011 | 0.919 ± 0.014 | 0.677 ± 0.026 | 0.720 ± 0.025 |
| (ii) A9 source trace [superseded by A12; diagnostic] — zeroed | 0.709 ± 0.022 | 0.702 ± 0.016 | 0.375 ± 0.017 | 0.356 ± 0.013 |
| (iii) processed 8x8 thumbnail — unzeroed | 0.923 ± 0.016 | 0.945 ± 0.021 | 0.746 ± 0.012 | 0.861 ± 0.016 |
| (iii) processed 8x8 thumbnail — zeroed | 0.923 ± 0.017 | 0.937 ± 0.018 | 0.745 ± 0.013 | 0.840 ± 0.014 |
| (iv) resampling/texture diagnostic — unzeroed | 0.738 ± 0.029 | 0.752 ± 0.021 | 0.516 ± 0.035 | 0.503 ± 0.028 |
| (iv) resampling/texture diagnostic — zeroed | 0.809 ± 0.018 | 0.790 ± 0.029 | 0.530 ± 0.029 | 0.528 ± 0.024 |
| (ii-bg) background only — unzeroed | 0.893 ± 0.011 | 0.916 ± 0.017 | 0.672 ± 0.032 | 0.707 ± 0.030 |
| (ii-bg) background only — zeroed | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 |
| (ii-jpeg) blockiness only — unzeroed | 0.709 ± 0.022 | 0.702 ± 0.016 | 0.375 ± 0.017 | 0.356 ± 0.013 |
| (ii-jpeg) blockiness only — zeroed | 0.709 ± 0.022 | 0.702 ± 0.016 | 0.375 ± 0.017 | 0.356 ± 0.013 |
| ref: crop/resize scale only (metadata) — unzeroed | 0.781 ± 0.019 | 0.804 ± 0.013 | 0.509 ± 0.017 | 0.556 ± 0.012 |
| ref: crop/resize scale only (metadata) — zeroed | 0.781 ± 0.019 | 0.804 ± 0.013 | 0.509 ± 0.017 | 0.556 ± 0.012 |
| ref: plane code only (filename, one-hot) — unzeroed | 0.528 ± 0.020 | 0.528 ± 0.020 | 0.265 ± 0.012 | 0.265 ± 0.012 |
| ref: plane code only (filename, one-hot) — zeroed | 0.528 ± 0.020 | 0.528 ± 0.020 | 0.265 ± 0.012 | 0.265 ± 0.012 |

After zeroing every background statistic is a constant (all outside pixels are 0), so the background half of (ii) sits exactly at chance and (ii) reduces to the blockiness half: (ii) = (ii-jpeg) up to the constant columns. Blockiness is measured inside the brain, which zeroing never touches (max abs difference over all dev rows: see `p2_jpeg_traces.json` → `zeroed_variant_dev`). What remains in (ii) is therefore the resize-scale fingerprint of the projected-grid ratio described under JPEG traces; the scale alone gives binary LR 0.781, HGB 0.804. Top-10 univariate features of (ii) after zeroing (direction-free AUC, descriptive): `blk_proj_v` 0.762, `blk_proj_all` 0.756, `blk_proj_h` 0.659, `blk_p8_v` 0.537, `blk_p8_all` 0.524, `blk_p8_h` 0.501, `bg_mean` 0.500, `bg_std` 0.500, `bg_zero_frac` 0.500, `bg_le2_frac` 0.500.

**Blur diagnostics (P2.5b step 7, run P2-PRB-006; dev only, images on disk unchanged, `metrics.zeroed.diagnostics_blur`).** A Gaussian blur of σ px is applied to the zeroed image in feature extraction only. As specified, (ii) RISES: the zeroed image keeps a 10-px ring around the head that still holds source noise, and the blur spills it into the "outside" zone, which re-creates background signal. The halo-corrected columns (outside margin widened by ceil(3σ) px; extra, not requested) remove that artifact and equal the blockiness-only probe, which is the clean measure:

| σ (px) | (ii) binary LR / HGB | (ii) 4-class LR / HGB | (ii-jpeg) binary LR / HGB | (ii-jpeg) 4-class LR / HGB | (ii) halo-corrected binary LR / HGB | (ii) halo-corrected 4-class LR / HGB |
|---|---|---|---|---|---|---|
| 0 (zeroed, no blur) | 0.709 / 0.702 | 0.375 / 0.356 | 0.709 / 0.702 | 0.375 / 0.356 | same as (ii-jpeg) | same as (ii-jpeg) |
| 0.5 | 0.870 / 0.860 | 0.566 / 0.590 | 0.648 / 0.618 | 0.349 / 0.324 | 0.648 / 0.618 | 0.349 / 0.324 |
| 1.0 | 0.843 / 0.867 | 0.598 / 0.622 | 0.512 / 0.527 | 0.305 / 0.282 | 0.512 / 0.527 | 0.305 / 0.282 |

**Balanced accuracy of the P2 probes on the UNZEROED images, dev grouped CV** (`reports/metrics/p2_probe_cv.json` → `metrics.configs.<probe>-<task>-<model>`):

| Probe | binary LR | binary HGB | 4-class LR | 4-class HGB |
|---|---|---|---|---|
| (i) processed-file metadata | 0.594 ± 0.020 | 0.642 ± 0.026 | 0.450 ± 0.020 | 0.514 ± 0.016 |
| (i0) file metadata without PNG bytes | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 |
| (ii) A9 source trace [superseded by A12; diagnostic] | 0.903 ± 0.011 | 0.919 ± 0.014 | 0.677 ± 0.026 | 0.720 ± 0.025 |
| (iii) processed 8x8 thumbnail | 0.923 ± 0.016 | 0.945 ± 0.021 | 0.746 ± 0.012 | 0.861 ± 0.016 |
| (iv) resampling/texture diagnostic | 0.738 ± 0.029 | 0.752 ± 0.021 | 0.516 ± 0.035 | 0.503 ± 0.028 |

Ablations of (ii) and references (same folds):

| Probe | binary LR | binary HGB | 4-class LR | 4-class HGB |
|---|---|---|---|---|
| (ii-bg) background only | 0.893 ± 0.011 | 0.916 ± 0.017 | 0.672 ± 0.032 | 0.707 ± 0.030 |
| (ii-jpeg) blockiness only | 0.709 ± 0.022 | 0.702 ± 0.016 | 0.375 ± 0.017 | 0.356 ± 0.013 |

| Probe | binary LR | binary HGB | 4-class LR | 4-class HGB |
|---|---|---|---|---|
| P1 (a) raw file metadata, on P2 folds | 0.997 ± 0.002 | 0.997 ± 0.003 | 0.772 ± 0.011 | 0.772 ± 0.015 |
| P1 (b) raw metadata + intensity, on P2 folds | 0.996 ± 0.003 | 0.997 ± 0.002 | 0.799 ± 0.013 | 0.820 ± 0.005 |
| P1 (c) raw 8x8 thumbnail, on P2 folds | 0.878 ± 0.018 | 0.959 ± 0.009 | 0.765 ± 0.015 | 0.899 ± 0.012 |

| Probe | binary LR | binary HGB | 4-class LR | 4-class HGB |
|---|---|---|---|---|
| ref: plane code only (filename, one-hot) | 0.528 ± 0.020 | 0.528 ± 0.020 | 0.265 ± 0.012 | 0.265 ± 0.012 |
| ref: crop/resize scale only (metadata) | 0.781 ± 0.019 | 0.804 ± 0.013 | 0.509 ± 0.017 | 0.556 ± 0.012 |
| ref: plane code + scale | 0.775 ± 0.019 | 0.842 ± 0.025 | 0.573 ± 0.025 | 0.601 ± 0.015 |

Sanity rows: label shuffle of the whole dev set, (ii): binary LR 0.503, binary HGB 0.503, 4-class LR 0.256, 4-class HGB 0.248 (chance 0.50 / 0.25, 5 repeats); Dummy most_frequent 0.500 / 0.250; Dummy stratified 0.548 / 0.227. (i0) is exactly at chance by construction.

**What carries the (ii) signal** (descriptive, nothing selected from it; direction-free univariate AUC of one feature, tumor vs no-tumor, whole dev): `bg_bin_3_5` 0.920, `bg_bin_6_10` 0.853, `bg_le2_frac` 0.839, `bg_zero_frac` 0.821, `bg_mean` 0.800, `bg_std` 0.777. Background-only (ii-bg) and blockiness-only (ii-jpeg) rows above split the probe into its two halves. Mean exact-zero share of the background per class (dev): gl 0.547, me 0.501, pi 0.428, no 0.789; share of images with no outside pixel at all: gl 0.000, me 0.002, pi 0.000, no 0.001.

**JPEG traces, raw vs processed** (`reports/metrics/p2_jpeg_traces.json`; boxes in `reports/figures/p2_jpeg_traces.png`). Cohen's d of the pooled blockiness ratio, no-tumor minus tumor, dev: raw native grid -2.00, processed projected grid 0.75, processed 8-px control 0.14. Dev-CV AUC of blockiness alone (best of LR/HGB): raw 0.963, processed projected 0.779, processed 8-px control 0.561. The processed projected ratio is tied to the resize scale (Pearson with scale 0.66) and almost not to the raw ratio (Pearson 0.017); the scale alone gives AUC 0.823. The gain in AUC when blockiness is added on top of the scale is 0.169 (raw), 0.035 (processed projected), 0.003 (control); retained share 0.21. Signed AUC (tumor higher) inside scale bins, raw / processed projected: scale in (0.0, 0.6]: 0.99 / 0.30 (n=2593); scale in (0.6, 0.8]: 0.88 / 0.33 (n=1026); scale in (0.8, inf]: 0.74 / 0.81 (n=301). **Verdict `traces_survive` = partly** (rule in the JSON: no if gain ≤ 0.02, yes if retained ≥ 0.5): standardization removes most of the native JPEG grid signal, but the resize leaves its own scale-dependent fingerprint.

**Figure caption — `reports/figures/p2_jpeg_traces.png`.** Blockiness ratio (mean |first difference| on grid lines over off-grid lines, inside the brain; 1 = no block structure) per class on dev: left raw images at the native 8-px JPEG grid, middle processed images at the projected original grid, right processed images at their own 8-px grid (control). Official-test rows: included (descriptive only, after the audit).

**Figure caption — `reports/figures/p2_probe_comparison.png`.** Top row: the A12 criterion panel (binary | 4-class), dev CV balanced accuracy of (ii) A9 on zeroed images (hatched grey, superseded), the criterion probe (ii*) in CV (green) and on the official test (vermillion), and the two residual-shortcut probes (scale only, projected grid only); dotted line = limit (chance + 15 pp), dashed = chance. Lower rows: balanced accuracy of each probe on raw images (P1 folds), the same raw features on the P2 folds, the processed images unzeroed and zeroed (dev CV) and the zeroed images on the official test (all 1,000; fitted once on all dev). Mapping: P1 (a) ↔ (i), P1 (b) ↔ (ii) (not identical: (ii) uses background statistics and blockiness, not header fields), P1 (c) ↔ (iii); (i0) and (iv) have no P1 counterpart. P1 numbers are copied from `p1_probe_cv.json`.
<!-- p2-probes:end -->

## 10. Splits and clean test (P2)
**Summary (P2).** Internal-test 979 images (candidate fold 4, every class ≥ 200), dev 3,920 images in 5 folds (783–785 each), clean-t1 424 and clean-t2 294 of the 990 non-excluded official-test images; class shares agree within 0.08 pp (internal-test vs dev) and 0.10 pp (each fold vs dev); 0 grouping edges cross dev ↔ internal-test or two dev folds (`reports/metrics/p2_splits.json` → `metrics.arithmetic`, `metrics.balance`, `metrics.edge_level_audit`). Clean-t1 keeps only 25 meningioma, clean-t2 only 23 meningioma and 20 pituitary: very wide intervals later.

<!-- p2-splits:begin (generated by btmri.data.splits_report) -->
All numbers below are generated from `reports/metrics/p2_splits.json` (run P2-SPL-006) by `btmri.data.splits_report`; lists: `data/processed/{internal_test,folds,clean_test_t1,clean_test_t2}.csv` (git-ignored, rebuilt by `make splits`). Recipe (D-018 + A9, D-006): `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, y = class, groups = `split_group` (official-train graph, NCC ≥ 0.93 ∪ tier-2 centered cosine ≥ 0.87; C2).

**Pool** = official train − 63 excluded − 38 exact duplicates dropped (C1) = **4899** images (gl 1147, me 1307, pi 1443, no 1002; 2816 split groups). The five candidate folds of the first `StratifiedGroupKFold` are the internal-test candidates:

| Candidate | n | gl | me | pi | no | class-share L1 to pool | plane-share L1 to pool | chosen |
|---|---|---|---|---|---|---|---|---|
| 0 | 980 | 230 | 261 | 288 | 201 | 0.00227 | 0.00585 |  |
| 1 | 980 | 229 | 261 | 289 | 201 | 0.00184 | 0.04109 |  |
| 2 | 980 | 230 | 262 | 288 | 200 | 0.00224 | 0.03986 |  |
| 3 | 980 | 229 | 262 | 289 | 200 | 0.00181 | 0.04055 |  |
| 4 | 979 | 229 | 261 | 289 | 200 | 0.00130 | 0.04519 | **yes** |

Choice: candidate fold 4 has the smallest class-share L1 distance to the pool (0.0013); no tie. Checks (D-018 revisit triggers): min class n in internal-test = **200** (≥ 150); max |Δ class share| internal-test vs dev = **0.08 pp** (≤ 2); max |Δ class share| per dev fold vs dev = **0.10 pp** (≤ 2). Split groups: dev 2252, internal-test 564, shared dev ∩ internal-test 0.

**Roles** (counts per class; `role` column of `metadata.parquet`; official_test includes the 10 excluded rows, flagged `is_excluded`):

| Role | n | gl | me | pi | no | ax / co / sa | segmentation subset (tumor) | plane-usable |
|---|---|---|---|---|---|---|---|---|
| dev | 3920 | 918 | 1046 | 1154 | 802 | 1217 / 1315 / 1388 | 3118 | 3905 |
| internal_test | 979 | 229 | 261 | 289 | 200 | 311 / 349 / 319 | 779 | 973 |
| official_test | 1000 | 254 | 306 | 300 | 140 | 398 / 305 / 297 | 860 | 991 |
| excluded | 63 | 0 | 5 | 2 | 56 | 63 / 0 / 0 | 7 | 63 |
| dropped_duplicate | 38 | 0 | 17 | 12 | 9 | 4 / 12 / 22 | 29 | 25 |

**Dev folds** (fold 0 = selection fold; seg = tumor images with a mask; plane-usable = `plane_label_noisy == False`):

| Fold | n | gl | me | pi | no | plane shares ax / co / sa | seg | plane-usable | groups | max Δ class vs dev (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 784 | 184 | 209 | 231 | 160 | 28.4% / 33.9% / 37.6% | 624 | 783 | 449 | 0.05 |
| 1 | 784 | 184 | 209 | 231 | 160 | 35.1% / 34.3% / 30.6% | 624 | 778 | 450 | 0.05 |
| 2 | 785 | 184 | 209 | 231 | 161 | 28.7% / 32.7% / 38.6% | 624 | 781 | 452 | 0.06 |
| 3 | 784 | 183 | 210 | 230 | 161 | 30.1% / 34.9% / 34.9% | 623 | 782 | 450 | 0.10 |
| 4 | 783 | 183 | 209 | 231 | 160 | 33.0% / 31.8% / 35.2% | 623 | 781 | 451 | 0.06 |

**Official test and clean lists** (excluded rows removed from clean lists; counts per class × plane; share kept = clean ÷ non-excluded official):

| Set | n | gl (ax/co/sa) | me (ax/co/sa) | pi (ax/co/sa) | no (ax/co/sa) |
|---|---|---|---|---|---|
| official, as released | 1000 | 254 (85/81/88) | 306 (137/86/83) | 300 (124/90/86) | 140 (52/48/40) |
| official, non-excluded | 990 | 254 (85/81/88) | 302 (134/85/83) | 299 (124/89/86) | 135 (47/48/40) |
| clean-t1 | 424 | 185 (51/53/81) | 25 (13/9/3) | 80 (46/19/15) | 134 (46/48/40) |
| clean-t2 | 294 | 146 (21/44/81) | 23 (11/9/3) | 20 (4/6/10) | 105 (23/42/40) |

| Share kept | gl | me | pi | no |
|---|---|---|---|---|
| clean-t1 | 72.8% (185/254) | 8.3% (25/302) | 26.8% (80/299) | 99.3% (134/135) |
| clean-t2 | 57.5% (146/254) | 7.6% (23/302) | 6.7% (20/299) | 77.8% (105/135) |

**Arithmetic.** dev 3920 + internal-test 979 + excluded 63 + dropped duplicates 38 = **5000** (= 5000); official test 1000 = 990 + 10 excluded (kept as released); all 6000 images have exactly one role.
**Edge-level leakage audit** (from the pair files and tier-2 features, not from group ids): edges inside the modelling set — exact 0, NCC ≥ 0.93 raw 2495, cropped 2254, tier-2 ≥ 0.87 748; edges that cross dev ↔ internal-test or two dev folds: **0**. Edges from clean-t1 to any official-train image: **0**; from clean-t2 (every grouping edge type): **0**.

![p2_split_balance](../reports/figures/p2_split_balance.png)

**Figure caption — `reports/figures/p2_split_balance.png`.** (a) Class shares of the five dev folds, the internal-test hold-out and the dev set overall; the grey band is the dev share ± 2 pp allowed by D-006/D-018. (b) The same for the imaging planes (reported only; planes are not a balancing criterion, so the spread is larger). (c) Number of official-test images per class as released, in clean-t1 and in clean-t2: the clean lists keep almost all no-tumor images but few meningioma and pituitary images, which is the P1 leakage finding seen from the test side. Source: `reports/metrics/p2_splits.json`.
<!-- p2-splits:end -->

## 11. Outliers after preprocessing; data loaders (P2.6)
**Summary (P2).** After preprocessing 6.96% of dev images are flagged by ≥ 2 methods (justified in §11.1, not below 5%); the loaders pass a one-batch GPU smoke test for classification, segmentation and plane (peak VRAM 1.83 GB); the A12 additions give a dev-only resolution reference (target 344 px) and a raw-space counterfactual whose probe-level validity check says it moves the fingerprint (§11.3).

<!-- P2.6 BEGIN -->

### 11.1 Outliers after preprocessing (run P2-AUD-005)

Measured on the **dev set only** (3920 images, `zeroed` variant; limits fitted on dev; no internal-test / official image read). Features inside the head mask of the processed image; width, height, aspect and channels are constant by construction (flagged share 0). Source: `reports/metrics/p2_outliers_after.json`; figure `reports/figures/p2_outliers_before_after.png` (caption: per-feature flagged % for Z and IQR, P1 raw vs P2 processed, and overall share per method; dotted line = 5%).

| Method (share of all dev images) | P1 train, raw (`p1_outliers.json`) | P2 dev, processed (`p2_outliers_after.json`) |
|---|---|---|
| Z > 3, any feature | 16.12% | 6.84% (268/3920) |
| IQR 1.5×, any feature | 27.42% | 20.74% (813/3920) |
| IsolationForest (0.02) | 2.00% | 2.02% (79/3920) |
| ≥ 1 method | 27.42% | 20.74% (813/3920) |
| **≥ 2 methods** | 16.28% | 6.96% (273/3920) |

| ≥ 2 methods, per class | gl | me | pi | no |
|---|---|---|---|---|
| P1 train | 11.1% | 10.8% | 6.2% | 42.5% |
| P2 dev | 4.7% | 9.7% | 0.3% | 15.6% |

| Feature (P2) | Z % | IQR % | P1 counterpart Z % / IQR % |
|---|---|---|---|
| int_mean | 1.56 | 3.75 | 1.52 / 2.28 (int_mean) |
| int_std | 2.22 | 6.33 | 2.10 / 4.98 (int_std) |
| int_p1 | 1.43 | 5.05 | — (not in P1) |
| int_p99 | 0.38 | 5.71 | — (not in P1) |
| head_area_frac | 1.30 | 5.38 | 0.36 / 0.42 (brain_frac) |
| png_bytes | 0.41 | 1.40 | 0.40 / 1.12 (file_bytes) |
| mask_area_pct | 1.92 | 5.52 | 1.86 / 5.80 (mask_area_pct) |
| width | 0.00 | 0.00 | 0.58 / 17.60 (width) |
| height | 0.00 | 0.00 | 2.68 / 17.60 (height) |
| aspect | 0.00 | 0.00 | 6.72 / 9.66 (aspect) |
| n_channels | 0.00 | 0.00 | — (not in P1) |

**Verdict: `needs_justification`** (threshold 5%, overall ≥ 2-methods share 6.96%). overall >= 2-methods share is 6.96% (>= 5%). Per feature (Z%, IQR%): int_std (2.2, 6.3); int_p99 (0.4, 5.7); mask_area_pct (1.9, 5.5); head_area_frac (1.3, 5.4); int_p1 (1.4, 5.1); int_mean (1.6, 3.8); png_bytes (0.4, 1.4). Per class >= 2-methods %: gl 4.7, me 9.7, pi 0.3, no 15.6. 273 images in total. Reading: the flags are not artifacts of one broken step. Four of the seven varying features are intensity statistics and one is head size; the largest per-feature rate is int_std (IQR 6.3%, Z 2.2%), driven by the no-tumor class (15.6% flagged by >= 2 methods vs 0.3% for pituitary), whose head-area and contrast legitimately vary more (framing of the original scan). The IQR rule on a union of 7 features is the loosest detector (20.7% alone); IsolationForest flags 2.0% by construction (contamination 0.02). Not an apples-to-apples drop: P1 gave 16.3% on train, but 5.8% once its degenerate IQR features (width/height/aspect) are removed; the constant P1 features (size, aspect, channels) are now 0% by construction. Action: none; flagged images are kept (they are real anatomy/framing variation, not corrupt files; the non-MRI and label-conflict images were already excluded in D-019).

### 11.2 Data loaders (run P2-SPL-008; the pre-A12 record P2-SPL-007 is kept in the JSON under `history`)

Code: `src/btmri/data/{datasets,transforms,sampling,smoke,aug_figure}.py`; config `data:` block of `configs/preprocess.yaml` (`image_variant`, class/plane order, augmentation parameters, optional `extra` ops such as Downscale). Datasets accept only dev rows (`PermissionError` otherwise, `final=True` is the L5 gate), return `(tensor, label|mask, basename)` and nothing else.
Augmentation sanity figure: `reports/figures/p2_augmentation_pairs.png` (8 dev tumor images × original + 3 augmentations, mask contour overlaid; numeric alignment check in `tests/test_p2_data.py`).

| Case | batch | x shape | y shape | out shape | peak VRAM (GB) | seconds |
|---|---|---|---|---|---|---|
| classification_efficientnet_b0 | 32 | [32, 3, 256, 256] | [32] | [32, 4] | 1.83 | 3.2 |
| segmentation_unet_resnet34_include_empty | 8 | [8, 3, 256, 256] | [8, 1, 256, 256] | [8, 1, 256, 256] | 0.58 | 0.6 |
| plane_efficientnet_b0 | 32 | [32, 3, 256, 256] | [32] | [32, 3] | 1.83 | 0.5 |

All cases passed: True (bf16 autocast, forward + backward, no optimizer step; max peak VRAM 1.83 GB of 8). Source: `reports/metrics/p2_loader_smoke.json`.

<!-- P2.6 END -->

<!-- P2.6b BEGIN -->

### 11.3 A12 loader additions (runs P2-PRE-007, P2-PRB-008, P2-SPL-008)

**Train transform (order).** (1) geometric on image + mask: HorizontalFlip (p 0.5), Affine (rotate [-15, 15], scale [0.9, 1.1], p 0.5; border 0, mask nearest); (2) record `zero_mask = (image == 0)`; (3) photometric, image only: **Downscale** (scale 0.5–1.0, p 0.4, INTER_AREA down / INTER_LINEAR up; local choice p within 0.3–0.5), RandomBrightnessContrast (0.2, 0.2, p 0.5); (4) **`image[zero_mask] = 0`** (zero preservation: the zeroed background is never lifted to grey or blurred); (5) Normalize (ImageNet) + ToTensor. Val/test: Normalize + ToTensor only (no Downscale). Code: `src/btmri/data/transforms.py` (`TrainTransform`). Figure `reports/figures/p2_augmentation_pairs.png` (caption: 8 dev tumor images × original + 3 augmentations with the new transform; background stays black, mask contour stays on the same tissue).

**Resolution reference (dev only, 3920 rows; `reports/metrics/p2_resolution_reference.json`).** `orig_crop_side_px` = side of the padded square before resizing to 256 (= 256 / scale; `orig_side_bin` = dev-quartile bin; both in `metadata.parquet`).

| class | n | median side (px) | IQR (px) | min | max |
|---|---|---|---|---|---|
| gl | 918 | 443.5 | 411–474 | 231 | 512 |
| me | 1046 | 447 | 401–470 | 153 | 1380 |
| pi | 1154 | 494 | 479–512 | 210 | 1280 |
| no | 802 | 343.5 | 318–434.75 | 179 | 1004 |

No-tumor dev median side = **344 px** (counterfactual target for P3, also in `configs/preprocess.yaml` → `data.resolution_reference`); share of dev tumor images with side ≤ target: 0.044 (n = 3118).

Scale-bin edges (dev quartiles, px): 396, 456, 487. Dev counts per class × bin:

| class | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|
| gl | 146 | 416 | 245 | 111 |
| me | 248 | 381 | 300 | 117 |
| pi | 24 | 110 | 355 | 665 |
| no | 569 | 90 | 62 | 81 |

**Counterfactual (A12 item 3), raw space** (`btmri.data.counterfactual.resolution_counterfactual_from_raw`, P2.6b-fix1; inference only, works for any row, the caller owns the L1/L5 gate). Raw image → stored crop box + pad → shrink the padded square to 344 px (INTER_AREA) → [A2: JPEG q90 round trip] → 256 (pipeline rule) → zeroing d = 10; images whose padded side ≤ target are returned unchanged with `identity=True`. Correction of P2.6b: the processed-space helper (now `transforms.resolution_perturbation_processed`) is an identity for the 344 px target and is only an optional P3 sensitivity extra, not the counterfactual. Figure `reports/figures/p2_resolution_counterfactual_examples.png` (caption: 4 dev tumor images × standard | A1 | A2 | |A1 − standard| × 10; titles give source side and target; illustration only).

**Validity dry run (run P2-PRB-008, dev only, no CNN; `reports/metrics/p2_counterfactual_validity.json`).** Probe (iv) texture features, binary tumor vs no-tumor, fitted on dev folds ≠ k, asked for P(no tumor) on the 3118 dev tumor images of fold k (identity cases, side ≤ target: 137 = 0.044); group bootstrap (split_group, 1000×) 95% CIs. Flip = predicted tumor under standard (P < 0.5) and no tumor under the variant (P ≥ 0.5), share of images predicted tumor under standard.

| model | variant | mean P(no tumor) standard → variant | Δ (95% CI) | flip rate (95% CI) |
|---|---|---|---|---|
| HGB | A1 | 0.181 → 0.220 | +0.039 (+0.026, +0.051) | 0.110 (0.095, 0.126) |
| HGB | A2 | 0.181 → 0.230 | +0.049 (+0.037, +0.061) | 0.115 (0.099, 0.131) |
| LR | A1 | 0.274 → 0.323 | +0.049 (+0.037, +0.062) | 0.154 (0.132, 0.174) |
| LR | A2 | 0.274 → 0.332 | +0.058 (+0.047, +0.070) | 0.131 (0.111, 0.153) |

Per tumor class, HGB, A1, non-identity images (Δ mean P(no tumor), 95% CI): gl +0.027 (+0.007, +0.049); me +0.068 (+0.044, +0.093); pi +0.029 (+0.009, +0.049).
**Verdict: counterfactual moves the fingerprint.** The shift is small in absolute terms (mean P(no tumor) rises by 0.039–0.058, flip rate 0.110–0.154 across the four model × variant rows), so the raw-space counterfactual moves the image-derived fingerprint but does not turn tumor images into no-tumor images for this probe.

Smoke test with the new transform and loader factory (P2-SPL-008): all passed True, max peak VRAM 1.83 GB (table in 11.2; `reports/metrics/p2_loader_smoke.json`). Workers are reseeded per worker (`btmri.utils.seed.seed_worker`, `make_loader`); the old init let all workers draw the same augmentation stream (test `test_workers_draw_different_augmentations_and_runs_repeat`).

<!-- P2.6b END -->

## 12. Conclusions and actions
Every number cites its JSON; figures are in §9–§11 with caption lines. Written in P2.7 (phase-final); the Director's acceptance is not recorded here.

**Conclusions (P2)**
1. **Contamination removed or flagged.** 73 images excluded: 6 label conflicts + 67 confirmed CT (56 train no-tumor = 5.25% of that class, 3 + 5 + 3 others); screen closed after rounds yielding 45, 18, 0 new CT (`p2_ct_candidates.json` → `metrics.closure`, `p2_dedup_actions.json` → `metrics.exclusions`). 38 exact duplicates dropped; 43 images carry `plane_label_noisy` and stay out of plane training (§9.1).
2. **Standardization is lossless for the labels.** 6,000 images, 0 fallbacks, 0 mask pixels lost (`p2_preprocess.json`, §9.2). Background zeroing at d = 10 px zeroes 0 tumor pixels in all roles (`p2_zeroing.json`, §9.2).
3. **Leakage control.** Split groups at NCC 0.93 ∪ tier-2 centered cosine 0.87 (largest 34 of a 97 limit); the internal-test (979) and 5 dev folds (3,920) have no group or grouping edge in common; clean-t1 424 / clean-t2 294 of 990 (`p2_split_groups.json`, `p2_splits.json`, §9.3, §10). The leakage tests in `tests/test_p2_leakage.py` pass.
4. **Source shortcut: removable part removed, residual part measured.** Criterion (ii*) passes: binary 0.529 LR / 0.549 HGB (≤ 0.65), four-class 0.267 / 0.274 (≤ 0.40) (`p2_probe_cv.json` → `criterion_a12`). The resolution fingerprint stays: scale-only probe 0.781 / 0.804 binary and 0.509 / 0.556 four-class (`residual_shortcut`); the thumbnail probe (iii, zeroed images, reported not a criterion) still reaches 0.923 / 0.937 binary and 0.745 / 0.840 four-class (`p2_probe_comparison.json` → `metrics.rows`) because head layout and class composition differ legitimately. Probe features were never computed for the internal-test (§9.4).
5. **Outliers.** 6.96% flagged by ≥ 2 methods, justified (§11.1).
6. **Loaders ready.** Class weights, sampler, empty-mask option, plane exclusion, seeded workers, zero-preserving + resolution-randomizing augmentation; GPU smoke tests pass (§11.2, §11.3).

**Actions for P3 (recommendations; the Director decides)**
- Report the **scale-only probe as a baseline row** next to the CNNs, and run the **resolution counterfactual (A1 + A2)** on internal-test tumor images under `--final` (D-004 A12).
- Build loaders with `make_loader` (seeded workers), the zeroed image variant, class weights from the training fold, plane classifier without `plane_label_noisy`, empty masks for the D-013 option.
- Use a **cluster bootstrap on split groups** for confidence intervals; expect very wide intervals on clean-t1 meningioma (25) and clean-t2 pituitary (20).
- Open items sent to the Director in `docs/phases/PHASE_2_REPORT.md` §10 (wording of the A12 limit, official-audit gap for the four-class HGB, outlier share, FLAIR-like series).

**P7 reproduction (P7-REP-002, open).** `data/processed` rebuilt from raw: 10/11 class-A entries and 13/13 class-B entries byte-identical; `metadata.parquet` has the same values and dtypes but a different column order — `reports/metrics/p7_repro_data.json` → `metrics.processed`.
