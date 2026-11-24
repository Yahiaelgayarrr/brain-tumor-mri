# Data Audit — BRISC 2025

Rubric mapping and rationale: D-003, `docs/06_RUBRIC_MAP.md`. Every finding = number + JSON path + figure path.
Status: skeleton (filled in P1, extended in P2).

## 0. Summary of findings
_TBD (P1 final task): 5–10 bullet findings, each with its number and evidence path._

**Findings so far (the final list is completed in the P1 final task):**
1. **Official train↔test leakage: 56.6% of the official test images (566/1,000) have a near-duplicate in the official train set (meningioma 90.8%, pituitary 73.0%, glioma 27.2%, no-tumor 0%), mostly mirrored copies → D-018 (internal grouped hold-out is the headline test)** — `reports/metrics/p1_dup_threshold_decision.json` `metrics.leakage_at_0.98`; details in §2.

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

- Cropped-image re-run and tier-2 neighbours (P2): _TBD_ — `p2_duplicates_tier2.json`
- Actions taken (P2): _TBD_ — `p2_dedup_actions.json`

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

*Figure `reports/figures/p1_outlier_gallery.png`: 36 numbered tiles #O1–#O36 in sections (a)–(e); **visual verdict pending** (Sub-Director fills `visual_verdict` in `p1_outlier_gallery.json`).*

**Degenerate IQR (P1.5 follow-up).** On TRAIN, Q1 = Q3 for width (Q1 = Q3 = 512), height (Q1 = Q3 = 512), aspect (Q1 = Q3 = 1), mask_n_components (Q1 = Q3 = 1): IQR = 0, so every value ≠ Q1 is flagged and the IQR rule is not informative for these features (it only says "not the usual 512×512 / square / single-component"). Recomputed without them (IQR-any, and ≥ 2 of Z-any / IQR-any / IsolationForest), % of split (n flagged), per class %:

| Rule | split | all | gl | me | pi | no |
|---|---|---|---|---|---|---|
| IQR-any (no degenerate features) | train | 9.6 (481) | 7.8 | 13.2 | 1.9 | 17.6 |
| IQR-any (no degenerate features) | test | 15.7 (157) | 9.8 | 35.0 | 1.3 | 15.0 |
| ≥ 2 methods (IQR without degenerate features) | train | 5.8 (289) | 3.6 | 7.6 | 0.8 | 12.7 |
| ≥ 2 methods (IQR without degenerate features) | test | 12.1 (121) | 4.3 | 28.8 | 0.0 | 15.7 |

Source: `p1_outliers.json` → `metrics.degenerate_iqr_features`, `metrics.overall_flags_excluding_degenerate_iqr`. The earlier IQR-any and ≥ 1-method rates above are the uncorrected values (kept for traceability); use these corrected rates when quoting how many images are "outliers".

**Why does IsolationForest flag more test meningioma?** `metrics.iforest_test_me_check`: IsolationForest flags 0 of the 512x512 test and 0 of the 512x512 train meningioma images; every flagged meningioma is a non-512x512 image, and non-512x512 images are 38.6% of test meningioma but 9.6% of train meningioma (flag rate among them is similar in both splits), so the higher test flag rate follows from the size mix, not from having a train look-alike. Counts (flagged / n): test non-512 with train match 48/98, without 7/20; train non-512 62/128.

Recommended P2 actions (no deletion): `p1_outliers.json` → `metrics.recommended_p2_actions` — size/mode/JPEG outliers are handled by D-004 standardization and re-measured in P2; content outliers listed for review after the gallery verdict; extreme mask areas kept.

After preprocessing (P2): _TBD_ — `p2_outliers_after.json`, `p2_outliers_before_after.png`.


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
- SMOTE/ADASYN on probe features (tabular, inside training folds): _TBD (P1.6)_ — `p1_probe_smote.json`, `p1_probe_smote_before_after.png`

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
