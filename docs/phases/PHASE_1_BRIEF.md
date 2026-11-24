# Phase 1 Brief: Data acquisition and audit

**Deadline:** 2026-11-25 12:00 (Cairo) · **Sub-Director:** Opus 5.5, high effort · **Decisions:** D-001, D-003, D-005, D-008, D-012, D-017

## Objective
Download BRISC 2025, verify it, build one metadata row per image, and produce evidence for rubric steps 1–6.
Run a duplicate/near-duplicate audit and a source-shortcut probe. All of it goes into `docs/04_DATA_AUDIT.md`
with figures and JSON.

## Why it matters
- **For the project:** every later number depends on knowing what is in the data. That means duplicates that can
  inflate scores, shortcuts the model could exploit, and broken files or masks. P2's preprocessing and splits are
  designed from these findings.
- **For the defense:** this phase produces most of the course-rubric evidence (steps 1–6). It also produces the
  project's distinctive finding: how leaky and how shortcut-prone BRISC really is.

## Inputs
- P0 repository (tag `p0`), `CLAUDE.md`, `docs/02_DECISIONS.md`, `docs/06_RUBRIC_MAP.md`, `docs/04_DATA_AUDIT.md` skeleton.
- Kaggle dataset `briscdataset/brisc2025` (Kaggle API, token installed by the user).
- Expected counts (D-001): train gl 1,147 / me 1,329 / pi 1,457 / nt 1,067; test 254 / 306 / 300 / 140.
  Planes train ax 1,550 / co 1,660 / sa 1,790; test 387 / 316 / 297. Segmentation task: 4,793 tumor images with masks.

## In scope
1. Download into `data/raw/brisc2025/`. Record the Kaggle dataset version. Verify against the release manifest
   (sha256, dimensions) when present; otherwise compute sha256 and save our own manifest.
2. Link the classification-task and segmentation-task images (byte-identical? pixel-identical?). Confirm masks
   exist only for tumor images.
3. Metadata table `data/processed/metadata.parquet`, one row per classification image. Columns at least:
   - identity: path, basename, split, folder label, filename class code, plane code, index, sha256;
   - file properties: width, height, aspect, PIL mode, channel count, identical-RGB-channels flag, file size,
     JPEG quantization-table summary;
   - intensity: mean, std, min, max, p1, p99, fraction of near-black pixels, quick brain-area fraction;
   - mask: has_mask, mask area (pixels and % of image), number of components, unique values, size-matches-image
     flag, normalized centroid (x, y).
4. Rubric steps 1–6 exactly as listed in `docs/06_RUBRIC_MAP.md` (file names are binding), including:
   - the labelled imputation demonstration (D-003);
   - Z-score / IQR / Isolation Forest outlier analysis with a visual gallery;
   - ≥ 7 visualizations;
   - class, plane and pixel balance.
5. **Duplicate audit (D-005, tier 1):**
   - sha256 exact duplicates;
   - NCC on 64×64 grayscale (INTER_AREA), mean-centred, L2-normalized, maximum over the 8 dihedral transforms,
     self-pairs excluded, computed on GPU in chunks;
   - keep all pairs ≥ 0.90; threshold sweep {0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.995};
   - for each threshold: pair counts within train, within test and train↔test, plus % of test images with ≥ 1 train
     match and % of train images in a non-singleton cluster;
   - histogram of each image's nearest-neighbour NCC;
   - boundary review grid of ≥ 20 pairs between 0.96 and 0.99, with scores and the transform shown;
   - chosen threshold, then union-find clusters → `dup_cluster_t1` column;
   - causes: transform type, classes and planes involved, cross-class pairs (a label-conflict signal).
6. **Shortcut probes (raw images):**
   - (a) file-metadata features only (width, height, aspect, mode, channels, file size, JPEG quantization summary);
   - (b) (a) plus global intensity summaries;
   - (c) 8×8 grayscale thumbnails;
   - tasks: binary tumor/no-tumor and 4-class; models: logistic regression and HistGradientBoosting inside
     scikit-learn Pipelines;
   - evaluation: grouped 5-fold CV inside train (groups = `dup_cluster_t1`, exception E1) **and** one fit-on-train /
     score-on-official-test audit run per probe, logged in the test-set log with reason "shortcut audit";
   - SMOTE / ADASYN / class_weight / none comparison on the binary metadata probe, inside training folds only,
     with the before/after class-count plot.
7. Filled `docs/04_DATA_AUDIT.md` §0–8, updated `06_RUBRIC_MAP.md` statuses, `PHASE_1_LOG.md`, `PHASE_1_REPORT.md`,
   DEFENSE.md P1 entries, GLOSSARY terms.

## Out of scope
- Cropping, resizing or any modification of images (P2).
- Final folds (`folds.csv`) and clean-test lists (P2).
- Tier-2 embedding neighbours (P2).
- Removing any image. P1 only **recommends** actions, with evidence.
- Model training beyond the shortcut probes.
- External datasets (P8).

## Exceptions to CLAUDE.md for this phase
- **E1:** shortcut probes may use an in-script StratifiedGroupKFold(5, seed 42) on train, grouped by `dup_cluster_t1`,
  because `folds.csv` does not exist yet. P2 re-runs the probes on the official folds.
- **E2:** the official-test probe runs are diagnostic audits, not model selection. They are allowed once per probe
  configuration and must be logged in the test-set evaluation log.

## Required outputs
- **Data:** `data/raw/brisc2025/` (+ manifest), `data/processed/metadata.parquet`, `data/processed/dup_pairs_t1.parquet` (pairs ≥ 0.90).
- **Code:** `src/btmri/data/` (indexing, metadata), `src/btmri/audit/` (checks, duplicates, outliers, imputation demo,
  probes, plots), `configs/audit.yaml`, tests for the NCC function (flip/rotation of an image scores ≈ 1.0; two
  different images score < 0.9), union-find, label parsing.
- **Metrics JSON and figures:** every P1 path listed in `docs/06_RUBRIC_MAP.md` steps 1–6 plus `p1_probe_*.json`.
- **Docs:** as in scope item 7.

## Methods and constraints (allowed ranges the Sub-Director may choose within)
| Item | Allowed |
|---|---|
| NCC threshold | 0.97–0.99, chosen from sweep + visual review (default 0.98) |
| Brain-area quick estimate | Otsu or fixed threshold 10–45, largest component |
| Outlier methods | Z > 3, 1.5 × IQR, IsolationForest (contamination "auto" or 0.01–0.05, seed 42; fit on train, apply to test, report both) |
| Imputation demo | MCAR 5–20% (default 10%), mean / median / KNN (k 3–10), ≥ 3 seeds, normalized RMSE |
| Probe models | LogisticRegression (standardized), HistGradientBoostingClassifier; class_weight balanced where noted |
| Plot style | seaborn/matplotlib, colour-blind-safe, ≥ 150 dpi |
| Sample grids | ≥ 3 images per class × plane |
Anything else, including removing images, changing a decision, or a count mismatch, goes back to the Director.

## Acceptance criteria
- [ ] Download verified: file counts per split × class × plane equal the paper, or every difference is listed;
      sha256 manifest saved; Kaggle version recorded.
- [ ] Classification ↔ segmentation mapping: counts of identical / differing / unmatched images reported;
      masks only on tumor images (or exceptions listed).
- [ ] `metadata.parquet` has 6,000 rows and all listed columns; `p1_metadata_describe.json` and `p1_type_checks.json` exist.
- [ ] Rubric steps 1–6: every P1 file in `06_RUBRIC_MAP.md` exists; ≥ 7 figures with title, labels and legend;
      statuses updated to Done.
- [ ] Duplicate audit: exact and near counts within train, within test and train↔test (n and %); sweep figure;
      boundary grid reviewed (Sub-Director records the visual verdict); threshold chosen within range with reasons;
      cluster IDs saved; causes JSON.
- [ ] NCC unit tests pass (transformed copy ≥ 0.999; unrelated images < 0.9).
- [ ] Shortcut probes: balanced accuracy for all 3 feature sets × 2 tasks under grouped CV and official test, with
      chance levels; logged in `03_EXPERIMENTS.md` (P1 section and test-set log).
- [ ] SMOTE/ADASYN demo inside training folds only, with before/after figure.
- [ ] Missing-value categories and outlier rates reported, with **recommended** P2 actions (nothing deleted).
- [ ] `04_DATA_AUDIT.md` §0–8 filled: every number cites its JSON path.
- [ ] `PHASE_1_REPORT.md`, DEFENSE.md P1 (concepts + 8–12 Q&As) and GLOSSARY additions written; all commits made and pushed; `pytest` green.

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| Kaggle download fails (token, network) | Stop and ask the user; never handle the token contents |
| Dataset version differs from the paper | Record the version; report differences; escalate if counts differ by > 1% |
| NCC memory or time | GPU, float16 matmul in chunks of ≤ 1,024 rows; 6,000 × 4,096 × 8 transforms is small |
| Left-right symmetric brains inflate flip matches | Self-pairs excluded; boundary visual review |
| Threshold has no clear elbow | Use 0.98 (published default); report sensitivity at 0.97 and 0.99 |
| Probe looks "too good" (≥ 0.9 binary) | Expected for this data family: report it; it motivates P2 standardization. Not a pipeline failure |
| Phase overrun | First drop probe variant (b) and imputation seeds beyond 3; never drop the duplicate audit or the official-test probe runs |

## Questions this phase must answer
1. Do the files match the paper's counts, and are the segmentation images the same files as the classification images?
2. Are image sizes, aspect ratios, colour modes and JPEG properties uniform, or do they differ by class (shortcut risk)?
3. How many exact and near-duplicates exist within train, within test and across train↔test, at the chosen threshold?
   Which classes and transforms are involved?
4. How strongly do non-anatomical features predict the label in BRISC (binary and 4-class), compared with the
   published 0.959 / 0.652 on Nickparvar?
5. Are there unreadable files, empty, missing, non-binary or misaligned masks, or label conflicts? How many (%)?
6. How small are tumors (pixel fraction) and how varied are mask areas per class?
7. What exactly should P2 do (crop parameters, removals, special cases)?

## Sub-Director model and effort
**Opus 5.5, high effort.** The duplicate audit and probes decide the leakage protocol for the whole project. Errors
here would propagate silently into every later number, and the volume of rubric evidence needs careful checking.

## Builder effort guidance
| Task | Effort |
|---|---|
| Download + verify + mapping | medium |
| Metadata table + type checks + step 1 figures | medium |
| Missing + outliers + imputation demo | medium |
| Duplicate audit (NCC, sweep, clusters) | **high** |
| Visualizations + imbalance | medium |
| Shortcut probes + SMOTE demo | **high** |
| Phase-final docs | medium |
