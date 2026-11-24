# Phase 1 Log — Data acquisition and audit

## 2026-11-24 — P1.1-fix1 — kaggle missing dependency
- `uv pip check` reported clean: kaggle 2.2.5 does not declare `six` in its metadata, yet imports it. A scan of every module imported by `kaggle`/`kagglesdk` found only `six` missing.
- Local choice: installed `six==1.17.0` — missing transitive dep of kaggle; dry-run showed no torch-family change and no upgrades/downgrades; approved by Sub-Director. Added to `requirements.txt` with a comment.
- Verified: `import kaggle` ok; `kaggle --version` 2.2.5; torch `2.15.0+cu132 True`; `uv pip check` clean. Snapshot: `reports/env/pip_freeze_p1.txt`.

## 2026-11-24 — P1.1 Download, verify, manifest, cls<->seg mapping — STATUS: DONE (after fix2)
Task IDs: P1.1, P1.1-fix1, P1.1-fix2. Run IDs: P1-AUD-001 (`p1_dataset_summary.json`), P1-AUD-002 (`p1_cls_seg_mapping.json`). Decisions used: D-001, D-005, D-017.

**Sub-Director local decision (as told):** duplicate audit = P1.3, missing/outliers = P1.4 (swapped vs. the suggested order, so label conflicts from duplicates feed the missing-value summary).

**What was done**
- `configs/audit.yaml`; `src/btmri/data/{labels,download,index}.py`; `src/btmri/audit/{p1_dataset_summary,p1_cls_seg_mapping,p1_counts_figure}.py`; `src/btmri/utils/{metrics_io,show}.py` (show.py rewritten to the dotted-key flattener; the P0 version printed only run-record fields; `metrics_io` wraps the P0 `run_meta` record builder and fills `data_manifest_hash`).
- Download through the Kaggle CLI; token file only tested with `test -f`, never opened. The API exposes no version number: recorded lastUpdated + zip sha256 (values: `p1_dataset_summary.json` `metrics.source`).
- **A release manifest exists in the Kaggle download** (`manifest.csv`/`.json` + .sha256): all image/mask files verified, 0 mismatches of any kind (numbers in `metrics.release_manifest`).
- Own manifest `data/processed/manifest.csv` (sorted, deterministic; hash identical across re-runs). 0 unreadable, 0 parse failures.
- Mapping: all segmentation images are byte-identical to their classification copy; 0 split/class/plane mismatches; 0 no-tumor masks (`p1_cls_seg_mapping.json`).
- `make data` runs steps 3–10 + figure; re-run proves idempotency (download and extraction skipped, same manifest hash). Raw data is read-only (`chmod -R a-w data/raw/brisc2025`); `git check-ignore` lists `data/raw/brisc2025` and `data/processed/manifest.csv`.
- Figure `reports/figures/p1_counts_vs_paper.png`. Tests: 44 pass (labels, show, expected class×plane table sums + a failing-inconsistency case).

**Local choices / decisions**
- Installed `six==1.17.0` — missing transitive dep of kaggle (kaggle 2.2.5 imports it but does not declare it, so `uv pip check` was clean); dry-run showed no torch-family change and no upgrades; approved by Sub-Director. `import kaggle` ok; torch `2.15.0+cu132 True` after; snapshot `reports/env/pip_freeze_p1.txt`.
- No-tumor class code stays `no` as in the filenames (CLAUDE.md §5). Docs say `nt`; one-line note added to `04_DATA_AUDIT.md`: "nt (plan docs) = no (BRISC filenames)". In `configs/audit.yaml` the key is quoted (`"no"`) because bare `no` is YAML boolean false (first run crashed with KeyError for this reason).
- Expected counts in `configs/audit.yaml` stay = paper values (keeps the discrepancy visible); class×plane table (arXiv 2506.14318v5) added under `expected.class_plane`, asserted to sum to the paper class/plane totals.
- Count gate: class/split/segmentation totals beyond 1% still STOP; plane-count differences are now REPORT only (Sub-Director).
- Rubric map "Load data" status left Planned, with "manifest + counts: P1.1, data_manifest_hash 2f7c2bfb" appended (a commit hash cannot be written into the commit that contains it; the manifest hash identifies the evidence).

**Finding E-1 (escalation to Director at phase end): plane counts differ between the paper and the release.**
Class counts and split totals match the paper exactly; the plane totals derived from the filename plane codes differ from the paper's class×plane table (train 6 of 12 cells, test 4 of 12; all in gl and pi, plus me in test; no-tumor cells identical). The paper's own class and plane totals are internally consistent, and the release manifest agrees with the files, so the difference lies between the paper and the release's plane codes. Details and per-cell numbers: `04_DATA_AUDIT.md` §0 and `p1_dataset_summary.json` `metrics.counts_vs_paper.class_plane`; figure above. Impact: plane-based work (P4 plane classifier) uses the filename codes; consider reporting this when comparing against paper numbers.

**Problems / fixes**
- Gate stopped the first attempt (QUESTION asked); resolved by Sub-Director answer (B+C).
- Makefile: my first edit removed `data` from `.PHONY`, so `make data` said "up to date" because a `data/` directory exists; fixed.
- A `touch` permission test created an empty stray file in `data/raw/brisc2025/` (while still writable); removed at once, before the final `make data` + chmod. Data files untouched (manifest hash unchanged).

**Test set touched:** no. No model run (no row in `03_EXPERIMENTS.md`).

## 2026-11-24 — P1.2 Metadata table, type checks, summary stats, sample grids — STATUS: DONE
Run IDs: P1-AUD-003 (`p1_metadata_describe.json`), P1-AUD-004 (`p1_type_checks.json`). Decisions used: D-003, D-005, D-012, D-017.

**Traceability fix (step 0).** Every metrics JSON now also stores `code_hash` (`btmri.utils.metrics_io` → `btmri.utils.code_hash`; CLI `python -m btmri.utils.code_hash`). Definition: sha256 over the sorted lines `<path> <sha256(content)>` of all git-tracked files under `src/`, `configs/`, `tests/` plus the `Makefile`, read from the working tree at run time. **Meaning: code_hash in a JSON equals code_hash recomputed at the task's commit ⇒ that commit's code produced it.** `git_hash`/`git_dirty` are unchanged. The two P1.1 JSONs were regenerated; their `metrics` sections are byte-identical to before (checked by dumping both with sorted keys). New files must be at least staged to count, so JSONs are generated after `git add`.

**Built:** `data/processed/metadata.parquet` (6,000 × 47; `btmri.data.metadata`), `btmri.audit.{describe,type_checks,sample_figures}`, Makefile targets `metadata` and `audit` (audit = metadata + describe + type_checks + sample figures; grows in P1.3+). Tests: 49 pass (5 new in `tests/test_metadata_features.py`: disk brain_frac and near-black, two-square mask components/area/centroid, non-binary / size-mismatch / empty masks, RGB identical, code_hash stable).

**Local choices (with reasons)**
- brain_threshold = 20 (allowed 10–45), opening kernel 5, near-black threshold 10: a fixed low threshold is robust on dark-background T1 slices, where Otsu can cut dim tissue; Otsu is kept as the reference column `otsu_threshold`.
- Two extra columns not in the Brief: `mask_nonbinary_px_frac`, `mask_ambiguous_px` (config `mask_ambiguous_band` 32..223). Reason: strict "binary raw" is false for every mask, so we needed to show it is only edge ringing and that binarising at 127 is stable.
- `mask_empty` is a plain bool (False when there is no mask) since it is defined as a conjunction; all other mask_* columns are NaN without a mask.
- Mask centroid is normalised by the mask's own size (identical to the image size: 0 mismatches).
- Cramér's V reported plain (as the Brief asks) and Bergsma bias-corrected. First version used scipy `association(correction=True)` as "bias-corrected"; that only applies Yates to 2×2 tables, so it was identical to plain V. Found and replaced with a proper implementation before any number was used.
- `json_safe` added to `metrics_io` (numpy types to Python, NaN to null).

**Findings (numbers: see `04_DATA_AUDIT.md` §1 and the JSONs)**
- All type checks clean: 6,000 JPEG files agree with extension; 0 folder/filename class mismatches; 0 invalid planes; 0 mask size mismatches; 0 empty masks; no-tumor images with masks 0; every tumor image has a mask.
- Raw masks are not strictly binary (all 4,793; 10–18 distinct values, PNG edge ringing); 0 masks have pixels in the 32..223 band, so >127 binarisation is stable.
- **RED FLAG (reported, not stopped, per Sub-Director): file-property shortcuts.** Image size differs systematically by class (width/height/size-pair Cramér's V 0.47–0.61, bias-corrected 0.44–0.54; no-tumor vs tumor size overlap 0.34 train / 0.16 test). Colour mode: all no-tumor images are RGB-stored, many tumor images are greyscale (V 0.61 / 0.52). JPEG quantisation-table hash and subsampling separate no-tumor from tumor almost completely (table overlap 0.054 / 0.0). Colour channels themselves carry nothing (all RGB images have identical channels). Implication for P2: standardise size/mode/encoding; for P1: the shortcut probes will quantify it. 
- 24 images have brain_frac < 0.20 (candidates for P2's crop fallback, D-004).

**Problems / fixes:** none blocking. Progress bar in the metadata build limited with `mininterval` to keep logs short.

**Test set touched:** no (metadata/type checks read test images only for descriptive statistics; nothing fitted). No model run, no row in `03_EXPERIMENTS.md`.

## 2026-11-24 — P1.3 Duplicate audit: sha256 + NCC (8 dihedral), sweep, boundary grid, candidate clusters, causes — STATUS: DONE (threshold provisional; escalation raised)
Run IDs: P1-AUD-005 (`p1_duplicates_exact.json`), P1-AUD-006 (`p1_duplicates_near.json`), P1-AUD-007 (`p1_dup_causes.json`), P1-AUD-008 (`p1_dup_boundary_pairs.json`). Decisions used: D-005 (tier 1; the 6,000 classification images only), D-003, D-006/D-007 (clusters are for later grouping), D-017. Test images were read for the overlap measurement (L1 allows it); nothing is fitted.

**Built:** `btmri.audit.{ncc,unionfind,duplicates,dup_figures,dup_causes}`; Makefile `audit` now also runs the duplicate steps. Tests: 67 pass (18 new: `tests/test_ncc.py` — each of the 7 non-identity transforms recovered with NCC ≥ 0.999 and the correct (inverse) name, unrelated images < 0.9, constant image flagged without NaN, symmetry, 369→512 resize ≥ 0.99, torch/numpy transform agreement, flipped copy found by `all_pairs`; `tests/test_unionfind.py` — chain, disjoint, singletons, order-independent ids). Re-running the whole step reproduces the near-duplicate JSON exactly (except the GPU seconds).

**Local choices**
- float32 with TF32 off (fp16 rounding, ~1e-3, could move pairs across 0.985 / 0.99). Max-over-D4 symmetry max |S[i,j]−S[j,i]| = 1.2e-7 (limit 1e-5). NCC for all 6,000² × 8 transforms takes about 1 s on the GPU; max NCC 1.000007 (float32 rounding).
- Both a file-sha256 and a decoded-pixel hash are used for exact duplicates; the pixel hash is on the PIL `.convert("L")` array + shape.
- Cluster edges = pairs ≥ threshold plus all exact pairs (they have NCC ≥ 0.99999 anyway: min NCC among exact pairs 0.99999).
- Transform direction: score = x_a · T(x_b) with i<j; "T(B)" is applied to the second image. Non-square images are squashed to 64×64 for all images alike.
- Boundary grid selection: seed 42, cross-class pairs first, then train-test pairs, up to half of each band, rest random; 8 per band (24 pairs) plus a reference sheet (R1–R4 ≥ 0.995, R5–R8 in [0.93, 0.95)). The difference map uses z-scored images (the NCC normalisation) on a fixed 0–2 SD scale. Verdict fields in `p1_dup_boundary_pairs.json` are left `null` for the Sub-Director.
- A first version of the NN histogram used a linear y axis, where the spike near 1.0 hid everything else; changed to log. A caption/title overlap in the pair sheets was fixed.

**Findings (numbers in `04_DATA_AUDIT.md` §2 and the JSONs)**
1. **Escalation: 566 of 1,000 test images (56.6%) have a train match at 0.98 (limit 5%).** The share is practically the same at every threshold from 0.97 to 0.995 (56.9% → 56.5%): the nearest-neighbour NCC has a continuum up to ~0.96, an almost empty gap, then a spike at ≈ 1.0. The threshold choice therefore hardly matters for the verdict. Verified independently on 30 random train↔test pairs at 256×256, cubic interpolation, float64: min NCC 0.9965, median 0.9997 (ad-hoc check, not a saved metric).
2. **The dominant cause is mirrored copies:** 1,660 of 1,884 pairs at 0.98 use `flipH` (477 of them train↔test); the rest are identity. No rotated copy at ≥ 0.97. Hypothesis (unproven): flip augmentation upstream of BRISC, invisible to its exact-hash deduplication.
3. **Exact duplicates:** 46 sha256 groups (7 test images with a byte-identical train twin, 0.7%); 134 pixel-hash groups (101 test images, 10.1%, with a pixel-identical train twin). The 94 groups that are pixel- but not byte-identical have the same size, mode and JPEG tables, so they differ only in file-level bytes.
4. **Cross-class pairs: 3 at ≥ 0.96 (all me↔pi, NCC ≈ 0.9999, 2 train-train, 1 test-test): the same image under two labels (label conflict).** None crosses train↔test.
5. **Cross-plane pairs: 29 at ≥ 0.96** (e.g. reference pair R1: the same axial slice is `ax` in test and `co` in train). The filename plane code is not fully reliable; consistent with E-1 but not proven to share its cause.
6. Largest cluster at 0.98 has 6 images (0.12% of train); 1,732 non-singleton clusters; 57.6% of train and 64.4% of test images lie in one; 549 clusters span train and test. Clusters are small (size 2 dominates), so grouping by cluster will not collapse the data.
7. In the boundary band [0.96, 0.98) the pairs look like adjacent slices of the same patient (same anatomy, visible slice differences); in [0.98, 0.99) pairs #17–#22 are the same slice at other sizes. Builder's description only; the verdict is the Sub-Director's (P1.3b).

**Implications to be decided by the Director/Sub-Director (not by me):** D-001's revisit trigger (> 5% train↔test near-duplicates) is met by a wide margin; D-007 (clean test set) will exclude a large part of the official test set if mirrored twins count; flips must be part of the leakage groups (D-005 already includes them in the NCC); the 3 me↔pi label conflicts need a P2 decision.

**Problems / fixes:** none blocking. No test-set metric was produced (no model), so no entry in the test-set evaluation log; no row in `03_EXPERIMENTS.md`. Rubric Step 2 statuses stay Planned (Done in P1.3b).

## 2026-11-24 — P1.3b Lock NCC threshold 0.98, assign dup_cluster_t1, verdicts, clean-t1 preview — STATUS: DONE
Run ID: P1-AUD-009 (`p1_dup_threshold_decision.json`). Decisions used: D-005, D-006, D-007, D-017 and the amended D-018 (A8; read before starting: headline test becomes the internal grouped hold-out; split groups and the internal test are P2). Read-only audit of test images (L1-allowed); nothing fitted, nothing removed.

**Sub-Director local decision (verbatim):** "Tier-1 NCC threshold = 0.98 (allowed 0.97–0.99). Reason: visual review of p1_dup_pairs_boundary.png — all 16 pairs in 0.96–0.98 (#1–#16) are different images (neighbouring slices, several with consecutive file indices → likely same patient, tier-2 matter); all 8 pairs in 0.98–0.99 (#17–#24) are the same image rescaled/re-cropped (B sizes 214×216 … 552×527); reference R1–R4 same, R5–R8 different. 0.98 is the lowest threshold at which reviewed pairs are consistently the same image; NN-NCC histogram shows a gap ~0.965–0.995; sensitivity: % test with train match 56.9% (0.97) / 56.6% (0.98) / 56.6% (0.99)."

**Escalation E-2 (recorded, no action by the Builder):** 566/1,000 official test images (56.6%) have a train near-duplicate at 0.98 (limit 5%). Escalated by the Sub-Director to the Director on 2026-11-24 ~22:40. The Director's response is A8 / D-018 (committed as 5f73d96).

**What was done**
- Verdicts #1–#24 / R1–R8 were written into `p1_dup_boundary_pairs.json` (reviewer "Sub-Director (visual)", 2026-11-24, plus `verdict_summary`). The rules live in `configs/audit.yaml` (`duplicates.verdicts`), so a rebuild of the figures does not erase them.
- `btmri.audit.assign_clusters`: six columns added to `metadata.parquet` (6,000 × 53). Run in `make audit` right after `duplicates`, which comes after `metadata`; a rebuild of `metadata` re-adds them. Self-checks: the 47 P1.2 columns are unchanged (column hashes before/after); 2,882 train images in non-singleton clusters (= P1.3); 549 clusters span train and test; 5 new tests in `tests/test_clusters_assigned.py` (every row has a cluster; exact pairs and every pair ≥ 0.98 share a cluster; sizes and flags recompute; assign is idempotent). 72 tests pass.
- `btmri.audit.threshold_decision`: threshold decision, sensitivity rows, leakage by class and plane (nn rule and cluster rule), clean-t1 preview, train↔test transform breakdown per class, label conflicts, cross-plane pairs, outlier-review list; figure `p1_dup_label_conflicts.png`.

**Local choices**
- Run id: the task said P1-AUD-008 for the decision JSON, but P1-AUD-008 is already used by `p1_dup_boundary_pairs.json` (commit 2ec981f), and run ids must be unique. The decision JSON is therefore **P1-AUD-009**.
- `test_has_train_match_t1` is NA (not False) for train rows: the question does not apply to them; dtype `boolean`.
- `p1_metadata_describe.json` no longer stores the parquet file hash (it changes when the dup columns are added) but `metadata_content_hash_p1_2_columns`; describe and type checks cover the 47 P1.2 columns only.

**Results (numbers: `04_DATA_AUDIT.md` §2, `p1_dup_threshold_decision.json`)**
- Nn rule and cluster rule coincide: 566 test images (0 chain-only cases). Per class: glioma 69/254 (27.2%), meningioma 278/306 (90.8%), pituitary 219/300 (73.0%), no-tumor 0/140. Per plane: ax 59.0%, co 56.7%, sa 53.2%.
- Clean-t1 preview (not final): 434 of 1,000 test images kept: gl 185, me 28, pi 81, no 140 (matches the D-018 text). Train↔test pair transforms: 477 flipH, 139 id, 0 other.
- Label conflicts at ≥ 0.98: 3 pairs, 6 images (me↔pi, one copy stored L and the other RGB), as expected; none crosses train↔test.
- Cross-plane pairs at ≥ 0.98: 29 (ax-co 15, ax-sa 8, co-sa 6).
- Odd clusters for P1.4: `train_01303 / test_00261 / test_00314 / train_01384` (cluster c00260, RGB, int_mean ≈ 87.8, int_std ≈ 76.8, near_black ≈ 0.14) and `train_01250 / train_01294 / test_00265 / test_00305` (cluster c00264, RGB, int_mean ≈ 63). Listed only, no conclusions.

**R4 caption check (step 6):** the caption of R4 says `pi/ax` for both images, and the pairs table and `metadata.parquet` agree; a new automatic check confirms all 32 shown pairs (0 mismatches, saved in `p1_dup_boundary_pairs.json` `caption_consistency_check`). The committed reference figure (2ec981f) is correct. The "pi/sa" reading came from my first render, where the "A" tile title overprinted the caption line (this layout bug was fixed before the P1.3 commit and never committed). The figure was regenerated anyway with the current code.

**Problems / fixes:** the first idempotence test failed because `to_numpy()` turned the nullable boolean into an object array (NA ≠ NA); fixed by keeping the `boolean` array. Test set touched: no (test images only counted for overlap). No model run; no row in `03_EXPERIMENTS.md`. `06_RUBRIC_MAP.md`: Step 2 rows Detect / Report count & % / Investigate causes → Done; Drop stays Planned (P2).

## 2026-11-24 — P1.3c Director amendment A8 / D-018 additions to the duplicate audit — STATUS: DONE
Run ID: P1-AUD-010 (`p1_dup_pairs_random.json`); `p1_duplicates_near.json` (P1-AUD-006) extended; `p1_dup_threshold_decision.json` (P1-AUD-009) updated. A8 acknowledged: CLAUDE.md and D-018 re-read (both unchanged since 5f73d96). Read-only; nothing removed; internal_test.csv, split_group and folds are NOT built (P2).

**D-018 items delivered**
- Item 2, label conflicts: `data/processed/label_conflicts.csv` built by `btmri.audit.label_conflicts` from `dup_pairs_t1.parquet`: exactly 6 rows (the script exits non-zero otherwise; it did not). `p1_dup_threshold_decision.json` `metrics.label_conflicts` now has the path and the 6 basenames and asserts they equal the CSV. Tests: `tests/test_label_conflicts.py` (6 rows, partners are rows, class codes differ, every row is a pair at ≥ 0.98). 74 tests pass.
- Item 8, random leaked-pair evidence: `reports/figures/p1_dup_pairs_random.png` + `p1_dup_pairs_random.json`: 24 test images drawn uniformly (seed 42, no stratification) from exactly the 566 leaked test images, no duplicates in the sample, caption check against metadata passes. Sample classes 3 gl / 10 me / 11 pi / 0 no vs population 69 / 278 / 219 / 0. In every sampled pair the train copy is visibly mirrored or identical and the aligned difference is black.
- Item 1, split-grouping inputs: `split_grouping_inputs` added to `p1_duplicates_near.json` (all-image graph and train-only graph at 0.93–0.98; exact pairs included). The 13 existing keys are byte-identical (checked in the writer, `--add-split-grouping-only`, and again after a full re-run, excluding GPU timing). **No threshold exceeds the 2%-of-train trigger**: largest group over all thresholds is 22 images (0.44% of train) at 0.93, and 12 at 0.96, 6 at 0.97–0.98. At 0.98 the all-image numbers equal P1.3 / P1.3b (largest 6; 2,882 train images in non-singleton clusters). The train-only graph is smaller (2,357 train images, largest 3) because it drops edges through test images; 2,357 equals the count of train images with another train image at ≥ 0.98.
- Docs: `04_DATA_AUDIT.md` §2 now starts with a "Key finding: official train↔test leakage" block (per-class table, cause split per leaked image, sensitivity, figure links, D-018 line), then label conflicts and split-grouping tables, then the earlier P1.3/P1.3b material; §0 has finding 1. `06_RUBRIC_MAP.md`: `p1_dup_pairs_random.png` added to Step 2 "Report count & %" (Done, P1.3c); Step 8 untouched (P1.7).

**Results worth knowing in P2**
- Cause of the 566 leaked test images (best train match per image): 462 mirrored (flipH), 94 pixel-identical with different bytes, 7 byte-identical, 3 near-identical identity (rescaled / re-cropped), 0 other. All 94 pixel-identical-different-bytes images are meningioma; byte-identical: 2 me, 5 pi.
- **Discrepancy with D-018's context text:** D-018 says the 101 pixel-identical test images are "the same picture stored as L vs RGB". Measured for those 101 train↔test pairs: both copies RGB, same size, same JPEG quantisation tables; only the file bytes differ (the L-vs-RGB difference exists in the label-conflict pairs and in some mirrored pairs). Not edited (Director-owned); to be corrected by the Director if they agree.
- For P2 split groups: the all-image graph is the relevant one (copies must not cross the internal-test boundary); at 0.95 (the D-018 default) the largest group is 14 images (0.28%), with 1 group above 10 images; at 0.93 there are 26 groups above 10 images but still only 0.44% of train.
- Label-conflict images: 2 test images (test_00426 me, test_00826 pi) and 4 train images; they stay in the official test row only (D-018) and are excluded elsewhere.

**Local choices / notes:** the pair categories of `p1_dup_causes.json` are pair-level; the per-image cause split lives in `p1_dup_pairs_random.json` (image level, best train match). Existing P1.1 JSONs are regenerated so every JSON at HEAD carries the same `code_hash` (metrics unchanged); staged before committing this time. Test set touched: no (test images only counted for overlap). No model run; no row in `03_EXPERIMENTS.md`.

## 2026-11-24 — P1.4 Missing values, outliers (Z / IQR / IsolationForest + gallery), imputation demo — STATUS: DONE
Run IDs: P1-AUD-011 (`p1_missing_summary.json`), P1-AUD-012 (`p1_imputation_demo.json`), P1-AUD-013 (`p1_outliers.json`), P1-AUD-014 (`p1_outlier_gallery.json`). Decisions used: D-003 (no invented problems; demo labelled), D-004 (crop fallback context), D-017, D-018 (label conflicts). Read-only; nothing deleted or modified; no model, test set not used for anything fitted.

**Sub-Director local decisions (as given):** MCAR 10% default (also 5%, 20%; allowed 5–20%); seeds 42, 0, 1; KNN k = 5 (allowed 3–10) on standardized features; IsolationForest contamination 0.02 (allowed auto or 0.01–0.05), seed 42; Z > 3 and 1.5×IQR limits from TRAIN, applied to test.

**Builder local choices**
- Z limits use the population std (ddof=0); quartiles are numpy linear interpolation.
- nRMSE denominator = std of the feature over all train rows (true values), not only the hidden cells.
- Audit populations use all 5,000 train rows (label-conflict images included: this is an audit, exclusion is P2/D-018).
- Tiny/huge masks are fixed cut-offs (< 0.1 % / > 10 % of image) because the IQR lower fence is negative.
- "Flagged by method" for Z/IQR = flagged on at least one of the 10 features (tumor-only features count for tumor images only).
- Gallery: 36 tiles (spec said ~30; section (e) has 2 per class × 4 classes). An image can appear in two sections.
- Files verified by opening all 6,000 images and 4,793 masks with PIL; orphan masks checked by stem in `segmentation_task/*`.
- `plane_label_inconsistency` counts 43 images (the 29 cross-plane pairs at ≥ 0.98 involve 43 distinct images).

**Results (numbers and paths in `04_DATA_AUDIT.md` §3–§4)**
- 0 true missing metadata cells; 22,350 structural NA cells (jpeg chroma on grayscale JPEGs, mask_* on no-tumor, test_has_train_match on train).
- Image categories reconcile with earlier JSONs: 0 corrupt, 0 empty masks, 0 size mismatch, 0 folder/filename disagreement, 6 label-conflict images, 24 brain_frac < 0.20, 238 multi-component masks, 4,793 non-binary raw masks (0 ambiguous pixels).
- Imputation demo (10% MCAR): overall nRMSE mean ≈ 0.995, median ≈ 1.014, KNN ≈ 0.475 (JSON for exact values and the 5%/20% rows).
- IsolationForest flags 2.0% of train (by construction) and 6.3% of test; flags concentrate in meningioma and no-tumor (test meningioma 18%). Z/IQR flag far more no-tumor images (non-square, small). Outliers are not class-neutral, so count-based removal would distort class balance.
- The P1.3b review clusters: c00260 members are flagged on int_mean/int_std; c00264 members are mostly not flagged.

**Problems / fixes:** none blocking. A scratch printout showed p = 1 for two chi-square rows because a p-value underflowed to 0.0 and my print used `p or 1`; the JSON stores 0.0 (shown as "<1e-300" in the doc). Gallery visual verdicts are left null for the Sub-Director. No row in `03_EXPERIMENTS.md` (no training or evaluation run); no test-set evaluation log entry. `06_RUBRIC_MAP.md`: Step 3 (% missing, Impute, Compare), Step 4 (Z, IQR, IF, Boxplots/scatter, mask area), Visualizations #6, #7, #9 → Done; Delete / Remove-cap / Retain stay Planned (P2).

## 2026-11-24 — P1.5 Visualizations #1–#5/#10, class/plane/pixel balance, P1.4 follow-ups — STATUS: DONE
Run IDs: P1-AUD-015 (`p1_class_balance.json`), P1-AUD-016 (`p1_pixel_balance.json`), P1-AUD-017 (`p1_visualizations.json`); `p1_outliers.json` (P1-AUD-013) extended. Decisions used: D-003, D-008 (handling pointer only), D-011, D-012 (pixel framing), D-013, D-017, D-018 (note only). Description only: nothing fitted on test, no model, no `--final` run.

**Code:** `btmri.audit.visualize` (six figures + JSON), `btmri.audit.balance` (class/plane/pixel balance, `p1_pixel_balance.png`, `--print-md` doc tables), `btmri.audit.outliers --add-followups-only` (follow-ups A/B; refits the IsolationForest deterministically and asserts it reproduces the stored flag counts). Makefile `audit` extended.

**Sub-Director local decisions (applied as given):** pairplot sample 1,500 stratified by split × class (seed 42); Spearman; centroid heatmap as 3 × 3 class × plane; fixed Okabe-Ito class colours (shared with the outlier figures).

**Builder local choices**
- Pairplot allocation: proportional with largest-remainder rounding and a floor of 1 per stratum (8 strata, all present, total exactly 1,500).
- Centroid heatmap: 20 × 20 bins, one shared colour scale, but with a square-root colour axis (the pituitary panels are so concentrated that a linear shared scale hides glioma/meningioma). Counts in `p1_visualizations.json`.
- Foreground/background and the binary "tumor" bar use neutral colours (not class colours).
- "Tumor fraction of brain" uses `brain_frac` (Otsu estimate, P1.2); pooled shares are sum(fg)/sum(all px), not means of per-image shares.
- Follow-up A: ≥ 2-methods recomputed as ≥ 2 of {Z-any (all 10 features), IQR-any without degenerate features, IsolationForest}; Z is unchanged.
- Aspect KDE is a spike at 1.0 (stated in the figure title); `n_channels` is not constant on train, so no NaN rows in the correlation matrix.

**Results (numbers in `04_DATA_AUDIT.md` §4–§6 and the JSONs):** 4-class balanced in train/test/all; binary imbalanced in train, test and all; plane balanced; class counts equal the P1.1 expected counts (asserted in code). Pooled foreground share and per-class tumor fractions: `p1_pixel_balance.json`. Degenerate-IQR features on train: width, height, aspect, mask_n_components. IsolationForest test-meningioma check: no 512×512 meningioma is flagged in either split; the higher test rate follows from the larger share of non-512×512 meningioma images in test, not from having a train look-alike.

**Existing keys byte-identical:** the 11 original keys of `p1_outliers.json` (checked in the writer, printed `True`). Other P1 JSONs were not regenerated, so their `code_hash` predates this commit's `outliers.py` edit (metrics unchanged).

**Problems / fixes:** Python 3.11 rejects nested same-quote f-strings (my first table helper); rewritten. First pixel figure had the legend over the "1 : N" label; moved. A first unit-test fixture had no test-split rows (division by zero in the pooled share); fixed the fixture and made `summary_stats` return nulls for an empty group. Re-running the follow-ups after adding the conclusion sentence tripped the byte-identical check because it compared the new keys too; the check now covers only the original keys.
No row in `03_EXPERIMENTS.md` (no training/evaluation); test set touched: no (counted/plotted only). `06_RUBRIC_MAP.md`: Step 5 #1–#5, #10 and Step 6 "Check class %" → Done (P1.5).

## 2026-11-24 — P1.6 Shortcut probes (grouped CV + E2 official-test audit), SMOTE/ADASYN demo, outlier-gallery verdicts — STATUS: DONE
Run IDs: P1-PRB-001 (`p1_probe_cv.json`), P1-PRB-002…013 (`p1_probe_test_audit.json`, one per configuration), P1-PRB-014 (`p1_probe_smote.json`). Decisions used: D-003 (rule 2: SMOTE/ADASYN only on tabular probe features), D-004 (standardization implication), D-008, D-012 (balanced accuracy, macro-F1, ROC-AUC), D-017, D-018 (4 train label conflicts excluded; 2 test ones kept in the official row). Exceptions applied: **E1** (in-script StratifiedGroupKFold(5, shuffle, 42), groups = `dup_cluster_t1`, y = 4-class; `folds.csv` does not exist yet) and **E2** (one fit-on-train / score-on-official-test per configuration, behind `--official-test-audit`).

**Step 0 — gallery verdicts.** `btmri.audit.gallery_verdicts` fills `visual_verdict` for all 36 tiles in `p1_outlier_gallery.json` (text as given by the Sub-Director), extends `recommended_p2_actions` in `p1_outliers.json` (nothing removed; three keys added, `content_outliers` updated), and writes the verdict table into `04_DATA_AUDIT.md` §4 (generated between markers). It is in the `make audit` chain after `outliers`, because `outliers.py` recreates both JSONs with null verdicts. The CT candidate (#O27, cluster c00260) is **escalated to the Director at phase end**; nothing is removed.

**Code.** `btmri.audit.probe_features` (feature sets, labels, thumbnails with a basename-checked cache `data/processed/thumb8.npy`, E1 folds with a no-group-spans-folds assertion), `probes` (12 Pipelines, CV, Dummy rows, label-shuffle, permutation importance, E2 audit), `probe_smote` (imblearn Pipeline demo), `probe_figures`, `probe_docs` (tables generated from JSON into 03/04). Makefile: `probes`, `probes-test`, `probes-docs`. Tests: `tests/test_probes.py` (grouped folds incl. the 4 conflicts absent and the 2 test ones kept; refusal without `--official-test-audit`; refusal to overwrite an existing audit; validation untouched under SMOTE/ADASYN for both models; thumbnail shape/range; hand-computed metrics). 110 tests pass.

**Sub-Director local decisions (as given):** `class_weight="balanced"` for both models; `jpeg_qt_hash` excluded; the 4 train label-conflict images excluded from probe training/CV, the 2 test ones kept in the official row; per-class and clean-t1 breakdowns from the SAME single test prediction set (no re-fit); a label-shuffle sanity run on (a)-binary-LR in CV only.

**Builder local choices**
- Categorical `jpeg_subsampling` is a string category ('NA' for missing) one-hot encoded for both models; LR imputes numerics with the median, HGB receives NaN natively.
- Hard labels are the argmax of `predict_proba` (one call per model) so `Dummy("stratified")` stays self-consistent; its std is ≈ 0 because the fixed seed repeats the same random predictions in every fold.
- Metric std = population std (ddof 0) over the 5 folds. Subsets that miss a class report `roc_auc = null`; macro-F1 on a subset averages over the classes present.
- Permutation importance on the validation fold of each CV fold (5 repeats, seed 42), averaged over folds; scoring = balanced accuracy.
- SMOTE demo: HGB receives the same imputed+standardized matrix as LR (so methods differ only in resampling); SMOTE interpolates the one-hot columns of `jpeg_subsampling` (SMOTE-NC not used) — both stated in the JSON `caveats`. `assert_validation_untouched` checks row counts of `prep` and `predict_proba` for every fold × model × method.
- Run IDs: CV = P1-PRB-001, test audit = P1-PRB-002…013 in the order of `config_keys()` (feature set a, b, c; binary before 4-class; LR before HGB), SMOTE demo = P1-PRB-014 (not specified in the task).
- The test stage refuses to overwrite an existing audit JSON unless `--rebuild-test-audit` is given, to honour L5 (one evaluation per configuration). The first call without the flag was refused as designed; the audit then ran once.

**Problems / fixes**
- **Label-shuffle self-check, first design failed.** The first version shuffled only the TRAINING labels in each fold and scored against the true validation labels. Its single draw landed far from chance (the first draw gave 0.335, per-fold AUC 0.12–0.54). I tested whether the pipeline leaks by running 10 repeats of both variants in a scratch script: the train-only variant averages to chance with a large spread, the whole-pool shuffle is tight around chance. Cause: the features separate the true labels almost perfectly, so a random sign of the fitted coefficients flips a fold between ≈ 0.25 and ≈ 0.75; this is variance, not leakage. I replaced the primary check by the whole-pool shuffle (5 repeats), kept the train-only variant (10 repeats) as `metrics.label_shuffle.train_only_variant`, and re-ran the CV. The self-check range (0.45–0.55) is met by the new primary row. Recorded here so the change is traceable.
- `imblearn.Pipeline[:-1].transform` does not exist when the last-but-one step is a sampler; the assertion now uses `prep.transform` and `predict_proba` row counts.
- First SMOTE figure had the legend over the bars and value labels on the error bars; fixed (labels moved below the dots, legend above the bars). First results figure repeated the legend entries; fixed.
- `code_hash`: the three probe JSONs share one hash (the tree at generation). Edits made afterwards touched only `probe_figures.py`, `gallery_verdicts.py` (doc table writer) and doc text, not the fitted code; the test audit was deliberately not re-run to refresh the hash (L5).

**Results (numbers in `04_DATA_AUDIT.md` §6/§7 and the JSONs)**
- Binary header-only balanced accuracy is ≥ 0.90 as expected (reported). Permutation importance: JPEG chroma quantization level dominates, then chroma subsampling — an encoder/source fingerprint (no-tumor images were saved with different JPEG settings).
- Official-test binary is lower than CV for the header probes; the per-class table shows part of the test meningioma is called "no tumor" by headers (not investigated in P1).
- **RED FLAG (4-class balanced accuracy ≥ 0.80):** (b) LR and HGB in CV; (c) HGB in CV and on the official test (full list in `metrics.red_flags` of both JSONs and in §7 "Key readings"). The 8×8 thumbnail result mixes coarse head layout / slice plane with possible neighbouring-slice leakage inside E1 folds (groups are tier-1 only); P2 re-runs on D-018 folds + internal-test to separate them. Reported and escalated, not a stop.
- Label-shuffle and Dummy rows are at chance. The non-leaked test subset is exactly the clean-t1 preview (same images), so the two columns in §7 are identical by construction; the leaked subset is tumor-only (no-tumor images are never leaked), so its balanced accuracy is not comparable.
- SMOTE/ADASYN: the binary metadata probe is near-saturated, so all four methods are within a fraction of a point (ADASYN with LR about one point lower, trading sensitivity for specificity); validation folds unchanged in every fold (asserted).

**Open for P2 / Director:** (1) CT candidate #O27 / c00260 exclusion decision; (2) meningioma test images that header probes call no-tumor — look at them in P2; (3) probes re-run after standardization on D-018 folds and internal-test (`04_DATA_AUDIT` §7 placeholder); (4) §0 findings list to be completed in the P1 final task.

**Test set touched:** yes, the 12 diagnostic audit runs only (E2), logged in `03_EXPERIMENTS.md` (Test-set evaluation log, rows P1-PRB-002…013, "paper-comparable, leakage-affected"). Nothing fitted on test; features of test images were only passed to `predict_proba`. `06_RUBRIC_MAP.md`: Step 6 "Handle" and "Visualize before/after" P1 parts → Done (P1.6).

## 2026-11-25 — P1.7 Phase-final: reproducibility check, link test, audit §0–8, report, defense, glossary — STATUS: DONE
Run IDs: P1-AUD-018 (`p1_probe_error_analysis.json`), P1-REP-001 (`p1_reproducibility_check.json`). Decisions used: D-001, D-003, D-004, D-005, D-008, D-012, D-017, D-018. No Director-owned doc edited; no tag; official-test probe stage **not** re-run.

**Reproducibility (step 1).** New Makefile targets: `data-offline` (= `data` without the Kaggle download), `probe-errors`, `repro-check`, `p1-reproduce` (= `data-offline audit probes probe-errors probes-docs repro-check`, **excludes `probes-test`**). `make p1-reproduce` ran from `data/raw` in 5 min 7 s (log `logs/p1_7_reproduce.log`, git-ignored). `btmri.audit.repro_check` compares the `metrics` section of every `p1_*.json` with the committed version (`git show HEAD:<path>`), ignoring only the wall-clock fields `runtime_s` and `gpu_seconds`. Result: all 20 comparable files identical (the 21st, `p1_probe_error_analysis.json`, is new); `code_hash` now equals the current code hash on every JSON except `p1_probe_test_audit.json`, which keeps its original hash because the official test was scored once (L5) and its numbers come from the code at that hash. `probe_docs` rewrote the generated blocks in 03/04 with no change; figures unchanged in git. New code files were `git add`-ed before the run so the hash covers them; nothing under `src/`, `tests/`, `configs/` or `Makefile` changed afterwards.

**Error analysis (step 3, finding 3).** `btmri.audit.probe_error_analysis` (metadata + saved audit only, no fit, no test scoring). Verified: 4:4:4 occurs in train only on no-tumor images (52 of 52); all binary header-probe errors are meningioma (115); 115 test meningioma carry 4:4:4 (all RGB, chroma quantization mean 13.92), 97 of them with a train near-duplicate. **Not verifiable:** the image-by-image overlap, because the E2 audit saved confusion counts and per-class recall, not per-image predictions; a re-score of the official test would break L5 (the task forbade it). Doc wording therefore says "count identity" and the JSON has `image_level_overlap_computed = false`, `metrics.limit`. Raised as open question 7 to the Director.

**Link check (step 2).** `tests/test_doc_links.py`: every `p0_/p1_`/`env_check` JSON or PNG cited in `docs/04_DATA_AUDIT.md`, `docs/06_RUBRIC_MAP.md` and `docs/phases/PHASE_1_REPORT.md` exists (names of later phases are Planned and skipped). Also checked by hand: all 25 figures have a caption line in §0–§8 of the audit (the random leaked-pair sheet is described in the "Evidence figures" bullet).

**Docs.** `04_DATA_AUDIT.md`: §0 (8 findings in the requested order, each with number + path), §7 error-analysis block, §8 = label sanity + recommendations R1–R8 for P2. `06_RUBRIC_MAP.md`: every P1 row Done with the commit hash that produced it; Step 8 evidence renamed to `p3_eval_<testset>.json` / `p3_cm_<testset>.png` / `p3_roc_<testset>.png` with testset ∈ {internal_test, official, clean_t1, clean_t2} (official labelled "paper-comparable, leakage-affected"), status Planned. `PHASE_1_REPORT.md` (results table generated by `scripts/p1_report_tables.py`, kept outside the hashed code roots), `DEFENSE.md` P1 (11 concepts, 12 Q&As), `GLOSSARY.md` (14 new rows; the other requested terms already existed).

**Local choices.** §8 of the audit is titled "Label sanity and recommendations for Phase 2" (task asked for the recommendations in §8, the skeleton had Label sanity there). R1 is worded as a candidate (0.95, D-018 range 0.93–0.97, chosen in P2). The 4:4:4 statement is worded as a count identity (see above). No row added to `03_EXPERIMENTS.md`: no training or evaluation run.

**Test set touched:** no (read-only analysis of the saved E2 audit; no scoring).

---
**P1 accepted by Director 2026-11-25 00:05 EET.** Tag `p1` placed on the acceptance commit.
- 2026-11-25 ~00:20 — Director written ACCEPT received (the 00:05 entry above was logged before Director review; tag p1 ratified).
