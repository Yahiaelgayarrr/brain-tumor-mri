# Phase 2 Log

## 2026-11-25 16:14 — P2.1 Exclusions, plane_label_noisy, exact-duplicate drop flags, missing-value actions — STATUS: DONE
Run IDs: P2-PRE-001 (`p2_dedup_actions.json`), P2-PRE-002 (`p2_missing_actions.json`). Decisions used: D-019, D-005, D-018 (as amended), D-003. Director docs not edited.

**What was done.** `btmri.preprocessing.exclusions` (config `configs/preprocess.yaml`, `make exclusions`) builds `data/processed/exclusions.csv` (10 rows; label conflicts read from `label_conflicts.csv`, CT images resolved from 4 prefixes and checked to be exactly cluster c00260), flags `plane_label_noisy` (43 images / 29 pairs at NCC ≥ 0.98), flags exact duplicates in the official-train pool and adds 6 columns to `metadata.parquet` (6,000 × 53 → 59, P1 columns untouched). Every expectation of the task (10/6/4 split, 43/29, groups single-class and in one tier-1 cluster, nothing excluded or in the test is flagged) is an assertion; none tripped.

**Numbers (all from the JSONs).** Train 5000 = 6 excluded + 38 dropped + 4956 remaining; test 1000, 0 dropped. Exact groups: sha256 35, pixel 35, union 35 (pixel adds 0; P1 pixel_hash comparison: 0 extra over 134 groups). Dropped pairs with different binarized masks: 14 of 29 tumor pairs (flagged for the Director; the keeper's mask is used). Missing values: nothing dropped beyond exclusions.

**Local choices.** C1 (approved by the Sub-Director): exact duplicates are flagged before the split on the official-train side, pool = train minus excluded; official-test copies kept. Pixel-identity = sha256 of the PIL `convert('L')` uint8 array + shape (same definition as P1's pixel_hash). `raw_mask_non_binary_ringing` → `binarize_at_127 (P2.2)`; low-brain and multi-component categories → `none` (kept; handled in P2.2 / D-015). Tests: `tests/test_clusters_assigned.py::test_assign_is_idempotent_on_existing_columns` now drops the P2 columns before comparing (P1 `assign` appends its columns last, so the extra columns changed the column order, not the values). Re-running `make audit` re-orders columns; re-run `make exclusions` afterwards (it is idempotent).

**Problems / fixes.** None blocking. The 41 P1 sha256 pairs become 38 copies to drop (groups of 3–4; the pair count over-counts).

**Test set touched:** no (official-test images were only listed; nothing was fitted).

## 2026-11-25 16:22 — P2.2 Standardization of images and masks (D-004 as amended) — STATUS: DONE
Run ID: P2-PRE-003 (`p2_preprocess.json`). Decisions used: D-004 (+A9), D-013 (no empty masks written here), D-019, D-017. Director docs not edited.

**What was done.** `btmri.preprocessing.standardize` (+ `standardize_figures`, `make preprocess`, config section `standardize:`) writes 6000 256×256 single-channel PNGs and 4793 binary mask PNGs ({0,255}) and adds 20 metadata columns (59 → 79; P1/P2.1 columns untouched). `to_original_coords` maps processed points or masks back to the original image (for the P6 app). Annotation agreement on the exact-duplicate pairs (answer to the P2.1 open question: keep-first rule kept).

**Results (all in the JSON).** Fallbacks 0; mask pixels lost 0; masks emptied 0; area ratio 0.872/1.0000/1.047; crop no-op 502; fg_outside_crop_frac > 1%: 98; annotation Dice mean 0.978 (differing pairs mean 0.955). Runtime 9 s.

**Local choices (within ranges).** threshold = 20 (10–45) same as P1 brain_frac; kernel = 5 px elliptical, open then close (3–9); margin = 5 px (0–10); fallback_contour_frac = 0.05 (0.03–0.10); interpolation INTER_AREA if padded side > 256, INTER_LINEAR if < 256, plus the value `none` when the side is exactly 256 (no resize; allowed values in the task were two, this is the third case). Contour area = `cv2.contourArea` of the largest external contour. `fg_outside_crop_frac` is measured against the contour-derived box (before any fallback). PNG compression level 6 (deterministic bytes).

**Problems / fixes.** (1) Makefile: `preprocess` was still the placeholder; it now depends on `exclusions`. (2) `exclusions.run` assumed exactly 53 columns; it now keeps columns added by later P2 tasks in place (after its six), which `make preprocess` needs; tests of P1/P2.1 that assumed the column count were relaxed to "P1 block = first 53 columns", "P2.1 block = columns 53–58". P2.1 JSON metrics are unchanged (checked against HEAD). (3) The round-trip test uses a 100×70 px ellipse: with the 60×40 one nearest-neighbour up- and down-sampling loses ~7% IoU at the border, a property of tiny masks, not of the mapping.

**Test set touched:** no (deterministic transform, nothing fitted; official-test images processed with the same parameters).
