# Phase 2 Log

## 2026-11-25 16:14 — P2.1 Exclusions, plane_label_noisy, exact-duplicate drop flags, missing-value actions — STATUS: DONE
Run IDs: P2-PRE-001 (`p2_dedup_actions.json`), P2-PRE-002 (`p2_missing_actions.json`). Decisions used: D-019, D-005, D-018 (as amended), D-003. Director docs not edited.

**What was done.** `btmri.preprocessing.exclusions` (config `configs/preprocess.yaml`, `make exclusions`) builds `data/processed/exclusions.csv` (10 rows; label conflicts read from `label_conflicts.csv`, CT images resolved from 4 prefixes and checked to be exactly cluster c00260), flags `plane_label_noisy` (43 images / 29 pairs at NCC ≥ 0.98), flags exact duplicates in the official-train pool and adds 6 columns to `metadata.parquet` (6,000 × 53 → 59, P1 columns untouched). Every expectation of the task (10/6/4 split, 43/29, groups single-class and in one tier-1 cluster, nothing excluded or in the test is flagged) is an assertion; none tripped.

**Numbers (all from the JSONs).** Train 5000 = 6 excluded + 38 dropped + 4956 remaining; test 1000, 0 dropped. Exact groups: sha256 35, pixel 35, union 35 (pixel adds 0; P1 pixel_hash comparison: 0 extra over 134 groups). Dropped pairs with different binarized masks: 14 of 29 tumor pairs (flagged for the Director; the keeper's mask is used). Missing values: nothing dropped beyond exclusions.

**Local choices.** C1 (approved by the Sub-Director): exact duplicates are flagged before the split on the official-train side, pool = train minus excluded; official-test copies kept. Pixel-identity = sha256 of the PIL `convert('L')` uint8 array + shape (same definition as P1's pixel_hash). `raw_mask_non_binary_ringing` → `binarize_at_127 (P2.2)`; low-brain and multi-component categories → `none` (kept; handled in P2.2 / D-015). Tests: `tests/test_clusters_assigned.py::test_assign_is_idempotent_on_existing_columns` now drops the P2 columns before comparing (P1 `assign` appends its columns last, so the extra columns changed the column order, not the values). Re-running `make audit` re-orders columns; re-run `make exclusions` afterwards (it is idempotent).

**Problems / fixes.** None blocking. The 41 P1 sha256 pairs become 38 copies to drop (groups of 3–4; the pair count over-counts).

**Test set touched:** no (official-test images were only listed; nothing was fitted).
