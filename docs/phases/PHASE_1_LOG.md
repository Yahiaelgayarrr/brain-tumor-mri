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
