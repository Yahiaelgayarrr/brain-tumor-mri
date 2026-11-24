# Phase 1 Log — Data acquisition and audit

## 2026-11-24 — P1.1-fix1 — kaggle missing dependency
- `uv pip check` reported clean: kaggle 2.2.5 does not declare `six` in its metadata, yet imports it. A scan of every module imported by `kaggle`/`kagglesdk` found only `six` missing.
- Local choice: installed `six==1.17.0` — missing transitive dep of kaggle; dry-run showed no torch-family change and no upgrades/downgrades; approved by Sub-Director. Added to `requirements.txt` with a comment.
- Verified: `import kaggle` ok; `kaggle --version` 2.2.5; torch `2.15.0+cu132 True`; `uv pip check` clean. Snapshot: `reports/env/pip_freeze_p1.txt`.

## 2026-11-24 — P1.1 Download, verify, manifest, cls<->seg mapping — STATUS: BLOCKED at step 8 (count gate)
**Done:** steps 1–8 and 11–12 (partial: `make data` lists the mapping script that is not written yet). Steps 9 (mapping) and 10 (chmod) NOT done: stopped by CLAUDE.md §2 after the count gate fired.

**Sub-Director local decision (recorded as told):** duplicate audit = P1.3, missing/outliers = P1.4 (swapped vs. the suggested order, so label conflicts from duplicates feed the missing-value summary).

**What was done**
- `configs/audit.yaml`; `src/btmri/data/{labels,download,index}.py`, `src/btmri/audit/p1_dataset_summary.py`, `src/btmri/utils/metrics_io.py`; `show.py` rewritten to the dotted-key flattener (old version printed only run-record fields).
- Download via Kaggle CLI (token file only tested with `test -f`, never opened). Zip `brisc2025.zip`, 262,284,213 bytes, sha256 in `reports/metrics/p1_dataset_summary.json` (`metrics.source.zip_sha256`). Kaggle API exposes **no version number**; recorded lastUpdated 2025-11-04 17:11:56 + zip sha256.
- Layout: zip holds a nested `brisc2025/` folder with `classification_task/<split>/<class>/`, `segmentation_task/<split>/{images,masks}/`, README, manifest.csv/json (+ .sha256).
- **Release manifest exists** in the Kaggle download: 15,586 rows; all 15,586 image/mask files verified (0 sha256, 0 dimension, 0 size, 0 label-field mismatches; none missing either side); sidecar .sha256 files match; json and csv agree.
- Own manifest `data/processed/manifest.csv` (15,591 rows incl. 5 "other" files: README + 4 manifest files). `data_manifest_hash` = see JSON (`metrics.data_manifest_hash`). 0 unreadable, 0 parse failures.

**Discoveries that differ from the task text**
- No-tumor code in real filenames is `no`, not `nt` (`brisc2025_test_00561_no_ax_t1.jpg`). Parser, tests and config use `no`. (In `configs/audit.yaml` the key is quoted because bare `no` is YAML boolean false.)
- Classification folders are `<split>/<class>/` (no top-level class folders as the README tree suggests).

**Count verification — GATE TRIPPED**
- Per-class and per-split totals match the paper exactly (train 5,000 / test 1,000; classes as D-001; seg 4,793 = 3,933 + 860 = sum of tumor classes; images = masks; 0 unmatched).
- **Plane marginals differ** from the Brief's expected values: train ax 1,595 vs 1,550 (+2.90%), co 1,676 vs 1,660 (+0.96%), sa 1,729 vs 1,790 (−3.41%); test ax 398 vs 387 (+2.84%), co 305 vs 316 (−3.48%), sa 297 = 297. Max |diff| 3.48% > 1% tolerance. Both observed and expected plane sets sum to the split totals. See `p1_dataset_summary.json` `metrics.counts_vs_paper.cells`.
- Stopped and asked (QUESTION). Not touched: raw data permissions, mapping, docs 04/06.

**Files:** see commit. Run ID P1-AUD-001. No model run; no test-set evaluation.
