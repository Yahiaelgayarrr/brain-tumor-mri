# Phase 5 Log — Location description and Grad-CAM evaluation

## 2026-11-30 — P5.1: location module, synthetic tests, dev orientation grids

**Done.** Pure location rules (tumor mask + brain mask + plane -> facts + one sentence), brain-mask extraction from the processed
image, synthetic known-answer cases (script + pytest), and three 6×6 orientation review grids of dev images. No model was run, no
internal-test or official image, label or mask was opened (`metadata.parquet` and the name list `internal_test.csv` were read to
select dev rows and to assert the sample is dev-only). Only one Claude Code process was running in the repo (L9).

**Concepts.** A *centroid* is the average position of all pixels of a region. The *equivalent radius* is the radius of a circle
with the same area as the brain.

**Files.** `src/btmri/location/{__init__,brain,describe,review,selftest}.py`, `configs/location.yaml`, `tests/test_location.py`.

**Decisions used.** D-015 (amended A18), D-004, D-017, D-018, D-019; CLAUDE.md L1–L9. D-012 has no metric to apply in this task.

**Results.**

| item | value | source |
|---|---|---|
| synthetic cases passed / total | 26 / 26 | `reports/metrics/p5_location_tests.json` → n_pass, n_cases |
| dev images in the brain-mask check | 3920 | `reports/metrics/p5_orientation_review.json` → brain_mask_check |
| mean brain area, location mask / non-zero count (px) | 49340.3 / 49301.0 | same → mask_area_px, nonzero_area_px |
| median brain area, location mask / non-zero count (px) | 49967.5 / 49941.5 | same |
| absolute difference mean / median / max (px) | 40.0 / 3.0 / 2080 | same → abs_diff_px |
| absolute difference mean / median / max (%) | 0.090 / 0.006 / 4.03 | same → abs_diff_pct |
| images with a difference above 1% | 37 | same → n_over_1pct |

The mean difference is below the 1% stop rule.

**Figures.**
- `reports/figures/p5_location_tests.png`: every synthetic case with brain outline, tumor, centroid, bands and central circle (expected / got).
- `reports/figures/p5_orientation_review_axial.png`: 36 dev axial images with "top = anterior" marked, for review.
- `reports/figures/p5_orientation_review_coronal.png`: 36 dev coronal images with "top = superior" marked, for review.
- `reports/figures/p5_orientation_review_sagittal.png`: 36 dev sagittal images with "top = superior" marked, for review.

**Builder observation (visual, not a verdict; verdict fields stay null until P5.3).** Tile numbers refer to the grids above.
- Sagittal tiles 28–35 (no-tumor) appear rotated by 90°: face towards the image top, top of the head towards the image right.
- Coronal tiles 30–36 (no-tumor) do not look like upright coronal slices: face or neck at the image top, brain below.
- Sagittal tumor slices face both image left and image right, so one anterior side does not hold for this plane.
- No rotated tumor slice was noticed in tiles 1–27 of any plane.
- If confirmed, the sagittal and coronal counts exceed the brief's 10% escalation limit for a plane.

**Local choices.**
- `vertical_band` = 0.10, the mirror of the side rule (Sub-Director local choice).
- Brain mask = largest 8-connected component of `binary_fill_holes(processed_z > 0)`.
- Several regions: all attributes come from the centroid of their union.
- Boundaries: exactly on a band edge -> midline / mid; centrality ratio exactly at the cut -> peripheral (rule is "< cut").
- Sentence: position phrase, area share, region count ("; 1 region", or the "N separate regions; …" lead), caveat; the empty case
  is "No tumor region found." plus the caveat.
- Sagittal with `sagittal_anterior_side` set: `sagittal_ap` replaces the image-relative `horizontal` wording.
- `describe_location` refuses masks that are not bool 256×256, an empty brain mask and an unknown anterior side.
- `configs/location.yaml` also holds run bookkeeping (seed, paths, sample size, figure size, the 1% brain-check limit); the five
  pre-registered values are as given.
- `selftest.py` added next to the listed modules (step 5 needs `python -m btmri.location.selftest`).
- `review.py` refuses to overwrite `p5_orientation_review.json` once a verdict has been filled in.

**Problems / fixes.** First version of the test figure had titles overlapping the row above; fixed with a constrained layout.
The JSON files were written before the task commit, so they carry `git_dirty: true`; `code_hash` identifies the code.

**Not changed.** `06_RUBRIC_MAP.md` has no location row; `03_EXPERIMENTS.md` gets no row (no model run).
