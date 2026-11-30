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

## 2026-11-30 — P5.3: orientation verdict, supplementary grids, location agreement from saved P4 masks

**Done.** (1) Recorded the Sub-Director's orientation verdict (text kept in `configs/orientation_verdict.yaml`, copied into `p5_orientation_review.json` by code) and the escalation note. (2) Drew four supplementary dev grids for coronal and sagittal, 36 tumor and 36 no-tumor tiles each, none repeated from the primary sample; their verdict fields are null. (3) Compared location text from predicted and ground-truth masks on internal-test tumor images. No model was built or run, no `--final`, no new test-log row.

**Concepts.** *Agreement* is the share of images where both masks give the same word. A *cluster bootstrap* re-draws whole split groups with replacement to show how much a number could move.

**Files.** `src/btmri/location/{agreement,review}.py`, `configs/orientation_verdict.yaml`, `tests/{test_location_agreement,test_location}.py`. Code commit `2042be5`, made before the JSON files (`git_dirty: false`).

**Commands.** `python -m btmri.location.review --config configs/location.yaml --record`, `python -m btmri.location.agreement`, `pytest -q`.

**Decisions used.** D-015 (A18, A19), D-011 (A15), D-012, D-013 (A17), D-018 (A9), D-019; CLAUDE.md L1–L9. `configs/location.yaml` unchanged.

**Input check** (`reports/metrics/p5_location_agreement.json` → mask_check). 779 images; mean Dice from the saved masks after min_area 42 = 0.8611 (P4: 0.8611), 5 empty predictions; every per-image Dice equals the saved value.

**LEAKAGE note.** Reads saved internal-test predictions, ground-truth masks and processed images only; no new pass; nothing was chosen or tuned on them. The supplementary grids show dev images only (asserted).

**Missed tumors** (`reports/metrics/p5_location_agreement.json` → rows.primary.missed): 5 (glioma 3, meningioma 2, pituitary 0), excluded from every agreement number.

### Agreement, primary row (95% cluster bootstrap on split_group, 1,000 resamples, seed 42)

| group | side | central/peripheral | vertical | horizontal (sagittal) | side+central+vertical | JSON |
|---|---|---|---|---|---|---|
| overall | 0.9493 [0.9243, 0.9700] (n=533) | 0.9535 [0.9317, 0.9706] (n=774) | 0.9561 [0.9364, 0.9716] (n=774) | 0.9627 [0.9330, 0.9870] (n=241) | 0.9083 [0.8800, 0.9321] (n=774) | `reports/metrics/p5_location_agreement.json` → rows.primary.overall |
| gl | 0.9181 [0.8696, 0.9583] (n=171) | 0.8982 [0.8377, 0.9476] (n=226) | 0.9159 [0.8694, 0.9553] (n=226) | 0.9455 [0.8889, 1.0000] (n=55) | 0.8274 [0.7636, 0.8833] (n=226) | `reports/metrics/p5_location_agreement.json` → rows.primary.per_class.gl |
| me | 0.9298 [0.8613, 0.9787] (n=171) | 0.9537 [0.9209, 0.9836] (n=259) | 0.9730 [0.9459, 0.9957] (n=259) | 1.0000 [1.0000, 1.0000] (n=88) | 0.9073 [0.8602, 0.9474] (n=259) | `reports/metrics/p5_location_agreement.json` → rows.primary.per_class.me |
| pi | 0.9948 [0.9823, 1.0000] (n=191) | 0.9965 [0.9881, 1.0000] (n=289) | 0.9723 [0.9444, 0.9930] (n=289) | 0.9388 [0.8738, 0.9884] (n=98) | 0.9723 [0.9444, 0.9930] (n=289) | `reports/metrics/p5_location_agreement.json` → rows.primary.per_class.pi |
| axial | 0.9636 [0.9414, 0.9853] (n=247) | 0.9231 [0.8704, 0.9650] (n=247) | 0.9069 [0.8593, 0.9436] (n=247) | — | 0.8583 [0.8018, 0.9032] (n=247) | `reports/metrics/p5_location_agreement.json` → rows.primary.per_plane.axial |
| coronal | 0.9371 [0.8914, 0.9732] (n=286) | 0.9755 [0.9502, 0.9937] (n=286) | 0.9685 [0.9408, 0.9895] (n=286) | — | 0.9126 [0.8591, 0.9548] (n=286) | `reports/metrics/p5_location_agreement.json` → rows.primary.per_plane.coronal |
| sagittal | — | 0.9585 [0.9267, 0.9865] (n=241) | 0.9917 [0.9779, 1.0000] (n=241) | 0.9627 [0.9330, 0.9870] (n=241) | 0.9544 [0.9214, 0.9835] (n=241) | `reports/metrics/p5_location_agreement.json` → rows.primary.per_plane.sagittal |

On sagittal slices side is "not applicable" for both masks, so the three-way column there is central/peripheral and vertical only.

### Continuous measures, primary row

| measure | mean [95% CI] | median [95% CI] | IQR (q25–q75) | n | JSON |
|---|---|---|---|---|---|
| centroid distance, px | 4.2696 [3.2372, 5.7375] | 1.3423 [1.1927, 1.4875] | 0.7419–3.1882 | 774 | `reports/metrics/p5_location_agreement.json` → rows.primary.overall.continuous.centroid_px |
| centroid distance, % of brain width | 1.9314 [1.4507, 2.5993] | 0.5921 [0.5186, 0.6759] | 0.3343–1.4362 | 774 | `reports/metrics/p5_location_agreement.json` → rows.primary.overall.continuous.centroid_pct_width |
| bbox IoU | 0.7634 [0.7432, 0.7813] | 0.8333 [0.8106, 0.8498] | 0.6793–0.9131 | 774 | `reports/metrics/p5_location_agreement.json` → rows.primary.overall.continuous.bbox_iou |
| \|area % of brain\| difference, points | 0.4339 [0.3478, 0.5336] | 0.1406 [0.1177, 0.1675] | 0.0496–0.4103 | 774 | `reports/metrics/p5_location_agreement.json` → rows.primary.overall.continuous.area_pct_diff |
| same number of regions (share) | 0.9096 [0.8861, 0.9304] | — | — | 774 | `reports/metrics/p5_location_agreement.json` → rows.primary.overall.n_components_equal |

### Secondary rows

| group | side | central/peripheral | vertical | horizontal (sagittal) | side+central+vertical | JSON |
|---|---|---|---|---|---|---|
| primary (779 images, 5 missed) | 0.9493 [0.9243, 0.9700] (n=533) | 0.9535 [0.9317, 0.9706] (n=774) | 0.9561 [0.9364, 0.9716] (n=774) | 0.9627 [0.9330, 0.9870] (n=241) | 0.9083 [0.8800, 0.9321] (n=774) | `reports/metrics/p5_location_agreement.json` → rows.primary.overall |
| pipeline (779 images, 7 missed) | 0.9492 [0.9231, 0.9710] (n=531) | 0.9534 [0.9326, 0.9704] (n=772) | 0.9560 [0.9373, 0.9715] (n=772) | 0.9627 [0.9330, 0.9870] (n=241) | 0.9080 [0.8805, 0.9329] (n=772) | `reports/metrics/p5_location_agreement.json` → rows.pipeline.overall |
| predicted_plane (773 images, 5 missed) | 0.9488 [0.9234, 0.9718] (n=527) | 0.9531 [0.9321, 0.9722] (n=768) | 0.9583 [0.9403, 0.9743] (n=768) | 0.9627 [0.9330, 0.9870] (n=241) | 0.9102 [0.8815, 0.9341] (n=768) | `reports/metrics/p5_location_agreement.json` → rows.predicted_plane.overall |

- pipeline: the A15 gate closed on 2 images beyond the empty masks (`reports/metrics/p5_location_agreement.json` → rows.pipeline.missed).
- predicted_plane: 6 tumor images have no saved P3-PLN-002 prediction (6 of them are plane_label_noisy) and are left out; wrong planes among the rest: 0 (`reports/metrics/p5_location_agreement.json` → rows.predicted_plane). With no wrong plane, this row differs from the primary one only by the images left out.

### Where disagreements sit (descriptive)

| attribute | disagreements | of them GT within 0.05 of the cut | all compared images within 0.05 | JSON |
|---|---|---|---|---|
| side | 27 | 21 (0.778) | 162/533 (0.304) | `reports/metrics/p5_location_agreement.json` → rows.primary.boundary.side |
| centrality | 36 | 19 (0.528) | 88/774 (0.114) | `reports/metrics/p5_location_agreement.json` → rows.primary.boundary.centrality |
| vertical | 34 | 22 (0.647) | 276/774 (0.357) | `reports/metrics/p5_location_agreement.json` → rows.primary.boundary.vertical |
| horizontal | 9 | 8 (0.889) | 164/241 (0.680) | `reports/metrics/p5_location_agreement.json` → rows.primary.boundary.horizontal |

### Reading these numbers

- GT and predicted text come from the same image, so this measures the effect of segmentation errors, not whether the words are correct.
- The categories are coarse and uneven: 326 of 533 side labels from ground truth are "midline"; only 6 coronal and 1 sagittal images are "inferior" (`reports/metrics/p5_location_agreement.json` → rows.primary.confusion). Agreement on those rare words is barely tested.

**LEAKAGE CHECK (A16, agreement values ≥ 0.99).** Some subgroup agreements reach 0.99 or more (for example sagittal vertical, and pituitary side and central/peripheral; table above and `reports/metrics/p5_location_agreement.json` → rows). They are agreement between two geometric descriptions, not accuracy against a diagnosis. Likely reasons: three or two coarse words per attribute, and uneven category frequencies. Checked: saved masks reproduce P4; both sides use the same brain mask and thresholds; the ground-truth mask is not used to build the predicted description. The source and near-duplicate caveats of the P4 internal-test masks still apply.

**Figures.**
- `reports/figures/p5_location_agreement.png`: agreement per attribute with CIs, centroid-distance histogram, side and vertical confusion matrices.
- `reports/figures/p5_orientation_review_coronal_supp_tumor.png`, `..._coronal_supp_notumor.png`, `..._sagittal_supp_tumor.png`, `..._sagittal_supp_notumor.png`: supplementary dev tiles for the Director's decision.

**Builder observation (visual, not a verdict).**
- Coronal tumor: no rotated or inverted tile noticed; tile 11 is blurred with no face or neck, so its direction is hard to judge.
- Sagittal tumor: no rotated tile noticed; faces point both image left and image right.
- Coronal no-tumor: tiles 1–6 look upright; tiles 7–36 do not.
- Sagittal no-tumor: tiles 34–36 look upright; tiles 1–33 appear rotated about 90°.

**Local choices.**
- Joint agreement on sagittal slices = central/peripheral and vertical (side is n/a on both).
- predicted_plane row: only the predicted-mask text uses the predicted plane; ground truth keeps the filename plane; grouped by filename plane; no gate.
- Boundary analysis also reports the base rate (all compared images within 0.05 of the cut).
- Confidence intervals also for mean and median of the continuous measures and the same-region-count share.
- The model guard patches `torch.nn.Module.__init__` to raise while the analysis runs.
- Supplementary grid titles add "supplementary tumor / no-tumor sample"; markings unchanged.
- Escalation note stored as `metrics.escalation`; the primary grids' original timestamp and hashes kept in `metrics.primary_grids_provenance`.

**Note.** The escalation text says "decision pending" as given; amendment A19 already records the conditional decision (tumor-only 63-tile review still open).

**Not changed.** `06_RUBRIC_MAP.md` has no location row. No test-set log row (P4.5 convention: analysis of saved predictions gets an experiment row only).

## 2026-11-30 — P5.4 (partial): orientation record, A19 rotation counterfactual; Grad-CAM stopped on a question

**Status: BLOCKED at step 3.** Steps 0, 1 and 2 are done. Steps 3–6 (Grad-CAM module, pre-flight, hand-check, figure) are not started as deliverables: the upsampling formula in the task does not reproduce the library output, and the task says to stop and ask. No `--split internal_test`, no test-set log row, no internal-test or official image or prediction file opened.

**Concepts.** A *counterfactual* changes one thing about an input and keeps the rest, so a change in the output is due to that thing. A *Wilson interval* is a 95% range for a share that stays usable when the count is 0.

**Done.** (0) Supplementary orientation verdicts and the A19 outcome recorded (verbatim in `configs/orientation_verdict.yaml`, copied by `--record`); the reviewed tile lists were not re-sampled or re-drawn; `configs/location.yaml` unchanged. (1) Frozen P3-CLS-006 loaded with the P3 evaluation's own loader, checkpoint hash equal to the evaluated one; identity check on fold-0 val. (2) A19 rotation counterfactual (run P5-XAI-001), inference only.

**Files.** `src/btmri/xai/{model_io,rotation_cf}.py`, `src/btmri/location/review.py`, `configs/{xai,orientation_verdict}.yaml`, `tests/{test_rotation_cf,test_xai_model_io,test_xai,test_location}.py`. Code commit `b724229`, made before the JSON files (`git_dirty: false`). `tests/test_xai.py` was added afterwards.

**Commands.** `python -m btmri.location.review --config configs/location.yaml --record`, `python -m btmri.xai.rotation_cf --config configs/xai.yaml`, `pytest -q`.

**Decisions used.** D-015 (A19), D-016, D-011 (A15), D-012, D-018 (A9); CLAUDE.md L1–L9.

### Orientation, primary + supplementary dev tiles

Image-level sample rate, not cluster-adjusted.

| plane | group | inconsistent / reviewed | Wilson 95% | unjudgeable | JSON |
|---|---|---|---|---|---|
| axial | tumor | 0/27 | [0.0000, 0.1246] | 0 | `reports/metrics/p5_orientation_review.json` → metrics.summary.planes.axial.tumor |
| axial | no-tumor | 0/9 | [0.0000, 0.2991] | 0 | `reports/metrics/p5_orientation_review.json` → metrics.summary.planes.axial.notumor |
| coronal | tumor | 0/63 | [0.0000, 0.0575] | 1 | `reports/metrics/p5_orientation_review.json` → metrics.summary.planes.coronal.tumor |
| coronal | no-tumor | 37/45 | [0.6867, 0.9071] | 0 | `reports/metrics/p5_orientation_review.json` → metrics.summary.planes.coronal.notumor |
| sagittal | tumor | 0/63 | [0.0000, 0.0575] | 0 | `reports/metrics/p5_orientation_review.json` → metrics.summary.planes.sagittal.tumor |
| sagittal | no-tumor | 41/45 | [0.7927, 0.9649] | 0 | `reports/metrics/p5_orientation_review.json` → metrics.summary.planes.sagittal.notumor |

Coronal tumor with the unjudgeable tile counted as inconsistent: 1/63, Wilson [0.0028, 0.0846] (`reports/metrics/p5_orientation_review.json` → metrics.summary.planes.coronal.tumor).

Outcome as recorded (`reports/metrics/p5_orientation_review.json` → metrics.escalation): Director decision A19 (2026-11-30 ~00:57): option A; tumor-only switch rule (> 10% of 63 → image-relative) not triggered in coronal (0/63, 1 unjudgeable) or sagittal (0/63); no-tumor orientation reported as a data-quality + source-cue finding.

### Identity check (fold-0 val, n = 784)

| comparison | value | JSON |
|---|---|---|
| max \|Δp\| vs saved logits (calibrated) | 0.00e+00 | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.identity_check |
| max \|Δp\| vs saved calibrated probabilities | 0.00e+00 | same |
| A15 decisions that differ | 0 | same |
| fp32 without autocast: max \|Δp\| vs P3-style inference | 0.3319 | same → fp32_without_autocast |
| fp32 without autocast: A15 decisions that differ | 4 | same → fp32_without_autocast |

The identity check uses the P3 evaluation's mixed-precision inference. Full precision, which the task requires for gradients, is **not** numerically the same model output; this is raised as an open question below.

### Rotation counterfactual, tumor images (n = 624; mean [95% cluster bootstrap])

| transform | ΔP(no tumor) | ΔP(true class) | ΔP(other two, summed) | flip to no tumor | flip to another type | concentration index | reading | JSON |
|---|---|---|---|---|---|---|---|---|
| identity | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 0.0000 [0.0000, 0.0000] (0/624) | 0.0000 [0.0000, 0.0000] (0/624) | — | undefined (no loss of true-class probability) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.identity.tumor |
| hflip | +0.0000 [-0.0008, +0.0011] | -0.0051 [-0.0107, -0.0002] | +0.0051 [+0.0006, +0.0104] | 0.0000 [0.0000, 0.0000] (0/624) | 0.0208 [0.0093, 0.0361] (13/624) | 0.004 [-0.567, 0.195] | not concentrated (generic out-of-distribution) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.hflip.tumor |
| rot90cw | +0.1567 [+0.1313, +0.1902] | -0.1726 [-0.2091, -0.1438] | +0.0159 [+0.0033, +0.0282] | 0.1234 [0.0929, 0.1635] (77/624) | 0.0272 [0.0157, 0.0421] (17/624) | 0.908 [0.844, 0.980] | concentrated on no-tumor (orientation-shortcut evidence) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.rot90cw.tumor |
| rot90ccw | +0.1215 [+0.1027, +0.1432] | -0.1416 [-0.1672, -0.1195] | +0.0201 [+0.0062, +0.0338] | 0.0817 [0.0581, 0.1127] (51/624) | 0.0353 [0.0188, 0.0565] (22/624) | 0.858 [0.777, 0.952] | concentrated on no-tumor (orientation-shortcut evidence) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.rot90ccw.tumor |
| rot180 | +0.0666 [+0.0513, +0.0847] | -0.0963 [-0.1244, -0.0664] | +0.0297 [+0.0079, +0.0483] | 0.0288 [0.0147, 0.0451] (18/624) | 0.0529 [0.0330, 0.0776] (33/624) | 0.691 [0.573, 0.890] | concentrated on no-tumor (orientation-shortcut evidence) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.rot180.tumor |
| vflip | +0.0641 [+0.0494, +0.0813] | -0.0918 [-0.1195, -0.0628] | +0.0277 [+0.0067, +0.0463] | 0.0224 [0.0097, 0.0370] (14/624) | 0.0561 [0.0361, 0.0826] (35/624) | 0.698 [0.578, 0.903] | concentrated on no-tumor (orientation-shortcut evidence) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.vflip.tumor |

### Rotation counterfactual, no-tumor images (n = 160)

| transform | ΔP(no tumor) | flip to tumor | JSON |
|---|---|---|---|
| identity | +0.0000 [+0.0000, +0.0000] | 0.0000 [0.0000, 0.0000] (0/157) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.identity.no_tumor |
| hflip | +0.0059 [-0.0001, +0.0154] | 0.0000 [0.0000, 0.0000] (0/157) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.hflip.no_tumor |
| rot90cw | -0.0199 [-0.0350, -0.0075] | 0.0127 [0.0000, 0.0323] (2/157) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.rot90cw.no_tumor |
| rot90ccw | -0.0215 [-0.0450, -0.0001] | 0.0255 [0.0000, 0.0529] (4/157) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.rot90ccw.no_tumor |
| rot180 | -0.0132 [-0.0305, +0.0017] | 0.0127 [0.0000, 0.0329] (2/157) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.rot180.no_tumor |
| vflip | -0.0078 [-0.0232, +0.0042] | 0.0064 [0.0000, 0.0204] (1/157) | `reports/metrics/p5_rotation_counterfactual_val.json` → metrics.transforms.vflip.no_tumor |

**Reading (pre-registered rule, val only).** For both 90° turns, the 180° turn and the vertical flip, the probability the true class loses goes mainly to "no tumor"; the rule reads this as concentrated (table above). The horizontal-flip control, seen in training, loses very little and not toward "no tumor". This agrees with the A19 source-cue finding. **Limit:** the test cannot tell an orientation cue apart from a model that sends any unfamiliar input to "no tumor"; the control is a familiar input, so it does not rule that out.

**Figure.** `reports/figures/p5_rotation_counterfactual_val.png`: per transform, probability changes and flip rates with 95% intervals, tumor and no-tumor images, fold-0 val, inference only.

**Local choices.**
- Transforms: horizontal flip as a control and both 90° directions added to A19's list (given in the task).
- Concentration index = ratio of the two means; "undefined" if the interval of mean(−ΔP(true)) includes 0 or lies below it; a resample with no loss counts as degenerate for the index.
- "Other two tumor classes" = their sum, so the three changes add to zero.
- Flips are counted against the original decision: tumor → no tumor or → a different type among images first called tumor; no tumor → tumor among images first called no tumor.
- Changes are measured against an untransformed pass of the same code; the `identity` transform is checked against it.
- Identity check compares with both `P3-CLS-006_val.parquet` (its `prob_*` columns are uncalibrated, so its logits are used) and `P3-CLS-006_val_a15.parquet` (calibrated probabilities and the A15 decision).
- "No test file opened" is enforced by a guard that raises on test-set file names under `data/` and `reports/` and on any image outside fold-0 val (`btmri.xai.model_io.val_only_guard`). It covers Python `open`, pandas readers and `cv2.imread`.
- `--record` now has a second stage (supplementary verdicts + summary) that never re-draws reviewed grids.

**Open questions (stop).**
1. **Upsampling definition.** `scale_cam_image(np.maximum(low, 0), (256, 256))` min-max scales at low resolution and then resizes. The library's `GradCAM(...)(input)` applies `scale_cam_image` once more after that. So the formula as written does not reproduce the library output; applying the library function twice does (`tests/test_xai.py`; diagnostic on all fold-0 val images in `logs/p5_gradcam_upsample_check.log`, not committed). Needs approval before the pre-flight.
2. **Precision.** Grad-CAM in fp32 explains a forward pass that differs from the evaluated mixed-precision one on a few decisions (identity-check table). Proposed: keep the target from the saved decision as specified, and report the count of images where the fp32 pass disagrees.

**Not changed.** `06_RUBRIC_MAP.md` (the Grad-CAM row stays Planned). T and the A15 rule unchanged. No training.

## 2026-11-30 — P5.4 (completion): Grad-CAM module and val pre-flight; pre-registered precision rule FAILED

**Status: steps 3–6 done. Precision rule FAILED on layer4 → "STOP and ask". No `--split internal_test`, no test-set log row, no internal-test or official image or prediction file opened.**

**Concepts.** *Grad-CAM* weights a layer's feature maps by how strongly each pushes the chosen class score and adds them: a coarse "where did the evidence come from" map. *bf16* and *fp32* are 16-bit and 32-bit number formats; the evaluation ran in bf16, which rounds more. *Spearman correlation* compares the rank order of two maps (1 = same order).

**Answers applied.**
- A1: `up = scale_cam_image(scale_cam_image(np.maximum(low, 0), (256, 256)))` (reason in the `btmri.xai.gradcam.upsample` docstring).
- A2: fp32 maps primary; target = A15 decision from the saved P3 predictions; bf16 maps computed for the pre-registered check.
- A3: batch size 16.

**Library equality.** Max |difference| 0.0e+00 over 784 images, both layers, both precisions (tolerance 1e-05; `reports/metrics/P5-XAI-002.json` → metrics.library_equality). Layer shapes 8×8 (layer4) and 16×16 (layer3) are asserted on every batch.

**Pre-registered equivalence rule (fp32 vs bf16, all 784 val images).** Condition: median Spearman ≥ 0.90 AND argmax within 15 px on ≥ 0.95 of images, for layer4. Result: median 0.9727 (met), share 0.8635 (**not met**) → **STOP and ask**.

| layer | median Spearman | argmax within 15 px | Spearman undefined | all-zero maps fp32 / bf16 | JSON |
|---|---|---|---|---|---|
| layer4 | 0.9727 | 677/784 = 0.8635 | 0 | 0 / 0 | `reports/metrics/P5-XAI-002.json` → metrics.equivalence.layers.layer4 |
| layer3 | 0.7647 | 364/784 = 0.4643 | 11 | 5 / 9 | `reports/metrics/P5-XAI-002.json` → metrics.equivalence.layers.layer3 |

**Where the layer4 argmax points differ** (descriptive, added after the outcome was seen, no ground truth, rule unchanged):
- share at distance 0: 0.7589; within 32 px (one cell of the 8×8 map): 0.9643; within 64 px: 0.9923 (`reports/metrics/P5-XAI-002.json` → metrics.equivalence.descriptive_after_outcome.layers.layer4.share_within_px);
- 107 images farther than 15 px; at the bf16 maximum their fp32 map has median value 0.952 (10th percentile 0.867) on a 0–1 scale, i.e. mostly two nearly equal cells swapping places (`reports/metrics/P5-XAI-002.json` → metrics.equivalence.descriptive_after_outcome.layers.layer4.a_value_at_b_argmax);
- tumor images alone also miss the bar: 0.8590 (n = 624; `reports/metrics/P5-XAI-002.json` → metrics.equivalence.descriptive_after_outcome.layers.layer4.per_group.tumor).

**Decisions: fp32 pass vs saved (evaluated) A15 decision:** 4 differ (expected 4); max |ΔP(tumor)| 0.1490 (`reports/metrics/P5-XAI-002.json` → metrics.fp32_vs_saved_decision). The bf16 gradient pass: 0 differ, max |ΔP(tumor)| 0.0057 (`reports/metrics/P5-XAI-002.json` → metrics.bf16_vs_saved_decision).

| image | true | saved decision | fp32 decision | P(tumor) saved | P(tumor) fp32 | JSON |
|---|---|---|---|---|---|---|
| brisc2025_train_00433_gl_co_t1.jpg | gl | gl | me | 0.9918 | 0.9946 | `reports/metrics/P5-XAI-002.json` → metrics.fp32_vs_saved_decision.images |
| brisc2025_train_01968_me_co_t1.jpg | me | gl | me | 0.9956 | 0.9962 | `reports/metrics/P5-XAI-002.json` → metrics.fp32_vs_saved_decision.images |
| brisc2025_train_02779_no_ax_t1.jpg | no | no | gl | 0.4560 | 0.6049 | `reports/metrics/P5-XAI-002.json` → metrics.fp32_vs_saved_decision.images |
| brisc2025_train_03499_no_sa_t1.jpg | no | no | pi | 0.4688 | 0.5731 | `reports/metrics/P5-XAI-002.json` → metrics.fp32_vs_saved_decision.images |

**Cost.** Loop 21.7 s (both precisions, both layers); peak GPU memory allocated 2149 MiB; ETA for 979 internal-test images 15.6 s plus model loading (`reports/metrics/P5-XAI-002.json` → metrics.runtime, `reports/metrics/P5-XAI-002.json` → metrics.eta_internal_test). Maps file 1.88 MB (`reports/metrics/P5-XAI-002.json` → metrics.npz_bytes).

**Hand-check** (`reports/metrics/p5_gradcam_handcheck_val.json`): `brisc2025_train_00001_gl_ax_t1.jpg`, layer4, target gl; after ReLU min 0.0000, max 0.1904; up-map argmax (175, 144), plain numpy (175, 144); points (x,y), library way vs plain numpy: (0,0) 0.002794 vs 0.002794 (diff -3.0e-10), (16,16) 0.003350 vs 0.003350 (diff -5.3e-10), (128,128) 0.500177 vs 0.500177 (diff -7.5e-08), (240,240) 0.000000 vs 0.000000 (diff 0.0e+00); largest difference over the whole map 1.9e-07.

**Figure.** `reports/figures/p5_gradcam_val_preflight.png`: pre-flight overlays for 12 val tumor (4 per class) and 4 val no-tumor images, layer4 block and layer3 block, with expert tumor mask and head mask outlines (fold-0 val; illustration, not a score).

**Builder observations (visual, not measured).**
- The head-mask outline often sits a few pixels outside the visible head: the mask is the non-zero area, which includes P2's 10 px zeroing margin. This matters for the planned "brain edge ring" on no-tumor images.
- Several layer3 maps put weight on the image border or the zeroed background.

**Files.** `src/btmri/xai/{gradcam,run,val_report}.py`, `configs/xai.yaml`, `tests/test_xai.py`, `Makefile` (`make xai`, val only), `reports/metrics/{P5-XAI-002,p5_gradcam_handcheck_val}.json`, `reports/predictions/P5-XAI-002_val_cam.npz`, the figure. Code committed before the JSON files (`git_hash` 37a42fd, `git_dirty: false`).

**Commands.** `make xai` (= `python -m btmri.xai.run --config configs/xai.yaml --split val`), `pytest -q`.

**Decisions used.** D-016, D-011 (A15), D-015 (A19), D-018; CLAUDE.md L1, L5, L9.

**Local choices.**
- Test-set gate key `P3-CLS-006 · gradcam` (separate from the classification evaluation's row); test run ID `P5-XAI-003`; the CLI also refuses the test run unless this pre-flight passed with the same checkpoint and library version. As it stands, the test run is therefore refused.
- Undefined Spearman (a constant map) is counted and left out of the median; argmax: two all-zero maps count as agreeing, exactly one as not. No layer4 map was all zero, so neither choice affects the rule.
- "Within 15 px" = Euclidean distance ≤ 15 between the first maxima in row-major order.
- One forward and backward pass per layer and precision. The library calls `backward` inside its own forward, so the bf16 backward also runs under autocast.
- The float32 cast uses the library's `reshape_transform` hook; a subclass keeps the pre-ReLU map. The installed library is not modified. Its `with` block is not used because it swallows `IndexError`.
- Figure: viridis, alpha 0.4, one row per true class.
- Added the descriptive breakdown above after the first run, then re-ran: maps and rule numbers were identical to the first run (compared against a temporary copy, not committed).

**Problems and fixes.** The bf16 unit test failed on CPU (oneDNN has no bf16 backward on this processor): oneDNN is switched off inside that one test. The figure legend overlapped the last row: moved below.

**Open question (stop).** Which maps does the test run save and score, now that the rule did not pass? See the P5.4 QUESTION block.

**Not changed.** `06_RUBRIC_MAP.md` (the Grad-CAM row stays Planned: no evaluation yet). T, the A15 rule, `configs/location.yaml`.

## 2026-11-30 — P5.5: the one `--final` Grad-CAM run, metrics vs baselines, no-tumor attention

**Status: DONE.**

**SUB-DIRECTOR DECISION (2026-11-30 ~01:45, before any test scoring; verbatim):**

> "The A2 fp32/bf16 equivalence rule failed on val (layer4 median Spearman 0.9727 ≥ 0.90; argmax within 15 px 0.8635 < 0.95). Primary maps = bf16 under P3's autocast, because they reproduce the evaluated model's decisions (val: 0/784 differ; fp32: 4/784). fp32 maps are saved and scored as a labelled secondary row. No pointing-game or energy score had been computed under either precision when this was decided."

**Done.** (1) The test path now computes bf16 (primary) and fp32 (secondary) maps; the "refuse if the rule failed" guard was replaced by a guard that the decision is recorded (`configs/xai.yaml` → gradcam.precision_decision); checkpoint and library guards kept. (2) One `--final` run, P5-XAI-003. (3) Scoring against three baselines (`btmri.xai.evaluate`), first on val, then internal-test. (4) No-tumor attention (`btmri.xai.notumor`). (5) Three figures (`btmri.xai.figures`).

**Concepts.** The *pointing game* asks whether the map's brightest pixel is on the tumor. *Energy in mask* is the part of the map's total weight that lies on the tumor. A *baseline* is a guess that never looks at the model (the middle of the head, or weight spread evenly), so a map is only informative where it beats it. A *paired difference* compares both on the same image.

**LEAKAGE note.** One logged `--final` XAI run (test-set log: `P3-CLS-006 · gradcam`, internal_test, P5-XAI-003). Everything after it reads the saved npz and saved P3 predictions; scoring refuses to construct a torch module. Nothing was tuned, chosen or changed on internal-test results; definitions were fixed in the task before any score existed.

**Order of runs** (code committed before each): `2e571c7` test path → dry run of that path on fold-0 val with log and outputs in a scratch folder (its maps equal the saved val maps) → P5-XAI-003 → `cc5189a` scoring code → val rehearsal (`8e83b09`) → internal-test scoring and no-tumor analysis with the same code → `fa88bb0` figure code → figures.

**Files.** `src/btmri/xai/{run,evaluate,notumor,figures}.py`, `configs/xai.yaml`, `tests/{test_xai,test_xai_eval}.py`.

**Commands.** `python -m btmri.xai.run --split internal_test --final` (once), `python -m btmri.xai.evaluate --split val`, `... --split internal_test`, `python -m btmri.xai.notumor`, `python -m btmri.xai.figures`, `pytest -q`.

**Decisions used.** D-016, D-015 (A19), D-011 (A15), D-012, D-018 (A9), D-019; CLAUDE.md L1, L5, L8, L9.

### Integrity of the run

| item | value | JSON |
|---|---|---|
| images | 979 | `reports/metrics/P5-XAI-003.json` → metrics.n |
| bf16 pass vs saved A15 decision: differ | 0 (max \|ΔP(tumor)\| 0.0049) | `reports/metrics/P5-XAI-003.json` → metrics.bf16_vs_saved_decision |
| fp32 pass vs saved A15 decision: differ | 7 (max \|ΔP(tumor)\| 0.1120) | `reports/metrics/P5-XAI-003.json` → metrics.fp32_vs_saved_decision |
| library equality, max \|difference\| (2 layers × 2 precisions) | 0.0e+00 (tolerance 1e-05) | `reports/metrics/P5-XAI-003.json` → metrics.library_equality |
| all-zero maps | fp32_layer4 0, fp32_layer3 13, bf16_layer4 0, bf16_layer3 13 | `reports/metrics/P5-XAI-003.json` → metrics.n_all_zero |
| loop time / peak GPU memory | 26.9 s / 2149 MiB | `reports/metrics/P5-XAI-003.json` → metrics.runtime |
| maps file | 2,340,500 bytes | `reports/metrics/P5-XAI-003.json` → metrics.npz_bytes |

fp32 disagreements:

| image | true | saved decision | fp32 decision | P(tumor) saved | P(tumor) fp32 | JSON |
|---|---|---|---|---|---|---|
| brisc2025_train_00347_gl_ax_t1.jpg | gl | gl | me | 0.7922 | 0.8464 | `reports/metrics/P5-XAI-003.json` → metrics.fp32_vs_saved_decision.images |
| brisc2025_train_01259_me_ax_t1.jpg | me | gl | me | 0.9693 | 0.9719 | `reports/metrics/P5-XAI-003.json` → metrics.fp32_vs_saved_decision.images |
| brisc2025_train_01604_me_co_t1.jpg | me | pi | me | 0.9891 | 0.9924 | `reports/metrics/P5-XAI-003.json` → metrics.fp32_vs_saved_decision.images |
| brisc2025_train_03809_pi_ax_t1.jpg | pi | me | pi | 0.9956 | 0.9956 | `reports/metrics/P5-XAI-003.json` → metrics.fp32_vs_saved_decision.images |
| brisc2025_train_03844_pi_ax_t1.jpg | pi | gl | pi | 0.9945 | 0.9934 | `reports/metrics/P5-XAI-003.json` → metrics.fp32_vs_saved_decision.images |
| brisc2025_train_04072_pi_co_t1.jpg | pi | me | pi | 0.9910 | 0.9920 | `reports/metrics/P5-XAI-003.json` → metrics.fp32_vs_saved_decision.images |
| brisc2025_train_04190_pi_co_t1.jpg | pi | me | pi | 0.9867 | 0.9908 | `reports/metrics/P5-XAI-003.json` → metrics.fp32_vs_saved_decision.images |

### Primary row (layer4, bf16): Grad-CAM vs baselines, internal-test tumor images

779 tumor images: 751 correct, 28 misclassified (2 of them called no tumor) (`reports/metrics/p5_gradcam_eval.json` → metrics.population). Means with 95% cluster bootstrap (split_group, 1,000, seed 42). Gaussian σ = 0.5 r_eq; its pointing values equal the centre point's (same peak; 0 images have the centroid outside the head mask). A point has no energy (—).

| group (n) | metric | Grad-CAM | centre point | centred Gaussian | uniform | CAM − centre | CAM − Gaussian | CAM − uniform | JSON |
|---|---|---|---|---|---|---|---|---|---|
| all (779) | pointing_strict | 0.304 [0.262, 0.349] | 0.151 [0.096, 0.210] | 0.151 [0.096, 0.210] | 0.029 [0.026, 0.032] | +0.153 [+0.080, +0.229] | +0.153 [+0.080, +0.229] | +0.275 [+0.234, +0.319] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.overall |
| all (779) | pointing_15px | 0.610 [0.563, 0.657] | 0.448 [0.389, 0.508] | 0.448 [0.389, 0.508] | 0.087 [0.082, 0.092] | +0.162 [+0.084, +0.234] | +0.162 [+0.084, +0.234] | +0.523 [+0.476, +0.569] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.overall |
| all (779) | energy | 0.118 [0.106, 0.132] | — | 0.045 [0.041, 0.049] | 0.029 [0.026, 0.032] | — | +0.073 [+0.064, +0.084] | +0.089 [+0.079, +0.101] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.overall |
| all correct (751) | pointing_strict | 0.306 [0.264, 0.352] | 0.153 [0.101, 0.210] | 0.153 [0.101, 0.210] | 0.029 [0.026, 0.032] | +0.153 [+0.081, +0.225] | +0.153 [+0.081, +0.225] | +0.277 [+0.237, +0.322] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.correct |
| all correct (751) | pointing_15px | 0.613 [0.568, 0.655] | 0.445 [0.383, 0.505] | 0.445 [0.383, 0.505] | 0.086 [0.081, 0.092] | +0.168 [+0.094, +0.243] | +0.168 [+0.094, +0.243] | +0.526 [+0.482, +0.567] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.correct |
| all correct (751) | energy | 0.119 [0.106, 0.132] | — | 0.045 [0.040, 0.049] | 0.029 [0.026, 0.032] | — | +0.074 [+0.064, +0.085] | +0.090 [+0.080, +0.101] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.correct |
| all misclassified (28) | pointing_strict | 0.250 [0.071, 0.445] | 0.107 [0.000, 0.241] | 0.107 [0.000, 0.241] | 0.032 [0.024, 0.043] | +0.143 [+0.000, +0.308] | +0.143 [+0.000, +0.308] | +0.218 [+0.038, +0.418] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.misclassified |
| all misclassified (28) | pointing_15px | 0.536 [0.310, 0.731] | 0.536 [0.276, 0.760] | 0.536 [0.276, 0.760] | 0.093 [0.077, 0.113] | +0.000 [-0.280, +0.308] | +0.000 [-0.280, +0.308] | +0.442 [+0.209, +0.645] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.misclassified |
| all misclassified (28) | energy | 0.096 [0.067, 0.128] | — | 0.051 [0.038, 0.066] | 0.032 [0.024, 0.043] | — | +0.046 [+0.015, +0.077] | +0.064 [+0.035, +0.096] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.misclassified |
| glioma correct (221) | pointing_strict | 0.217 [0.163, 0.280] | 0.077 [0.041, 0.120] | 0.077 [0.041, 0.120] | 0.038 [0.033, 0.045] | +0.140 [+0.067, +0.216] | +0.140 [+0.067, +0.216] | +0.179 [+0.126, +0.241] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.gl_correct |
| glioma correct (221) | pointing_15px | 0.462 [0.387, 0.536] | 0.308 [0.234, 0.386] | 0.308 [0.234, 0.386] | 0.106 [0.096, 0.118] | +0.154 [+0.038, +0.261] | +0.154 [+0.038, +0.261] | +0.355 [+0.287, +0.428] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.gl_correct |
| glioma correct (221) | energy | 0.099 [0.085, 0.114] | — | 0.056 [0.047, 0.066] | 0.038 [0.033, 0.045] | — | +0.042 [+0.034, +0.052] | +0.060 [+0.050, +0.072] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.gl_correct |
| glioma misclassified (8) | pointing_strict | 0.250 [0.000, 0.625] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.035 [0.018, 0.051] | +0.250 [+0.000, +0.625] | +0.250 [+0.000, +0.625] | +0.215 [-0.048, +0.589] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.gl_misclassified |
| glioma misclassified (8) | pointing_15px | 0.375 [0.000, 0.857] | 0.125 [0.000, 0.429] | 0.125 [0.000, 0.429] | 0.096 [0.068, 0.122] | +0.250 [-0.250, +0.715] | +0.250 [-0.250, +0.715] | +0.279 [-0.095, +0.771] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.gl_misclassified |
| glioma misclassified (8) | energy | 0.092 [0.048, 0.141] | — | 0.046 [0.025, 0.069] | 0.035 [0.018, 0.051] | — | +0.046 [-0.007, +0.104] | +0.057 [+0.013, +0.112] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.gl_misclassified |
| meningioma correct (247) | pointing_strict | 0.543 [0.452, 0.624] | 0.045 [0.013, 0.088] | 0.045 [0.013, 0.088] | 0.036 [0.031, 0.042] | +0.498 [+0.415, +0.584] | +0.498 [+0.415, +0.584] | +0.506 [+0.418, +0.586] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.me_correct |
| meningioma correct (247) | pointing_15px | 0.830 [0.771, 0.884] | 0.219 [0.151, 0.289] | 0.219 [0.151, 0.289] | 0.099 [0.090, 0.108] | +0.611 [+0.527, +0.693] | +0.611 [+0.527, +0.693] | +0.731 [+0.676, +0.782] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.me_correct |
| meningioma correct (247) | energy | 0.202 [0.178, 0.227] | — | 0.049 [0.041, 0.057] | 0.036 [0.031, 0.042] | — | +0.153 [+0.136, +0.170] | +0.166 [+0.147, +0.186] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.me_correct |
| meningioma misclassified (14) | pointing_strict | 0.143 [0.000, 0.357] | 0.071 [0.000, 0.273] | 0.071 [0.000, 0.273] | 0.037 [0.023, 0.053] | +0.071 [-0.167, +0.308] | +0.071 [-0.167, +0.308] | +0.106 [-0.048, +0.325] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.me_misclassified |
| meningioma misclassified (14) | pointing_15px | 0.571 [0.250, 0.846] | 0.714 [0.364, 1.000] | 0.714 [0.364, 1.000] | 0.105 [0.079, 0.137] | -0.143 [-0.615, +0.385] | -0.143 [-0.615, +0.385] | +0.466 [+0.128, +0.749] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.me_misclassified |
| meningioma misclassified (14) | energy | 0.083 [0.053, 0.124] | — | 0.059 [0.037, 0.086] | 0.037 [0.023, 0.053] | — | +0.025 [-0.008, +0.053] | +0.046 [+0.018, +0.078] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.me_misclassified |
| pituitary correct (283) | pointing_strict | 0.170 [0.121, 0.225] | 0.307 [0.181, 0.443] | 0.307 [0.181, 0.443] | 0.015 [0.012, 0.017] | -0.138 [-0.263, -0.018] | -0.138 [-0.263, -0.018] | +0.155 [+0.106, +0.209] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.pi_correct |
| pituitary correct (283) | pointing_15px | 0.541 [0.451, 0.629] | 0.749 [0.646, 0.847] | 0.749 [0.646, 0.847] | 0.060 [0.055, 0.065] | -0.208 [-0.322, -0.101] | -0.208 [-0.322, -0.101] | +0.480 [+0.393, +0.563] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.pi_correct |
| pituitary correct (283) | energy | 0.061 [0.052, 0.072] | — | 0.032 [0.027, 0.037] | 0.015 [0.012, 0.017] | — | +0.030 [+0.025, +0.036] | +0.047 [+0.039, +0.055] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.pi_correct |
| pituitary misclassified (6) | pointing_strict | 0.500 [0.000, 0.875] | 0.333 [0.000, 0.667] | 0.333 [0.000, 0.667] | 0.017 [0.007, 0.025] | +0.167 [+0.000, +0.375] | +0.167 [+0.000, +0.375] | +0.483 [-0.008, +0.851] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.pi_misclassified |
| pituitary misclassified (6) | pointing_15px | 0.667 [0.200, 1.000] | 0.667 [0.200, 1.000] | 0.667 [0.200, 1.000] | 0.063 [0.042, 0.078] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.604 [+0.147, +0.931] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.pi_misclassified |
| pituitary misclassified (6) | energy | 0.131 [0.028, 0.211] | — | 0.038 [0.015, 0.056] | 0.017 [0.007, 0.025] | — | +0.093 [+0.012, +0.158] | +0.114 [+0.020, +0.187] | `reports/metrics/p5_gradcam_eval.json` → metrics.headline.groups.pi_misclassified |

**Flag "CAM does not beat uniform on energy-in-mask": not raised** (overall paired difference +0.0890 [+0.0791, +0.1008]; `reports/metrics/p5_gradcam_eval.json` → metrics.flags). Median per-image ratio CAM energy / uniform energy: 4.09 [3.83, 4.41] (`reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.overall). Tied maxima: 0; all-zero maps: 0 (same).

### Primary row by class, plane and tumor size (all tumor images, correct and misclassified together)

| group (n) | pointing strict | pointing 15 px | energy | strict: CAM − centre | 15 px: CAM − centre | energy: CAM − Gaussian | energy: CAM − uniform | JSON |
|---|---|---|---|---|---|---|---|---|
| glioma (229) | 0.218 | 0.459 | 0.099 | +0.144 [+0.076, +0.209] | +0.157 [+0.055, +0.252] | +0.042 [+0.034, +0.052] | +0.060 [+0.050, +0.071] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.per_class.gl |
| meningioma (261) | 0.521 | 0.816 | 0.196 | +0.475 [+0.393, +0.555] | +0.571 [+0.474, +0.665] | +0.146 [+0.129, +0.163] | +0.159 [+0.141, +0.178] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.per_class.me |
| pituitary (289) | 0.176 | 0.543 | 0.063 | -0.131 [-0.260, -0.017] | -0.204 [-0.319, -0.099] | +0.031 [+0.025, +0.038] | +0.048 [+0.040, +0.057] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.per_class.pi |
| axial (248) | 0.319 | 0.536 | 0.130 | +0.278 [+0.198, +0.370] | +0.169 [+0.014, +0.314] | +0.072 [+0.048, +0.100] | +0.092 [+0.067, +0.123] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.per_plane.axial |
| coronal (288) | 0.333 | 0.712 | 0.122 | -0.014 [-0.144, +0.134] | +0.163 [+0.064, +0.273] | +0.079 [+0.067, +0.093] | +0.095 [+0.083, +0.108] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.per_plane.coronal |
| sagittal (243) | 0.255 | 0.564 | 0.100 | +0.222 [+0.157, +0.290] | +0.152 [+0.019, +0.295] | +0.067 [+0.054, +0.082] | +0.079 [+0.066, +0.094] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.per_plane.sagittal |
| small (≤ 693 px) (266) | 0.102 | 0.455 | 0.037 | -0.004 [-0.089, +0.078] | +0.008 [-0.099, +0.129] | +0.021 [+0.017, +0.024] | +0.028 [+0.024, +0.032] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.per_size_tertile.small |
| medium (694–1485 px) (259) | 0.286 | 0.602 | 0.099 | +0.073 [-0.038, +0.188] | +0.031 [-0.071, +0.142] | +0.062 [+0.053, +0.070] | +0.078 [+0.070, +0.086] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.per_size_tertile.medium |
| large (> 1485 px) (254) | 0.535 | 0.780 | 0.222 | +0.398 [+0.295, +0.488] | +0.457 [+0.350, +0.560] | +0.139 [+0.119, +0.158] | +0.164 [+0.143, +0.183] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.per_size_tertile.large |

### Secondary rows and Gaussian sensitivity (all tumor images)

| row | pointing strict | pointing 15 px | energy | strict: CAM − centre | 15 px: CAM − centre | energy: CAM − uniform | all-zero / tied | JSON |
|---|---|---|---|---|---|---|---|---|
| layer4_bf16 (primary) | 0.304 [0.262, 0.349] | 0.610 [0.563, 0.657] | 0.118 [0.106, 0.132] | +0.153 [+0.080, +0.229] | +0.162 [+0.084, +0.234] | +0.089 [+0.079, +0.101] | 0 / 0 | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.overall |
| layer4_fp32 (secondary) | 0.294 [0.255, 0.337] | 0.616 [0.571, 0.663] | 0.117 [0.105, 0.131] | +0.142 [+0.073, +0.218] | +0.168 [+0.094, +0.241] | +0.088 [+0.078, +0.100] | 0 / 0 | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_fp32.overall |
| layer3_bf16 (secondary; precision-unstable on val: median Spearman 0.76) | 0.228 [0.194, 0.268] | 0.317 [0.276, 0.361] | 0.079 [0.067, 0.091] | +0.077 [+0.002, +0.148] | -0.131 [-0.209, -0.043] | +0.050 [+0.040, +0.060] | 1 / 50 | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer3_bf16.overall |
| layer3_fp32 (secondary; precision-unstable on val: median Spearman 0.76) | 0.214 [0.180, 0.253] | 0.306 [0.267, 0.351] | 0.076 [0.065, 0.089] | +0.063 [-0.012, +0.138] | -0.142 [-0.221, -0.053] | +0.047 [+0.037, +0.058] | 0 / 48 | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer3_fp32.overall |

| Gaussian σ | baseline energy | CAM − Gaussian (energy) | JSON |
|---|---|---|---|
| 0.25 r_eq | 0.077 [0.069, 0.085] | +0.040 [+0.028, +0.053] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.overall |
| 0.5 r_eq | 0.045 [0.041, 0.049] | +0.073 [+0.064, +0.084] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.overall |
| 1.0 r_eq | 0.033 [0.030, 0.036] | +0.085 [+0.075, +0.096] | `reports/metrics/p5_gradcam_eval.json` → metrics.rows.layer4_bf16.overall |

Dev rehearsal (nothing chosen from it): val overall pointing strict 0.280, 15 px 0.593, energy 0.114 (n = 624, `reports/metrics/p5_gradcam_eval_val.json`); internal-test 0.304, 0.610, 0.118 (n = 779, `reports/metrics/p5_gradcam_eval.json`).

### No-tumor attention (layer4, bf16, ring = 0.10 r_eq)

Regions: **head interior / head-edge ring / zeroed background**. Note: the head mask is the non-zero area of the processed image: it includes P2's unzeroed 10-px margin and the scalp/skull (no skull stripping) (`reports/metrics/p5_notumor_attention.json` → metrics.regions).

Energy share (area share of the same region, i.e. what a uniform map would give):

| group (n) | head interior | head-edge ring | zeroed background | ring + background [95% CI] | inside tumor mask | mean ring width, px | JSON |
|---|---|---|---|---|---|---|---|
| no tumor (200) | 0.9294 (0.5308) | 0.0370 (0.1406) | 0.0335 (0.3287) | 0.0706 [0.0640, 0.0783] (0.4692) | — | 11.8 | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer4_bf16.ring.0.10.no_tumor |
| tumor (779) | 0.9750 (0.6163) | 0.0164 (0.1507) | 0.0086 (0.2329) | 0.0250 [0.0237, 0.0265] (0.3837) | 0.1178 (0.0218) | 12.6 | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer4_bf16.ring.0.10.tumor |
| no tumor, axial (63) | 0.9507 (0.5676) | 0.0287 (0.1425) | 0.0206 (0.2899) | 0.0493 [0.0410, 0.0597] (0.4324) | — | 12.1 | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer4_bf16.ring.0.10.no_tumor_per_plane.axial |
| no tumor, coronal (61) | 0.8743 (0.4025) | 0.0571 (0.1122) | 0.0686 (0.4853) | 0.1257 [0.1168, 0.1339] (0.5975) | — | 10.3 | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer4_bf16.ring.0.10.no_tumor_per_plane.coronal |
| no tumor, sagittal (76) | 0.9560 (0.6032) | 0.0278 (0.1617) | 0.0161 (0.2351) | 0.0440 [0.0409, 0.0475] (0.3968) | — | 12.6 | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer4_bf16.ring.0.10.no_tumor_per_plane.sagittal |

| row, ring f | no tumor: ring + background energy (area) | tumor: ring + background energy (area) | no tumor − tumor, energy | no tumor − tumor, area | n no tumor / tumor (all-zero left out) | JSON |
|---|---|---|---|---|---|---|
| layer4_bf16 (primary), 0.05 | 0.0497 (0.4006) | 0.0154 (0.3081) | +0.0343 [+0.0290, +0.0408] | +0.0926 [+0.0721, +0.1145] | 200 / 779 (0 / 0) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer4_bf16.ring.0.05 |
| layer4_bf16 (primary), 0.10 | 0.0706 (0.4692) | 0.0250 (0.3837) | +0.0455 [+0.0386, +0.0539] | +0.0856 [+0.0671, +0.1055] | 200 / 779 (0 / 0) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer4_bf16.ring.0.10 |
| layer4_bf16 (primary), 0.15 | 0.0973 (0.5327) | 0.0389 (0.4547) | +0.0583 [+0.0495, +0.0688] | +0.0780 [+0.0616, +0.0961] | 200 / 779 (0 / 0) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer4_bf16.ring.0.15 |
| layer4_fp32 (secondary), 0.05 | 0.0502 (0.4006) | 0.0159 (0.3081) | +0.0343 [+0.0287, +0.0409] | +0.0926 [+0.0721, +0.1145] | 200 / 779 (0 / 0) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer4_fp32.ring.0.05 |
| layer4_fp32 (secondary), 0.10 | 0.0717 (0.4692) | 0.0259 (0.3837) | +0.0458 [+0.0386, +0.0543] | +0.0856 [+0.0671, +0.1055] | 200 / 779 (0 / 0) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer4_fp32.ring.0.10 |
| layer4_fp32 (secondary), 0.15 | 0.0994 (0.5327) | 0.0404 (0.4547) | +0.0590 [+0.0502, +0.0698] | +0.0780 [+0.0616, +0.0961] | 200 / 779 (0 / 0) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer4_fp32.ring.0.15 |
| layer3_bf16 (secondary; precision-unstable on val: median Spearman 0.76), 0.05 | 0.2090 (0.3963) | 0.0865 (0.3081) | +0.1226 [+0.0748, +0.1737] | +0.0881 [+0.0675, +0.1092] | 188 / 778 (12 / 1) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer3_bf16.ring.0.05 |
| layer3_bf16 (secondary; precision-unstable on val: median Spearman 0.76), 0.10 | 0.2666 (0.4653) | 0.1321 (0.3837) | +0.1346 [+0.0788, +0.1944] | +0.0816 [+0.0633, +0.1007] | 188 / 778 (12 / 1) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer3_bf16.ring.0.10 |
| layer3_bf16 (secondary; precision-unstable on val: median Spearman 0.76), 0.15 | 0.3273 (0.5292) | 0.1911 (0.4548) | +0.1363 [+0.0756, +0.2031] | +0.0744 [+0.0579, +0.0919] | 188 / 778 (12 / 1) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer3_bf16.ring.0.15 |
| layer3_fp32 (secondary; precision-unstable on val: median Spearman 0.76), 0.05 | 0.1838 (0.3990) | 0.0908 (0.3081) | +0.0930 [+0.0521, +0.1356] | +0.0909 [+0.0710, +0.1116] | 187 / 779 (13 / 0) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer3_fp32.ring.0.05 |
| layer3_fp32 (secondary; precision-unstable on val: median Spearman 0.76), 0.10 | 0.2382 (0.4679) | 0.1368 (0.3837) | +0.1013 [+0.0536, +0.1517] | +0.0842 [+0.0662, +0.1031] | 187 / 779 (13 / 0) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer3_fp32.ring.0.10 |
| layer3_fp32 (secondary; precision-unstable on val: median Spearman 0.76), 0.15 | 0.2960 (0.5316) | 0.1953 (0.4547) | +0.1007 [+0.0482, +0.1564] | +0.0769 [+0.0608, +0.0940] | 187 / 779 (13 / 0) | `reports/metrics/p5_notumor_attention.json` → metrics.rows.layer3_fp32.ring.0.15 |

**Flag "no-tumor attention mostly outside the head interior": not raised** (primary no-tumor ring + background share 0.0706 [0.0640, 0.0783], threshold 0.50; `reports/metrics/p5_notumor_attention.json` → metrics.flags).

### Specificity and sensitivity by plane (saved P3-CLS-006 internal-test predictions; no new pass)

| rule | measure | plane | k/n | rate | Wilson 95% | cluster bootstrap 95% | JSON |
|---|---|---|---|---|---|---|---|
| A15 | no tumor specificity | overall | 199/200 | 0.9950 | [0.9722, 0.9991] | [0.9840, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.a15.no_tumor_specificity.overall |
| A15 | no tumor specificity | axial | 62/63 | 0.9841 | [0.9154, 0.9972] | [0.9434, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.a15.no_tumor_specificity.axial |
| A15 | no tumor specificity | coronal | 61/61 | 1.0000 | [0.9408, 1.0000] | [1.0000, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.a15.no_tumor_specificity.coronal |
| A15 | no tumor specificity | sagittal | 76/76 | 1.0000 | [0.9519, 1.0000] | [1.0000, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.a15.no_tumor_specificity.sagittal |
| A15 | tumor sensitivity | overall | 777/779 | 0.9974 | [0.9907, 0.9993] | [0.9933, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.a15.tumor_sensitivity.overall |
| A15 | tumor sensitivity | axial | 246/248 | 0.9919 | [0.9711, 0.9978] | [0.9789, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.a15.tumor_sensitivity.axial |
| A15 | tumor sensitivity | coronal | 288/288 | 1.0000 | [0.9868, 1.0000] | [1.0000, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.a15.tumor_sensitivity.coronal |
| A15 | tumor sensitivity | sagittal | 243/243 | 1.0000 | [0.9844, 1.0000] | [1.0000, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.a15.tumor_sensitivity.sagittal |
| plain argmax | no tumor specificity | overall | 199/200 | 0.9950 | [0.9722, 0.9991] | [0.9840, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.argmax.no_tumor_specificity.overall |
| plain argmax | no tumor specificity | axial | 62/63 | 0.9841 | [0.9154, 0.9972] | [0.9434, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.argmax.no_tumor_specificity.axial |
| plain argmax | no tumor specificity | coronal | 61/61 | 1.0000 | [0.9408, 1.0000] | [1.0000, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.argmax.no_tumor_specificity.coronal |
| plain argmax | no tumor specificity | sagittal | 76/76 | 1.0000 | [0.9519, 1.0000] | [1.0000, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.argmax.no_tumor_specificity.sagittal |
| plain argmax | tumor sensitivity | overall | 777/779 | 0.9974 | [0.9907, 0.9993] | [0.9933, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.argmax.tumor_sensitivity.overall |
| plain argmax | tumor sensitivity | axial | 246/248 | 0.9919 | [0.9711, 0.9978] | [0.9789, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.argmax.tumor_sensitivity.axial |
| plain argmax | tumor sensitivity | coronal | 288/288 | 1.0000 | [0.9868, 1.0000] | [1.0000, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.argmax.tumor_sensitivity.coronal |
| plain argmax | tumor sensitivity | sagittal | 243/243 | 1.0000 | [0.9844, 1.0000] | [1.0000, 1.0000] | `reports/metrics/p5_notumor_attention.json` → metrics.specificity_by_plane.argmax.tumor_sensitivity.sagittal |

### LEAKAGE CHECK (A16: derived tumor / no-tumor values ≥ 0.99)

Specificity 199/200 (coronal 61/61, sagittal 76/76) and sensitivity 777/779 are ≥ 0.99. They are the same predictions as P3 (tp 777, fp 1, tn 199, fn 2; `reports/metrics/P3-CLS-006_internal_test.json` → metrics.rules.threshold.overall.panel.binary_tumor), now split by plane; no new pass. **What overlap or confound exists:** no split group crosses dev and internal-test (`p2_splits.json`, `tests/test_p2_leakage.py`), but no-tumor images come from another source: header and thumbnail probes separate them (P1–P3), and coronal and sagittal no-tumor images are often rotated or inverted (A19 item 3, a geometric source cue; the P5-XAI-001 counterfactual on val agrees). Axial no-tumor images, where that review found no rotation (only 9 dev tiles; `reports/metrics/p5_orientation_review.json` → metrics.summary.planes.axial.notumor), are also almost all correct (62/63), so orientation is not the only possible cue. **What was checked here:** where the map puts its weight (above). Grad-CAM shows *where*, not *what*: contrast, texture, resolution or orientation cues inside the head would also appear as interior attention, so the interior result does **not** clear the source-confound explanation. The binary figures are not clinical detection performance.

### Reading these numbers

- Over all tumor images Grad-CAM beats every baseline on all three measures (paired differences above zero; first table).
- It is far from a localizer: the strict hit rate is 0.304 and the mean energy on the tumor 0.118.
- **Pituitary: the brain-centre point beats Grad-CAM at pointing** (CAM − centre strict -0.131 [-0.260, -0.017], 15 px -0.204 [-0.319, -0.099]); CAM still has more energy on the tumor than the Gaussian (+0.031 [+0.025, +0.038]). Likely reason (not tested): these tumors lie close to the centre of the head.
- Small tumors: pointing is not distinguishable from the centre point (strict -0.004 [-0.089, +0.078], 15 px +0.008 [-0.099, +0.129]). An 8×8 map has 32 px cells.
- Misclassified images are few (n = 28); their intervals are wide and class-level differences there should not be read.
- layer4 fp32 gives nearly the same summary numbers as bf16 (secondary-row table), so the primary choice does not drive the conclusions. layer3 is weaker and, at 15 px, below the centre point.
- No-tumor images put more weight on ring + background than tumor images (+0.0455 [+0.0386, +0.0539]), but they also have more such area (+0.0856 [+0.0671, +0.1055]), and in both groups the share is far below the area share. Coronal no-tumor images have the highest share.
- The ring is narrow (mean widths above) and the head mask includes the 10 px margin, so "head interior" still contains scalp and skull: attention to them cannot be separated from attention to brain tissue.

**Figures.**
- `reports/figures/p5_gradcam_overlays.png`: layer4 bf16 overlays on internal-test tumor images, 3 random correct and 4 of the misclassified per true class, with mask outline, map maximum and 15 px circle.
- `reports/figures/p5_gradcam_vs_baselines.png`: pointing strict, pointing 15 px and energy, Grad-CAM vs the baselines, per class, correct vs misclassified, with CIs and n.
- `reports/figures/p5_notumor_attention.png`: (A) region shares, energy next to area, no-tumor vs tumor and no-tumor per plane; (B) 12 random internal-test no-tumor maps.

**Builder observations (visual, not measured).**
- Overlays are broad blobs; several maxima sit near the middle of the head while the mask lies to one side.
- In the no-tumor panel the ring's inner edge runs at about the outer scalp, so the ring is mostly the zeroing margin.
- Several coronal and sagittal no-tumor tiles are rotated, as in the A19 review.

**Local choices.**
- Run IDs: P5-XAI-004 val rehearsal, P5-XAI-005 internal-test scoring, P5-XAI-006 no-tumor analysis.
- Dry run of the new test path on fold-0 val before `--final`, outputs and log in a scratch folder (not committed).
- Centroid rounded with floor(v + 0.5); the Gaussian is centred on the same pixel, so its pointing is exactly the centre point's.
- Tied maxima are counted among non-zero maps only. All-zero maps are left out of no-tumor region shares (counted).
- Ring distance = Euclidean distance transform of the head mask; the image border counts as head boundary.
- Plane and size-tertile breakdowns are not split further by correctness. CIs also given for the CAM and baseline means.
- No-tumor minus tumor: two separate samples, split groups drawn independently (existing `cluster_bootstrap_difference`).
- Overlay figure: where more than 4 images of a class are misclassified, 4 random ones (seed 42).
- Size-tertile cut-points are checked against `models/P4-SEG-005/seg_meta.json`.
- Okabe-Ito colours (project convention); the palette validator needs node, which is not installed, so it was not run.

**Problems / fixes.** None in the runs.

**Not done.** Randomized-weights sanity check (Adebayo): **deferred to P8** (recorded in the scoring JSON). Optional layer3 appendix figure: not made. DEFENSE, GLOSSARY and PHASE_5_REPORT belong to the phase-final task. No retraining; T, the A15 rule, min-area and `configs/location.yaml` unchanged.

**Rubric.** `06_RUBRIC_MAP.md`, Grad-CAM row → Done (evidence commit `4be81ac`).

## 2026-11-30 02:21 — P5.6: phase-final report, defense, glossary

**Done.** (1) `docs/phases/PHASE_5_REPORT.md`, generated by `python -m btmri.xai.p5_report` from `docs/templates/PHASE_5_REPORT.md.tmpl`. (2) Phase 5 block of `docs/DEFENSE.md` (7 concepts, 11 Q&As), generated from `docs/templates/DEFENSE_P5.md.tmpl`. (3) New `docs/GLOSSARY.md` terms (terms already defined were skipped). (4) `tests/test_p5_report.py`. No inference, no `--final`, no new metric file, no tag, no phase sign-off.

**Files.** `src/btmri/xai/p5_report.py`, `docs/templates/{PHASE_5_REPORT,DEFENSE_P5}.md.tmpl`, `docs/phases/{PHASE_5_REPORT,PHASE_5_LOG}.md`, `docs/{DEFENSE,GLOSSARY}.md`, `tests/test_p5_report.py`.

**Commands.** `python -m btmri.xai.p5_report`, `pytest -q`.

**Decisions used.** D-015 (A18, A19), D-016, D-011 (A15), D-018; CLAUDE.md L1, L8, §7, §8.

**Local choices.** Defense block has its own template (the P4 pattern); no report-facts JSON (nothing new to collect); the report cites 14 P5 figures (the task said 13; the folder holds 14); `06_RUBRIC_MAP.md` unchanged (Grad-CAM row already Done, no location row exists); no `03_EXPERIMENTS.md` row (no run).

**Problems / open points.**
- The Director wording in report §3.9 says headline test numbers are not affected by the orientation cue because all tumor test images are upright. No test image was reviewed for orientation, and headline specificity and accuracy include no-tumor test images. The wording is kept as given, followed by a separate Builder note; the Director should confirm or reword it.
- The "Director response to the A19 FYI" named in the task is not recorded in `02_DECISIONS.md` or `DIRECTOR_STATE.md`; only the wording and recommendations given in the task were used.

## 2026-11-30 — P5 acceptance, Q4 wording

P5 accepted by Director 2026-11-30 ~02:45 (written ACCEPT received).

**Done.** Applied the Director's Q4 correction: the claim that headline test numbers are not affected by the orientation cue was replaced in report §3.9 and DEFENSE Q10 with "Tumor-only measures (sensitivity, segmentation, location, Grad-CAM) are not expected to depend on this cue; no-tumor specificity and overall accuracy may be helped by it." Edited the templates and regenerated with `python -m btmri.xai.p5_report`; updated the pinned wording in `tests/test_p5_report.py`. Tag `p5`.

**Local choices.** The words that completed the old sentence ("by this cue (all tumor test images are upright)") were removed with it; the following clause now starts its own sentence. The Builder note's request for confirmation was replaced by a reference to A20 Q4. The earlier log entry quoting the old claim is left as history.

**Decisions used.** A20 (Q4); CLAUDE.md §7, §9.
