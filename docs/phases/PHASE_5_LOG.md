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
