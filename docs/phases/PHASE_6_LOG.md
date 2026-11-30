# Phase 6 Log — Inference pipeline, Streamlit app, model release

## 2026-11-30 18:39 — P6.1: `btmri.inference.predict()`, inverse mapping, schema, val parity — **BLOCKED on the parity tolerance**

**Done.** `btmri.inference` (preprocessing, mapping, cached model loading, `predict()`, parity script), `configs/p6_inference.yaml`,
three test files, `docs/APP.md` (output schema). Parity run `P6-APP-001` on all 784 fold-0 val images, inference only.
Preprocessing parity and the inverse mapping pass. **Model-output parity at batch size 1 does not meet the tolerances**; the cause is
found (below) and is not a bug in the new code. No model was trained, tuned or re-calibrated. No internal-test or official image,
label or mask was opened, no `--final`, no new test-log row. One Claude Code process in the repo before the runs (L9).

**Concepts.** *Parity* means the new code gives the same outputs as the evaluated code. *Inverse mapping* moves a result from the
256×256 model input back onto the uploaded picture. *Autocast bf16* runs parts of the network in 16-bit numbers (8 bits of
precision), which is how all reported numbers were produced.

**Files.** `src/btmri/inference/{__init__,preprocess,mapping,models,predict,parity}.py`, `configs/p6_inference.yaml`,
`tests/test_inference_{mapping,schema,parity}.py`, `docs/APP.md`. Behaviour-preserving refactors so P2 logic is imported, not
copied: `preprocessing/standardize.py` (`gray_from_pil`), `data/datasets.py` (`gray_to_3ch`).

**Decisions used.** D-004 (A9/A12), D-011/A15, D-013/A17, D-014, D-015/A18/A19, D-016/A20, D-020 (disclaimer, warning list), D-021;
CLAUDE.md L1, L5, L9.

### Discovery (step 1)

**1a. P2 preprocessing chain that made the crops** (all parameters from `configs/preprocess.yaml`, copied into each model's `config.yaml`):

| step | what | file:function |
|---|---|---|
| decode + grayscale | PIL `Image.open(..).convert("L")`; EXIF orientation not applied | `preprocessing/standardize.py:load_gray` |
| threshold | fixed: foreground = gray > 20 | `standardize.py:brain_box` |
| morphology | 5 px elliptical open, then close | `standardize.py:brain_box` |
| contour, crop | largest external contour → bounding rectangle + 5 px margin, clipped | `standardize.py:brain_box` |
| fallback | full image if contour area < 0.05 of the image (training also: if a mask pixel would be cut; no mask exists at inference) | `standardize.py:standardize_one` |
| pad | centred zero padding to a square, extra pixel bottom/right | `standardize.py:pad_square` |
| resize | to 256: `INTER_AREA` shrinking, `INTER_LINEAR` enlarging, none at 256 (masks `INTER_NEAREST`, > 127) | `standardize.py:crop_pad_resize` |
| zeroing | head mask (threshold, open/close, largest contour filled) dilated d = 10 px; outside → 0; no contour → unchanged | `preprocessing/zero_background.py:zero_background` |
| saved files | `crops/` = before zeroing; **`crops_z/` = model input** (`data.image_variant: zeroed`) | `standardize.py:_work` |
| model input | grey replicated to 3 channels, /255, ImageNet mean/std; same 256×256 for all three models | `data/datasets.py:read_gray3`, `data/transforms.py:build_transform(train=False)` |

**1b. How the saved val outputs were run.**

| model | loading | class order | precision | batch | file:function |
|---|---|---|---|---|---|
| P3-CLS-006 | `build_model` resnet50 + `state_dict`, eval; T from `calibration.json`, threshold from `threshold.json` | gl, me, pi, no | bf16 autocast, logits to float32 | 32, not shuffled | `eval/runner.py:_load_model,_loader`, `train/engine.py:predict`, `xai/model_io.py:load_classifier` |
| P3-PLN-002 | same loader, efficientnet_b0 | ax, co, sa | bf16 autocast | 32 | same |
| P4-SEG-005 | `build_unet` + `state_dict`, eval; deterministic algorithms off | one logit, > 0 | bf16 autocast | 16 | `eval/seg_runner.py:run_seg_eval`, `eval/seg_predict.py:predict_masks`, `models/seg.py:build_unet` |

`models/factory.py:build_model` builds the two classifiers. `eval/gate.py` guards test splits only (val takes no `--final`).
`eval/pipeline.py` loads no model: it combines saved decisions and masks.

**1c. Saved val references.** (i) Classifier: `reports/predictions/P3-CLS-006_val_a15.parquet` (calibrated probabilities, A15
decision) and `P3-CLS-006_val.parquet` (raw logits); the two agree (max |Δp| 0, `reports/metrics/p6_parity.json` →
classifier.max_abs_dp_reference_vs_saved_logits_over_T). (ii) Plane: `P3-PLN-002_val.parquet`, 783 images (the one val image with a
noisy plane label has no reference). (iii) Segmenter: **`P4-SEG-005_val_seg_masks.npz` is the reference** (the selected run's val
masks): binary at sigmoid 0.5, 256×256, **before** min-area removal. The rehearsal file stores the same raw masks
(0 of 784 differ) plus counterfactual masks; its table gives the areas after min-area 42
(0 differ from min-area applied to the reference). P5 identity rows: secondary only, not needed.
**1d.** Every model has a per-image reference, so no stop at this step.

### Results (run P6-APP-001, `git_hash` c0aae73, `git_dirty` false)

| check | result | pass | source |
|---|---|---|---|
| preprocessing: max pixel difference, model input / unzeroed crop | 0 / 0 (784 images; geometry equal on 784) | yes | `reports/metrics/p6_parity.json` → preprocessing |
| classifier (batch 1): max / p99 \|Δp\|; above 1e-4 | 1.39e-02 / 6.18e-03; 333/784 | **no** | same → classifier |
| classifier: A15 decisions agree; argmax agree | 784/784; 784/784 | yes | same → classifier |
| plane (batch 1): max \|Δp\|; argmax agree | 9.56e-03; 783/783 | **no** (1e-4) | same → plane |
| segmenter (batch 1), before min-area: min / mean Dice; below 0.999 | 0.9867 / 0.99956; 100/784 | **no** | same → segmenter.before_min_area |
| segmenter (batch 1), after min-area 42: min / mean Dice; below 0.999 | 0.9325 / 0.99951; 97/784 | **no** | same → segmenter.after_min_area |
| segmenter: empty / non-empty agreement after min-area | 784/784 | yes | same → segmenter |
| `predict()` equals its internals (probabilities / masks) | max \|Δp\| 0; 784/784 masks | yes | same → predict_end_to_end |

**Classifier in other modes** (the task's diagnostic step):

| mode | max \|Δp\| | p99 | above 1e-4 | decisions agree | tumor/no-tumor flips | source |
|---|---|---|---|---|---|---|
| bf16, batch 32, reference order | 0 | 0 | 0/784 | 784/784 | 0 | `reports/metrics/p6_parity.json` → diagnostics.classifier.bf16_batch32_reference_order |
| bf16, batch 1 (= `predict()`) | 1.39e-02 | 6.18e-03 | 333/784 | 784/784 | 0 | `reports/metrics/p6_parity.json` → diagnostics.classifier.bf16_batch1 |
| bf16, one image copied 32× | 1.55e-03 | 5.04e-05 | 7/784 | 784/784 | 0 | `reports/metrics/p6_parity.json` → diagnostics.classifier.bf16_single_image_repeated_32x |
| fp32, batch 1, cuDNN TF32 on (default) | 3.45e-01 | 8.47e-02 | 768/784 | 780/784 | 2 | `reports/metrics/p6_parity.json` → diagnostics.classifier.fp32_batch1_tf32_default |
| fp32, batch 32, TF32 on | 3.32e-01 | 8.88e-02 | 768/784 | 780/784 | 2 | `reports/metrics/p6_parity.json` → diagnostics.classifier.fp32_batch32_tf32_default |
| fp32, batch 1, TF32 off | 3.24e-01 | 8.73e-02 | 763/784 | 780/784 | 2 | `reports/metrics/p6_parity.json` → diagnostics.classifier.fp32_batch1_tf32_off |
| fp32, batch 32, TF32 off | 3.24e-01 | 8.73e-02 | 763/784 | 780/784 | 2 | `reports/metrics/p6_parity.json` → diagnostics.classifier.fp32_batch32_tf32_off |
| CPU fp32, batch 1 (= `predict()` on CPU) | 3.24e-01 | 8.73e-02 | 763/784 | 780/784 | 2 | `reports/metrics/p6_parity.json` → diagnostics.classifier.cpu_fp32_batch1 |

**Plane and segmenter in the reference batching:** plane batch 32 max |Δp| 0
(`reports/metrics/p6_parity.json` → diagnostics.plane); segmenter batch 16 min Dice 1.0000
(→ diagnostics.segmenter).

**One image copied to fill the reference batch** (images failing the tolerance):

| model | reference batch | in the reference's full batches | in its smaller last batch | source |
|---|---|---|---|---|
| classifier | 32 | 0/768 | 7/16 | `reports/metrics/p6_parity.json` → diagnostics.classifier.bf16_single_image_repeated_32x |
| plane | 32 | 0/768 | 14/15 | same → diagnostics.plane.bf16_single_image_repeated_32x |
| segmenter | 16 | 0/784 | 0/0 | same → diagnostics.segmenter.bf16_single_image_repeated_16x_before_min_area |

### Root cause (no bug found)
cuDNN chooses its reduced-precision convolution kernel from the **batch shape**, so the same pixels give slightly different numbers at
different batch sizes. Evidence: input tensors are identical to the reference's (preprocessing difference 0); the reference batching
reproduces every saved output exactly; the result depends on the batch size, not on the other images in the batch. In fp32 the same
effect comes from cuDNN's TF32 default: with TF32 off, batch 1 and batch 32 agree to 5.39e-06
(`reports/metrics/p6_parity.json` → diagnostics.classifier.tf32_off_batch1_vs_batch_max_abs_dp). In bf16 it stays with TF32 off or cuDNN's deterministic flag
(checked on one image while diagnosing; not part of the JSON).

**Consequence for CPU.** CPU runs fp32, which is not the evaluated arithmetic: see the last row of the modes table. P5's "fp32"
comparison ran with TF32 on; the TF32-off rows show the gap to bf16 is about the same, so P5's choice of bf16 stands.

### Inverse mapping on real data (624 val tumor images, raw ground-truth mask → forward → inverse)

| inverse | Dice median / min | centroid error px, median / p95 / max | source |
|---|---|---|---|
| `mapping.mask_to_original` (used) | 0.9774 / 0.5106 | 0.700 / 0.875 / 1.118 | `reports/metrics/p6_parity.json` → inverse_mapping.this_inverse |
| P2 `to_original_coords` (plain nearest) | 0.9529 / 0.1702 | 1.972 / 2.198 / 4.371 | same → inverse_mapping.plain_nearest_p2_to_original_coords |

The forward masks equal the saved P2 masks (0 differ). Crop-square side: 188 to 1380 px.

Figure `reports/figures/p6_inverse_mapping_check.png`: the median-Dice tumor image of each class (dev val), ground-truth contour,
predicted mask mapped back with its box, and Grad-CAM on the original. The maps are model attention: on the glioma example the
attention is away from the tumor, in line with the weak P5 localisation.

**Informational (no pass criterion):** Grad-CAM at batch 1 against the saved P5 val maps (batch 16): max / median absolute difference
0.0254 / 0.0069; maxima within 15 px on 774/784 (`reports/metrics/p6_parity.json` → gradcam_vs_p5_val).

### Local choices
- **Rotate:** degrees clockwise, applied to the decoded grayscale upload before preprocessing; every output refers to the rotated image.
- **Precision:** CUDA = bf16 autocast (as evaluated); CPU = fp32.
- **Grad-CAM target:** the A15 decision of that image (tumor type or "no"), as in P5; layer4, 8×8, same library code.
- **Reference files:** as in 1c.
- **Mask inverse:** each original pixel takes the processed pixel i = round(j / f), because P2's nearest-neighbour downscale samples
  the pixel's top-left corner. Chosen from the dev-val table above (and theory); points use P2's `to_original_coords`, heat maps bilinear.
- **Input:** PNG/JPEG; 8-bit modes only (16/32-bit refused: PIL's "L" conversion clips them); numpy arrays must be uint8 (3/4 channels
  read as RGB). Masks are 0/255 uint8; bounding boxes are inclusive [x0, y0, x1, y1].
- **Preprocessing parameters** come from `models/P3-CLS-006/config.yaml`; the loader asserts the three models agree.
- **Threshold:** 0.5 (A15). `threshold.json` stores 0.5 as `threshold` and 0.969 only as the secondary `t_rule`.
- **sha256:** the P5 JSON records the classifier only, so the plane and segmenter are checked against `P3-PLN-002_val.json` and
  `P4-SEG-005_val_seg.json`. All three match (the loader refuses otherwise).
- A lock around model calls, because Grad-CAM puts hooks on the shared classifier (Streamlit runs sessions in threads).
- Figure images: median processed-space Dice per class (not hand-picked).
- Code was committed as `wip:` before each parity run so that the JSON has `git_dirty: false`.

### Checks
- `pytest -q`: 646 passed, **3 failed**, 0 skipped. The failures are the three model-output tolerance tests in
  `tests/test_inference_parity.py`; they are left as specified (not loosened, not skipped). Synthetic round trip ≤ 1 px passes.
- grep of inference code, config and inference tests for held-out names: two hits, both for the "not in `internal_test.csv`"
  assertion (`configs/p6_inference.yaml`, `inference/parity.py:val_rows`), which reads file names only.

### Open for the Director
1. **Parity tolerance at batch 1** (blocks acceptance; P6.2 reuses `classify_processed`, so decide before the guard sweep).
   A) `predict()` copies each image to the reference batch size on CUDA (32 / 32 / 16): matches the evaluated arithmetic; tolerance
   unchanged wherever the reference batch was full; costs more compute (latency not yet measured) and the images of the last partial
   batch must be compared at their own batch size.
   B) keep batch 1 and restate the criterion: exact in reference batching, plus all decisions and argmax equal at batch 1.
   C) full precision with TF32 off: batch-independent, but not the evaluated model's outputs (not recommended).
2. **CPU fp32** differs from the reported bf16 model (modes table). Should the app or `docs/APP.md` say so?
3. **For P6.4:** `load_models` needs each model's `config.yaml`; D-021 lists only checkpoints and calibration / post-processing JSONs.

## 2026-11-30 19:07 — P6.1-fix1: evaluated-batch inference mode (A22) — parity passes

**Done.** Sub-Director decision on the P6.1 question: option A, no tolerance changed (Director amendment **A22**). On CUDA,
`predict()` now fills each model's evaluation batch (classifier 32, plane 32, segmenter 16; Grad-CAM 16, the batch
size of P5-XAI-002) and reads only the wanted slot. Classifier slots: upright, 90, 180, 270 degrees clockwise, then copies of the
upright image. Other models: copies. CPU: fp32, the four rotations as one batch, no padding, plus the `cpu_numerics` note.
`P6-APP-001` was rerun and overwritten; the P6.1 section above quotes the earlier JSON (`git show 04e9368:reports/metrics/p6_parity.json`).
Dev fold-0 val only, inference only; no held-out image opened, no `--final`.

**Cause (recorded).** In bf16, cuDNN picks its convolution kernel from the batch shape, so batch 1 and batch 32 give slightly
different numbers for identical pixels.

**Results** (`git_hash` d04269d, `git_dirty` false; all from `reports/metrics/p6_parity.json`):

| check | scope | result | JSON key |
|---|---|---|---|
| preprocessing pixel difference | 784 images | 0 | preprocessing |
| classifier max \|Δp\| (tolerance 1e-4) | 768 (full reference batches) | 0; decisions 768/768 | classifier |
| classifier, last partial batch at its own size | 16 at batch 16 | 0 | classifier.last_partial_batch |
| plane max \|Δp\| | 768 (full reference batches) | 0 | plane |
| plane, last partial batch at its own size | 15 at batch 15 | 0 | plane.last_partial_batch |
| segmenter min Dice before / after min-area 42 | 784 | 1.0000 / 1.0000 | segmenter |
| slot 0 independent of the other slots (copies vs rotations) | 32 images | max diff 0 / 0 (limit 1e-6) | slot_independence |
| GPU latency, median warm `predict()` | 20 images | 157 ms (limit 2000) | latency |
| Grad-CAM vs P5-XAI-002 maps (information) | 784 images | max abs diff 0; argmax within 15 px 784/784 | gradcam_vs_p5_val |

For the images of the last partial batch, `predict()` itself still uses batch 32. Over all images as `predict()` runs them: classifier
max \|Δp\| 1.55e-03, 7/784 above 1e-4, decisions 784/784; plane max \|Δp\| 2.36e-03,
14/783 above 1e-4 (→ classifier.all_images_as_predict_runs, plane.all_images_as_predict_runs).
The batch-1 fallback of A22 was **not** used.

The Grad-CAM comparison and the figure `reports/figures/p6_inverse_mapping_check.png` (redrawn: median-Dice dev val tumor image per
class with ground truth, mapped-back mask, box and Grad-CAM) come from the same run. The inverse-mapping numbers are unchanged.

### Finding (A22 c): borderline images are precision-sensitive
The same classifier and pixels in fp32 instead of bf16: max \|Δp\| 0.324, p99 0.087, A15 decisions differ on
4/784 validation images, 2 of them tumor / no tumor (`reports/metrics/p6_parity.json` → diagnostics.classifier.cpu_fp32_batch1).
The sensitivity sits in the low-confidence images (`reports/metrics/p6_parity.json` → diagnostics.classifier.cpu_fp32_by_reference_confidence):

| bf16 highest class probability | n | median \|Δp\| | max \|Δp\| | decisions differ |
|---|---|---|---|---|
| 0.0 to 0.6 | 10 | 0.0872 | 0.1460 | 2 |
| 0.6 to 0.9 | 38 | 0.0354 | 0.3242 | 2 |
| 0.9 to 0.99 | 367 | 0.0018 | 0.0612 | 0 |
| 0.99 to 1.0 | 369 | 0.0006 | 0.0063 | 0 |

It is to be reported next to calibration: a calibrated probability near the decision boundary also depends on the arithmetic used.

### A22: release content and CPU note
- **Release (P6.4):** per A22 the release includes each model's `config.yaml` as well as weights and calibration / post-processing JSONs.
- **CPU note (A22):** text rendered from `diagnostics.classifier.cpu_fp32_batch1`; a test compares it with the JSON. CPU `predict()`
  (batch of four rotations) matches the batch-1 diagnostic to 2.00e-08 (→ diagnostics.classifier.cpu_predict_mode_vs_batch1_max_abs_dp).
- A22 is not yet written into `docs/02_DECISIONS.md` (Director-owned; not edited here).

**Files.** `configs/p6_inference.yaml`, `src/btmri/inference/{models,predict,parity,__init__}.py`, `tests/test_inference_{schema,parity}.py`,
`docs/APP.md`. **Decisions used.** A22, D-011/A15, D-013/A17, D-016/A20. **Local choices.** `device.batch` added to the output;
parity test images are drawn from full reference batches, with one extra test for the partial batches.

## 2026-11-30 19:20 — P6.2: D-020/A21 guards and the missed-tumor threshold (run P6-APP-002)

**Done.** `inference/guards.py` (one pure function, used by `predict()` and by the sweep), `inference/guard_sweep.py`, guards wired
into `predict()`, tests, `docs/APP.md` guards section. All 784 fold-0 val images as stored, A22 batch mode, inference only; no
held-out image opened, no `--final`. One Claude Code process in the repo (L9).

**Concepts.** A *false warning* is the guard speaking up on a healthy image that was already answered "no tumor". The *catch rate* is
the share of missed tumors the guard flags. A *cluster bootstrap* interval resamples whole groups of look-alike images.

**Rule (A21).** A21: t = the smallest value in the grid {0.20, 0.25, ..., 0.50} whose false-warning rate is <= 5% on fold-0 val images truly no-tumor and predicted no-tumor at 0 degrees; if none qualifies, t = 0.50. D-020 revisit if FW > 10% at t = 0.50.

**Rotations.** clockwise rotations of the processed 256x256 input, np.rot90(k=-i), as P5 rotation_cf.

**False-warning rate** (population: 157 of 160 val images labelled no-tumor, predicted no-tumor as stored):

| t | FW [95% CI] | axial | coronal | sagittal | source |
|---|---|---|---|---|---|
| 0.20 | 12/157 = 7.6% [3.4%, 12.6%] | 8/40 | 3/56 | 1/61 | `reports/metrics/p6_guard_threshold.json` → false_warning.table.0.20 |
| 0.25 | 10/157 = 6.4% [2.1%, 11.1%] | 7/40 | 2/56 | 1/61 | `reports/metrics/p6_guard_threshold.json` → false_warning.table.0.25 |
| 0.30 | 7/157 = 4.5% [1.4%, 8.1%] | 4/40 | 2/56 | 1/61 | `reports/metrics/p6_guard_threshold.json` → false_warning.table.0.30 |
| 0.35 | 6/157 = 3.8% [1.3%, 7.1%] | 4/40 | 2/56 | 0/61 | `reports/metrics/p6_guard_threshold.json` → false_warning.table.0.35 |
| 0.40 | 6/157 = 3.8% [1.3%, 7.1%] | 4/40 | 2/56 | 0/61 | `reports/metrics/p6_guard_threshold.json` → false_warning.table.0.40 |
| 0.45 | 6/157 = 3.8% [1.3%, 7.1%] | 4/40 | 2/56 | 0/61 | `reports/metrics/p6_guard_threshold.json` → false_warning.table.0.45 |
| 0.50 | 5/157 = 3.2% [0.7%, 6.2%] | 4/40 | 1/56 | 0/61 | `reports/metrics/p6_guard_threshold.json` → false_warning.table.0.50 |

Threshold-free part (a rotation says "tumor"): 5/157 = 3.2% [0.7%, 6.2%] (`reports/metrics/p6_guard_threshold.json` → false_warning.rotation_to_tumor_trigger_alone).

**Chosen t = 0.30**: the smallest grid value with FW ≤ 5% (FW 4.5%); FW at t = 0.50 is 3.2%, so the D-020
revisit trigger (> 10%) does not fire (`reports/metrics/p6_guard_threshold.json` → selection). The interval at the chosen t reaches 8.1%: with 157 images the
5% limit is met by the point estimate, not guaranteed. Axial slices have the highest false-warning count.
Figure `reports/figures/p6_guard_threshold.png`: false-warning rate and pooled catch rate against t, with intervals, the 5% and 10%
limits and the chosen t.

**Catch rate** at t = 0.30: pooled 160/160 = 100.0% [100.0%, 100.0%], and the same at every t (`reports/metrics/p6_guard_threshold.json` → catch.table).

| transform of a val tumor image | caught / predicted no-tumor | P5-XAI-001 count | why the guard sees a tumor |
|---|---|---|---|
| rot90cw | 77/77 | 77 (same images) | guard rotation 270cw = upright |
| rot180 | 18/18 | 18 (same images) | guard rotation 180 = upright |
| rot90ccw | 51/51 | 51 (same images) | guard rotation 90cw = upright |
| vflip | 14/14 | 14 (same images) | guard rotation 180 = left-right mirror |

**Read this catch rate as a property of the test, not as evidence of robustness.** For each of the four transforms one of the guard's
own rotations gives back the upright image or its left-right mirror, which the model reads as tumor, so the rotation-to-tumor trigger
alone already catches 160/160 (`reports/metrics/p6_guard_threshold.json` → catch.rotation_to_tumor_trigger_alone_pooled; restored_views). The threshold t plays
no part in it. The zero-width interval is what a percentile bootstrap gives when every case succeeds; it is not certainty. Tilted
slices and other misorientations were not tested. The predicted-no-tumor counts match P5 image for image.

**Upright val images, by true class** (note and notice do not depend on t):

| true class | orientation_sensitivity note | uncertain notice (< 0.6) | missed_tumor warning |
|---|---|---|---|
| all | 132/784 = 16.8% [13.5%, 20.8%] | 10/784 = 1.3% [0.4%, 2.6%] | 7/784 = 0.9% [0.3%, 1.6%] |
| glioma | 30/184 = 16.3% [10.3%, 24.0%] | 1/184 = 0.5% [0.0%, 2.0%] | 0/184 = 0.0% [0.0%, 0.0%] |
| meningioma | 53/209 = 25.4% [17.1%, 33.5%] | 2/209 = 1.0% [0.0%, 2.3%] | 0/209 = 0.0% [0.0%, 0.0%] |
| pituitary | 47/231 = 20.3% [13.3%, 29.0%] | 3/231 = 1.3% [0.0%, 3.7%] | 0/231 = 0.0% [0.0%, 0.0%] |
| no tumor | 2/160 = 1.2% [0.0%, 3.8%] | 4/160 = 2.5% [0.0%, 6.6%] | 7/160 = 4.4% [1.7%, 7.6%] |

Source: `reports/metrics/p6_guard_threshold.json` → upright_rates_by_true_class. The orientation note is common on correctly read tumor images, so the app should
present it as information, not as an alarm. Input warnings on val: small_input 0, no_brain_region 0 (→ input_warnings_on_val).

**Local choices.** `small_input` below a short side of 128 px; uncertainty limit 0.6 (D-020 range 0.5-0.7); rotations
clockwise on the processed 256×256 input; severities `warning` (in `warnings`), `note` and `notice` (in `notes`); `cpu_numerics`
severity changed from "info" to "note" to fit them; t does not affect the notes. The sweep was run twice (before and after the
guards were wired in) with identical metrics; the JSON is from the second run (`git_hash` 97bf7dc, `git_dirty` false).

**Files.** `src/btmri/inference/{guards,guard_sweep,predict,models}.py`, `configs/p6_inference.yaml` (guard.threshold = 0.30),
`tests/test_inference_{guards,schema}.py`, `reports/predictions/P6-APP-002_val_guard.parquet`. **Decisions used.** D-020/A21, D-015/A19,
D-011/A15, D-016/A20, A22. **Checks.** `pytest -q`: 666 passed, 0 skipped. The configured t is asserted equal to the JSON's.

## 2026-11-30 19:32 — P6.3: Streamlit app and AppTest smoke test

**Done.** `app/streamlit_app.py` (screen only), `inference/app_support.py` (samples, numbers quoted from JSON),
`inference/render.py` (overlays), `configs/p6_app.yaml`, `.streamlit/config.toml`, `make app`, `tests/test_app_smoke.py`, two
sections in `docs/APP.md`. No training or evaluation run, no new metrics JSON or figure, no `--final`, no held-out image opened
(the two split lists are read for basenames only; the internal-test numbers shown are existing JSON values).

**Concepts.** A *smoke test* only checks that the program starts and shows what it should. Streamlit's *AppTest* runs the app
script without a browser and lets a test read the widgets and click them.

**Sample-selection rules** (written in `configs/p6_app.yaml`; `app_support.select_samples` re-derives the list, a test compares).

| sample | rule | file |
|---|---|---|
| glioma, meningioma, pituitary | `p6_parity.json` → metrics.figure_images (median-Dice val images) | train_00863, train_02420, train_04053 |
| no tumor | fold-0 val no-tumor, predicted no-tumor, no warnings: median P(tumor), lower middle one if the count is even | train_02965 |
| rotated demo | first id among val tumor images that rot90cw turns into "no tumor"; rotated 90° cw in memory | train_00115 |

Every sample is asserted to be a fold-0 val row and on neither `internal_test.csv` nor `exclusions.csv`, at app start and in the test.

**UI choices (local).** Disclaimer and upload guidance in a bordered box at the top of every render; an uploaded file takes priority
over a picked sample; changing the plane re-runs `predict()` with the override (cached per file hash, rotation, plane); the
analysed (rotated) image is shown next to the overlay; amber mask, blue box, `inferno` Grad-CAM; location panel says "not
applicable" when there is no region; without `data/raw` or the split lists the sample picker is hidden.
`.streamlit/config.toml`: usage statistics off, headless, bound to localhost:8501.

**Checks.** `pytest -q`: 674 passed, 0 skipped. `make app` served http://localhost:8501 (health "ok", HTTP 200) and was stopped.
No `torch` or `cv2` in `app/`. AppTest cannot show how the page looks; that is checked by the screenshots (P6.4 commits them).

**Observations on the samples (not changed, the rules are fixed).**
- Glioma sample: the Grad-CAM peak is away from the predicted mask (the mask itself is a small region).
- No-tumor sample `train_02965` is labelled coronal in its file name and predicted coronal, but looks like an axial slice
  (visual impression only). Reported to the Sub-Director.
- Rotated demo: warning at rotate 0, gone at rotate 270, answer "tumor" (AppTest).

**Files.** As above plus `Makefile`. **Decisions used.** D-014, D-015/A18/A19, D-016/A20, D-020/A21, A22.

## 2026-11-30 20:12 — P6.3-fix1: plane selector and app screenshots

**Bug (seen in Yahia's captures).** "Slice plane" kept the previous sample's label after switching samples (the no-tumor
sample showed "Auto (predicted: sagittal)") and could become empty ("Choose an option" on the demo). Cause (read in the
installed Streamlit 1.67 selectbox code): with a widget key the widget keeps its identity while its labels change, and the
browser stores the choice as label text.

**Fix.** Stable values `auto, axial, coronal, sagittal`; only the "auto" label depends on the image (`format_func`). The value is
written back through session state before the widget is drawn, so Streamlit sends the current label to the browser; it is never
None. A manual choice stays selected when the sample changes. Tests: label and value across meningioma → no tumor → demo, and the
manual choice. AppTest has no browser: it checks the label sent to the browser, not the rendered page.

**Screenshots.** `reports/figures/p6_app_{tumor,notumor,rotation_warning}.png`: screenshots captured by Yahia (12 browser
captures), stitched by the Sub-Director: crop + stack only, no pixel edits; header row names the sidebar settings;
title/disclaimer block taken from the first capture of the same session (shown on every page). Captions: tumor = meningioma
validation sample with mask, box, location and Grad-CAM; notumor = no-tumor validation sample; rotation_warning = rotated demo
with the missed-tumor warning.

**Note on a sample.** The no-tumor sample (train_02965, labelled and predicted coronal) may be a mislabelled plane (kept: fixed
selection rule; D-019 filename = truth).

**Other.** `.gitignore` now ignores `*:Zone.Identifier` (Windows side files next to the copied PNGs; nothing deleted).
**Files.** `app/streamlit_app.py`, `tests/test_app_smoke.py`, `.gitignore`, the three PNGs. **Decisions used.** D-014, D-019, D-020.

## 2026-11-30 20:28 — P6.4: models-v1 release, download script, latency

**Done.** `configs/models.yaml` (written from `models/` by `scripts/make_release.py`), `scripts/download_models.py` + `make models`,
GitHub pre-release `models-v1` (tag at commit 06bd725; 10 model files + `SHA256SUMS.txt`; upload approved by Yahia), clean-folder
download, run P6-APP-003 → `reports/metrics/p6_latency.json` (git_hash 06bd725, git_dirty false).

**Concepts.** A *release asset* is a file attached to a tagged version on GitHub, outside git history. *p90 latency*: nine of ten
images are at least this fast.

**Checks.** Downloaded files, `configs/models.yaml` and the uploaded `SHA256SUMS.txt` agree (10 files); asset sizes on GitHub equal
`models.yaml`; every asset is below 2 GB; checkpoint sha256 equal the ones recorded at tag p5; no local paths or secrets found in the
released configs and JSONs. All files under `models/` have the same sha256 before and after the task. Release check: 3
images, max |Δp| 0, masks equal, 0 files opened under `models/` during the release run
(→ release_check). Latency and CPU/GPU agreement: `docs/APP.md` → Speed (numbers from the JSON). No held-out image was opened.

**Local choices.** 2 warm-up calls; model load timed 3 times in new processes (file cache not emptied);
release check on 3 evenly spaced images of the 24; `predict()` gained a `config_path` keyword (default unchanged) for the
config override; the choice of the 24 images moved from the parity test into `inference/parity.py` so test and run share it;
`metrics.json` and `wall_clock.json` are not released (inference does not read them).

**Problems and fixes.** The planned `rm -rf /tmp/models_check` was denied at the permission prompt; the folder did not exist, so the
download started from a clean state without any deletion. The folder is still there.

**Note.** The code was committed as `wip:` (06bd725) before the upload so that the release tag contains the download script and the
latency run has a clean tree.

**Files.** `configs/{models,p6_inference}.yaml`, `scripts/{download_models,make_release}.py`, `src/btmri/inference/{latency,parity,predict}.py`,
`tests/test_{download_models,inference_parity}.py`, `Makefile`, `docs/APP.md`. **Decisions used.** D-021, A22.

## 2026-11-30 20:44 — P6.5: phase-final docs (report, defense, glossary, app guide) — awaiting Director review; no tag

**Done.** `inference/p6_report.py` generates `docs/phases/PHASE_6_REPORT.md`, `docs/APP.md` and the P6 block of `docs/DEFENSE.md` from
templates, the P6 metrics JSON files and `configs/models.yaml`; P6 glossary terms; latency row in `docs/06_RUBRIC_MAP.md`. No experiment,
no new metrics JSON or figure, no training, no `--final`, no held-out image opened. Step 0: the plane-selector fix and the three
screenshots were already committed and pushed (a3c81e0).

**Files.** `src/btmri/inference/p6_report.py`, `docs/templates/{PHASE_6_REPORT.md,APP.md,DEFENSE_P6.md}.tmpl`, `tests/test_p6_report.py`,
`docs/{APP,DEFENSE,GLOSSARY,06_RUBRIC_MAP}.md`, `docs/phases/PHASE_6_{REPORT,LOG}.md`.
**Decisions used.** D-012, D-020/A21, D-021, A22.
**Local choices.** `docs/APP.md` and the defense block are generated too (so their numbers are not hand-typed): edit the templates. The
process times in the report come from this log's headings; the commit time is written just before committing.
**Problems.** The Brief deadline (20:00) was missed. The inverse mapping's largest centroid error on real val masks is above 1 px (the
1 px criterion is met by the synthetic round trip); stated in the report. The no-tumor and rotation-warning screenshots end before the
Location and Grad-CAM panels.
**Checks.** `pytest -q`: 700 passed.

## 2026-11-30 20:53 — P6 acceptance: demo sample swap

**Done.** No-tumor demo sample `train_02965` replaced by `train_02631` (A23): the next candidate after the median in the same
(P(tumor), id) order, visually axial like its file name. The rejected id is listed in `configs/p6_app.yaml` → `no_tumor_rejected`,
so `select_samples` still re-derives the list. Suspected plane mislabel noted in `PHASE_6_REPORT.md` limitations for P8.
**Observation.** `train_02631` looks FLAIR-like rather than contrast-enhanced T1 (visual impression only).
**Pending.** `reports/figures/p6_app_notumor.png` still shows the old sample and must be re-captured before the `p6` tag.
**Files.** `configs/p6_app.yaml`, `src/btmri/inference/app_support.py`, `tests/test_app_smoke.py`, report template and report.
**Decisions used.** D-019, D-020, A23.

P6 accepted by Director 2026-11-30 ~21:00 (written ACCEPT received)
