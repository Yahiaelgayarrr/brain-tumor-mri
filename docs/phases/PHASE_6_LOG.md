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
