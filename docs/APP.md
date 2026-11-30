# Inference and app

## Get the models

The weights are not in git. They are assets of the GitHub pre-release `models-v1` (D-021), listed with size and sha256 in
`configs/models.yaml`.

```bash
gh auth login                      # needed while the repository is private (P7 decides visibility)
make models                        # download into models/<run_id>/ and verify sha256
make models MODELS_DIR=/some/dir   # or into another folder
.venv/bin/python scripts/download_models.py --verify-only     # check what is there, download nothing
```

A file that is already there with the right sha256 is skipped. A file with a different sha256 stops the run with an error and is
never overwritten. `predict(..., config_path=...)` accepts an inference config whose `paths.models_dir` names another folder.
Check of this release: `make models` into an empty folder, then `predict()` on 3 validation images from that
folder and from `models/` gave max |Δp| = 0 and equal masks (`reports/metrics/p6_latency.json` → release_check).

## Run the app

```bash
make app          # = .venv/bin/streamlit run app/streamlit_app.py
```

Then open **http://localhost:8501** in the Windows browser. Stop it with Ctrl+C. It needs the three checkpoints in `models/` (see Get the models); the
sample picker also needs `data/raw` and the split lists in `data/processed` (without them it is hidden and upload still works).
The server listens on localhost only and sends no usage statistics (`.streamlit/config.toml`). The first result takes longer
because the models are loaded once.

## What the screen shows

**Always:** the disclaimer and upload guidance at the top; an "About the model" expander at the bottom with internal-test numbers
and guard rates, each read from a JSON file at run time and shown with its path, followed by the limitations.

**Sidebar:** upload (PNG/JPG), sample picker (five dev fold-0 validation images, rules in `configs/p6_app.yaml`), "rotate the
image clockwise by" (0/90/180/270), and the slice plane ("Auto (predicted: ...)" or a manual choice, used for the location words).

**Results, in order:**

| panel | content |
|---|---|
| ① warnings | `missed_tumor`, `small_input`, `no_brain_region`, above the answer |
| ② Detection | tumor yes/no and P(tumor) |
| ③ Tumor type | the type, and all four calibrated class probabilities |
| ④ Tumor region | the analysed image, mask overlay and bounding box; or "No tumor region found." |
| ⑤ Location | the location sentence with the side and orientation caveats; for glioma, its location agreement rate |
| ⑥ Grad-CAM | attention map on the image: "Model attention, not a diagnosis.", with the pituitary / small-tumor caveat |
| ⑦ notes | `orientation_sensitivity`, `uncertain`, `cpu_numerics`, below the results |
| ⑧ Model details | run IDs, short sha256, device, precision, batch mode, latency per stage |

**Warning or note?** A *warning* (yellow, top) means "do not take this answer at face value": possibly a missed tumor, or an input
the models were not made for. A *note* (blue, below) is background information that is common on correct results.

An unusable file shows an error message instead of results.

## Output schema (`schema_version` "1.0")

```python
from btmri.inference import predict
out = predict(image, rotate=0, plane_override=None)        # optional keywords: device="cuda" | "cpu", config_path=...
```

**Inputs.** `image`: a path, bytes, PIL image or uint8 numpy array (HxW, or HxWx3/4 read as RGB). Files and bytes must be PNG or
JPEG. `rotate`: 0, 90, 180 or 270 degrees **clockwise**, applied before anything else. `plane_override`: `ax`/`co`/`sa` or
`axial`/`coronal`/`sagittal`. An unusable input raises `btmri.inference.InputError` (a `ValueError`) with a message for the user.

**Frames.** "Original" = the uploaded picture **after** `rotate`. "Processed" = the 256×256 brain crop the models read. Pixel
coordinates are (x = column, y = row) from the top-left; bounding boxes `[x0, y0, x1, y1]` include both corners, except
`preprocessing.crop_box`, whose x1/y1 are exclusive.

| key | content |
|---|---|
| `schema_version` | `"1.0"` |
| `input` | `source_type` (path, bytes, pil, array), `format`, `mode`, `uploaded_shape` [H, W], `original_shape` [H, W] after rotation, `rotate` |
| `preprocessing` | `crop_box`, `pad` {top, bottom, left, right}, `square_side`, `scale` (= 256 / square_side), `interp`, `out_size`, `fallback`, `fallback_reason`, `contour_area_frac` |
| `detection` | `tumor` (bool), `decision` (`tumor` / `no_tumor`), `p_tumor` (= 1 − P(no tumor), calibrated), `threshold` (0.5), `rule` (A15) |
| `classification` | `probabilities` {gl, me, pi, no} (temperature-scaled), `temperature`, `argmax`, `decision`, `decision_name`, `type` and `type_name` (None when no tumor), `type_probability` |
| `plane` | `predicted`, `probabilities` {ax, co, sa}, `override` (or None), `used` (what the location text uses) |
| `segmentation` | `ran` (False when no tumor), `mask` (uint8 0/255, original H×W), `mask_processed` (uint8 0/255, 256×256), `bbox` (original, or None), `area_px`, `area_px_processed`, `sigmoid_threshold`, `min_area` (px at 256×256) |
| `location` | `available`, `sentence`, `plane`, `frame` (`processed_256`), `facts` (the `btmri.location` dictionary, processed coordinates, or None), `centroid_original` [x, y] or None |
| `gradcam` | `map` (float32 0–1, original H×W, 0 outside the crop), `target_class` (the decision), `target_rule`, `layer`, `map_size`, `precision`, `all_zero` |
| `warnings` | list of {`code`, `severity` = warning, `message`}: `no_brain_region`, `small_input`, `missed_tumor` (see Guards) |
| `notes` | list of {`code`, `severity` = note or notice, `message`}: `orientation_sensitivity`, `uncertain`, `cpu_numerics` (see Guards) |
| `models` | `classifier`, `plane`, `segmenter`: {`run_id`, `file`, `sha256`} |
| `latency_ms` | `decode`, `preprocessing`, `classification`, `plane`, `segmentation`, `location`, `gradcam`, `total`; model loading excluded |
| `device` | `type` (cuda, cpu), `precision` (bf16, fp16, fp32), `batch` {classifier, plane, segmenter, gradcam}: the forward batch sizes (see Numerics) |
| `disclaimer` | "Research prototype for education. Not a medical device. Not for diagnosis or treatment decisions." |

**When there is no tumor region** (decision "no tumor", or the segmenter's mask is empty): `location.sentence` is
"No tumor region found.", `segmentation.bbox` is None and the masks are all zero.

**Helpers.** `classify_processed(x)` returns the 4 calibrated probabilities (order gl, me, pi, no) and `segment_processed(x)` the mask
before and after the minimum-area rule, for a processed uint8 256×256 array. `preprocess_upload(image)` returns the processed array
and the geometry. `load_models(device)` loads the three models once and verifies their checksums. `classify_rotations(x)` gives the probabilities of the
four rotations (rows 0, 90, 180, 270 degrees clockwise).

## Numerics: which arithmetic produces the answer (A22)

- **GPU (bf16).** One uploaded image is run as a whole batch of the size the evaluation used (classifier 32, plane 32, segmenter 16,
  Grad-CAM 16), padded with copies; the classifier's first four slots are the image at 0, 90, 180 and 270 degrees clockwise. Reason:
  in bf16 the GPU library picks its convolution kernel from the batch shape. This mode reproduces the saved validation outputs
  (`reports/metrics/p6_parity.json`: classifier, plane, segmenter), median 157 ms per image on the project GPU (→ latency).
- **Exception.** The few validation images that the evaluation ran in a smaller last batch differ slightly in `predict()`
  (→ classifier.all_images_as_predict_runs, plane.all_images_as_predict_runs).
- **CPU (fp32).** No padding. The result carries the `cpu_numerics` note, whose counts are read from `reports/metrics/p6_parity.json`
  (→ diagnostics.classifier.cpu_fp32_batch1): borderline images can get a different answer than on the GPU.
- **Batch-1 fallback.** Allowed by A22 only if the GPU mode took over 2 s per image. It is not used.
- **Model files.** `predict()` needs each model's `best.pt`, its `config.yaml` and its calibration / post-processing JSON; per A22 the
  release includes the `config.yaml` files.

## Speed

`reports/metrics/p6_latency.json` (run P6-APP-003): 24 fold-0 validation images (the parity-test set), 2 warm-up calls excluded.
GPU: NVIDIA GeForce RTX 5070 Laptop GPU, bf16, evaluated-batch mode. CPU: Intel(R) Core(TM) Ultra 7 255HX, fp32, 20 torch threads
(20 logical CPUs). Milliseconds, **median / p90 / min / max**:

| per image | GPU | CPU |
|---|---|---|
| wall time of `predict()` | 160 / 169 / 129 / 206 | 1084 / 1128 / 902 / 1197 |
| decode | 7 / 18 / 5 / 51 | 8 / 9 / 7 / 9 |
| preprocessing | 2 / 2 / 1 / 2 | 2 / 2 / 1 / 3 |
| classification | 40 / 41 / 39 / 42 | 274 / 302 / 258 / 339 |
| plane | 23 / 24 / 23 / 24 | 135 / 141 / 130 / 150 |
| segmentation | 26 / 28 / 1 / 29 | 176 / 184 / 1 / 190 |
| location | 3 / 3 / 0 / 4 | 4 / 5 / 0 / 5 |
| gradcam | 59 / 60 / 58 / 63 | 486 / 502 / 454 / 587 |
| total | 160 / 169 / 129 / 206 | 1076 / 1119 / 894 / 1189 |

Segmentation and location are skipped when there is no tumor (6 of 24 images), hence their small minima.
**Model loading** (once per process, not in the numbers above), median of 3 new processes: GPU
2144 ms, CPU 1062 ms. Imports are not counted and the
operating system's file cache was not emptied, so a first start after a reboot can be slower.

**CPU against GPU on the same images (information only).** Decision agrees on 24/24, plane on
24/24; largest probability difference 0.097; masks pixel-identical on
9/24 (this count includes the 6 images without a tumor, whose masks are empty on both). So CPU
masks usually differ in some pixels; this run did not measure by how much. 24 images do not show that decisions never differ
(see Numerics).

## Guards (D-020 as amended by A21)

The same function (`btmri.inference.guards`) runs in `predict()` and in the validation sweep. "Rotations" are 90, 180 and 270
degrees clockwise turns of the 256×256 model input; "upright" is the image as uploaded (after the user's `rotate`).

| code | list / severity | when | text shown |
|---|---|---|---|
| `missed_tumor` | warnings / warning | upright says no tumor AND a rotation says tumor, or raises P(tumor) by at least t = 0.30 | "No tumor was found, but the result changes when the image is rotated. Check that the slice is upright and in standard orientation; treat this result with caution." |
| `orientation_sensitivity` | notes / note | upright says tumor AND a rotation says no tumor, or rotations that say tumor disagree on the type | the result depends on the image orientation |
| `uncertain` | notes / notice | highest calibrated class probability < 0.6 | uncertain prediction |
| `no_brain_region` | warnings / warning | no brain contour found, whole image used | check that this is a brain MRI slice |
| `small_input` | warnings / warning | short side of the upload < 128 px | results may be unreliable |
| `cpu_numerics` | notes / note | running on CPU | A22 text, counts read from `p6_parity.json` |

Unsupported or unreadable files raise `InputError` instead of returning a result. Every result carries the disclaimer.

**How t was chosen** (dev fold-0 validation only, `reports/metrics/p6_guard_threshold.json`): the smallest value from 0.20 to 0.50 whose false-warning rate is at most 5% on
healthy images answered "no tumor". At t = 0.30 the rate is 7/157 = 4.5% [1.4%, 8.1%] (→ false_warning.table). The orientation note appears
on 132/784 = 16.8% [13.5%, 20.8%] of upright validation images (→ upright_rates_by_true_class).

**What the guards do not show.** On rotated or flipped validation tumor images answered "no tumor" the warning fired in
160/160 cases (→ catch), but this follows from the construction of that test: one of the guard's rotations restores the
upright image or its mirror. Tilted slices, other misorientations, non-MRI images and other sequences are not covered. No warning
does not mean the result is right.
