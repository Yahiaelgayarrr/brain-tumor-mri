# Inference and app

## Output schema (`schema_version` "1.0")

```python
from btmri.inference import predict
out = predict(image, rotate=0, plane_override=None)        # optional keyword: device="cuda" | "cpu"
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
| `warnings` | list of {`code`, `severity`, `message`}; at present only `no_brain_region` (preprocessing fallback) |
| `notes` | list of {`code`, `severity`, `message`}; at present only `cpu_numerics` (on CPU) |
| `models` | `classifier`, `plane`, `segmenter`: {`run_id`, `file`, `sha256`} |
| `latency_ms` | `decode`, `preprocessing`, `classification`, `plane`, `segmentation`, `location`, `gradcam`, `total`; model loading excluded |
| `device` | `type` (cuda, cpu), `precision` (bf16, fp16, fp32), `batch` {classifier, plane, segmenter, gradcam}: the forward batch sizes (see Numerics) |
| `disclaimer` | "Research prototype for education. Not a medical device. Not for diagnosis or treatment decisions." |

**When there is no tumor region** (decision "no tumor", or the segmenter's mask is empty): `location.sentence` is
"No tumor region found.", `segmentation.bbox` is None and the masks are all zero.

**Helpers.** `classify_processed(x)` returns the 4 calibrated probabilities (order gl, me, pi, no) and `segment_processed(x)` the mask
before and after the minimum-area rule, for a processed uint8 256×256 array. `preprocess_upload(image)` returns the processed array
and the geometry. `load_models(device)` loads the three models once and verifies their checksums.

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
