---
license: cc-by-4.0
tags:
- medical-imaging
- mri
- brain-tumor
- image-classification
- image-segmentation
- pytorch
- brisc2025
---

# Brain tumor MRI: detection, type and location (frozen project weights)

> **Research prototype for education. Not a medical device. Not for diagnosis or treatment decisions.**

## What it is

Three models for a single 2D contrast-enhanced T1 MRI slice, with the configuration and calibration files they need:

| run ID | role |
|---|---|
| P3-CLS-006 | classifier: glioma, meningioma, pituitary or no tumor (ResNet50), with temperature scaling and decision rule |
| P3-PLN-002 | plane: axial, coronal or sagittal |
| P4-SEG-005 | segmenter: U-Net tumor mask, with post-processing settings |

The files are checkpoints for the project's own inference code. They are not a `transformers` model and have no hosted widget.

## Intended use

Research and education only: studying a leakage-aware evaluation of a student project. **This is NOT a medical device.** Do not
use it for diagnosis, treatment decisions, triage or any care of a real person. It was not externally validated.

## Headline results

Classifier, primary decision rule. Estimate [95% cluster-bootstrap interval]; values are fractions. The internal test (a grouped
hold-out from the official training set) is the headline. The official test row is only paper-comparable: it is
**leakage-affected**, because 56.6% of its images have a near-duplicate in the official
training set.

| evaluation set | macro-F1 | balanced accuracy | accuracy | tumor sensitivity | tumor specificity |
|---|---|---|---|---|---|
| internal_test (headline, D-018) | 0.9712 [0.9582, 0.9831] | 0.9714 [0.9586, 0.9831] | 0.9704 [0.9569, 0.9829] | 0.9974 [0.9932, 1.0000] | 0.9950 [0.9839, 1.0000] |
| official — paper-comparable, leakage-affected: 56.6% near-duplicates | 0.9702 [0.9579, 0.9812] | 0.9692 [0.9559, 0.9811] | 0.9690 [0.9564, 0.9808] | 0.9965 [0.9918, 1.0000] | 0.9714 [0.9346, 1.0000] |
| clean_t1 (sensitivity analysis) | 0.9282 [0.8809, 0.9636] | 0.9374 [0.8847, 0.9797] | 0.9693 [0.9499, 0.9858] | 0.9966 [0.9884, 1.0000] | 1.0000 [1.0000, 1.0000] |
| clean_t2 (sensitivity analysis) | 0.9003 [0.8357, 0.9557] | 0.9212 [0.8613, 0.9748] | 0.9558 [0.9298, 0.9797] | 0.9947 [0.9835, 1.0000] | 1.0000 [1.0000, 1.0000] |

Segmentation (per image, foreground only, tumor images):

| evaluation set | tumor images | Dice mean | Dice median | IoU mean | no-tumor images with a false mask |
|---|---|---|---|---|---|
| internal_test (headline, D-018) | 779 | 0.8611 [0.8427, 0.8757] | 0.9179 [0.9097, 0.9264] | 0.7835 [0.7634, 0.7997] | 2 / 200 |
| official — paper-comparable, leakage-affected: 56.6% near-duplicates | 860 | 0.8534 [0.8394, 0.8659] | 0.9249 [0.9185, 0.9306] | 0.7798 [0.7645, 0.7942] | 1 / 140 |
| clean_t1 (sensitivity analysis) | 290 | 0.7596 [0.7281, 0.7913] | 0.8683 [0.8429, 0.8865] | 0.6690 [0.6361, 0.7017] | 0 / 134 |
| clean_t2 (sensitivity analysis) | 189 | 0.7436 [0.7001, 0.7854] | 0.8536 [0.8301, 0.8779] | 0.6514 [0.6100, 0.6942] | 0 / 105 |

Plane classifier accuracy on the internal test: 0.9990 [0.9967, 1.0000].

Orientation cue: tumor-only measures (sensitivity, segmentation, location, Grad-CAM) are not expected to depend on it; no-tumor specificity and overall accuracy may be helped by it.

## Training data

The development split of the BRISC 2025 training set (grouped 5-fold; models trained on all folds but the selection fold). Images
of the internal test, the official test, label conflicts and visually confirmed CT images were not used for training. Backbones
started from ImageNet-pretrained weights.

## Known limitations

- **Orientation:** the classifier uses image orientation as a cue (many no-tumor coronal and sagittal training-set images are
  rotated or inverted). A rotated tumor slice can be answered "no tumor". On validation, a 90° clockwise turn flipped
  77 / 624 tumor images to "no tumor".
- **Resolution:** original image size differs between classes. A probe using only that size reaches macro-F1
  0.5292 [0.4798, 0.5795] on the internal test.
- **CT images:** BRISC, described as MRI, contains 67 visually confirmed CT images, mostly
  labelled no-tumor. They were excluded, but the finding shows that source cues exist in this data.
- Suspected non-T1-CE (FLAIR-like) images remain, mostly in no-tumor.
- **Side words (location):** image left is the patient's right only if the image follows the radiological display convention.
  This cannot be checked from pixels, and the dataset contains mirrored copies.
- One 2D slice, T1 contrast-enhanced only. No patient identifiers, so patient-level leakage cannot be ruled out.
- Lower scores on the clean subsets (tables above), mainly for glioma segmentation.
- Results were computed on GPU in bfloat16; borderline images can get a different answer on CPU.

## Checksums

| run ID | role | file | bytes | sha256 |
|---|---|---|---|---|
| P3-CLS-006 | classifier | `P3-CLS-006__best.pt` | 94367661 | `b3b4929c25ffe0941444504e86f5670b768b11778e50d278ed2a0db5f8c75e7f` |
| P3-CLS-006 | classifier | `P3-CLS-006__config.yaml` | 2057 | `e2596c465fb2b602728b8a58a7ca1757045e18d8d3d027b406191979202bfe5d` |
| P3-CLS-006 | classifier | `P3-CLS-006__calibration.json` | 36 | `ee1d081551536ea9fae1d222628fbeeebede4afd1c62b86223c59ee010ceb3d1` |
| P3-CLS-006 | classifier | `P3-CLS-006__threshold.json` | 345 | `93db6d7d54c86ae2bfd3b9d5c07dfb51e55f8aa0ecb502f4702ca7f92bcca7d1` |
| P3-PLN-002 | plane | `P3-PLN-002__best.pt` | 16321253 | `a5fc677748e5189e7a3454e3d7b4386c95144fd5574f973dda426a6344d0372b` |
| P3-PLN-002 | plane | `P3-PLN-002__config.yaml` | 2064 | `23c2b505add96ffe40d6fc3434b81af1bc04498b8c770aa35ad78759e6098241` |
| P4-SEG-005 | segmenter | `P4-SEG-005__best.pt` | 97903999 | `f6718e77f54e6b241b9b5756a8752b41e7073be69c3e3f482557aa7f5cc6dde9` |
| P4-SEG-005 | segmenter | `P4-SEG-005__config.yaml` | 2172 | `c0cdf5adb4a4f50ee35475b38e5372f817681fe41a474f580961ac33a286642b` |
| P4-SEG-005 | segmenter | `P4-SEG-005__postprocess.json` | 341 | `61e76284468a97f55b3af9d4b964296ef169a3b77d9489eee01597b082fb8890` |
| P4-SEG-005 | segmenter | `P4-SEG-005__seg_meta.json` | 245 | `66ea2f7fc837d2958aadc1604c9bc21b5dccf3a05cd5cdc3a7950f411a683158` |

## How to verify

Download all files of this repository into one folder, then run `sha256sum -c SHA256SUMS.txt`. With the project code,
`make models MODELS_SOURCE=hf` downloads a pinned revision and checks every file against the sha256 list in the repository.

PyTorch checkpoints are pickle files. Load them only after the checksum matches.

## Code access

The code is in a public repository (since 2026-12-01): https://github.com/Yahiaelgayarrr/brain-tumor-mri.

## Credit and licence

Weights: CC BY 4.0.

Trained on **BRISC 2025** (CC BY 4.0): Fateh et al., *BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification*,
arXiv:2506.14318 (preprint); Kaggle `briscdataset/brisc2025`, DOI 10.34740/kaggle/ds/7632487.

Source datasets as recorded for this project:

- J. Cheng, *Brain tumor dataset*, figshare (2017), DOI 10.6084/m9.figshare.1512427.
- M. Nickparvar, *Brain Tumor MRI Dataset*, Kaggle (2021), BRISC's parent corpus, which combines figshare, SARTAJ and Br35H
  (as described in the BRISC paper).
