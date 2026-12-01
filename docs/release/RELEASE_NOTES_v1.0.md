<!-- generated from docs/templates/RELEASE_NOTES_v1.0.md.tmpl by `make public-docs` -->
# v1.0 — release notes

> **Research prototype for education. Not a medical device. Not for diagnosis or treatment decisions.**

## Summary

Detection, type classification and localization of brain tumors on single contrast-enhanced T1 MRI slices (BRISC 2025), with a
leakage-aware evaluation, a local app, and a reproduction from raw data. Headline numbers are from the internal test.

## Headline results

Classifier, primary decision rule, estimate [95% cluster-bootstrap interval]. The official row is paper-comparable and
**leakage-affected** (56.6% near-duplicates).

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

All values with their sources: `docs/RESULTS.md`.

## Reproduction results (R1–R4)

| check | result |
|---|---|
| R1 fresh clone and environment: all checks passed | True |
| R1 released files verified by sha256 | 10 / 10 |
| R2 processed files that had to be identical and differ | 0 / 16801 |
| R2 passed | True |
| R3 retrain checks within tolerance (validation only) | 8 |
| R3 checks outside tolerance | 0 |
| R4 released weights reproduce saved predictions | all comparisons within tolerance |
| R4 comparisons with verdict EXACT | 18 / 18 |

Same machine, environment and seed. Other GPUs may differ in the last bits.

One end-to-end `make reproduce FORCE=1` run: 3548.9 s in total (raw 6.3, models 0.2, repro-data 2119.9, repro-retrain 1309.9, repro-weights 105.9, results 3.4, check-docs 3.4 s).

## Model files and checksums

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

## Download

- **Public:** https://huggingface.co/yahiaelgayarrr/brain-tumor-mri (revision `14ba37fa390eba72133a891f85770eb8a0fb296c`), or `make models MODELS_SOURCE=hf`.
- **Collaborators:** GitHub release `models-v1` of this repository: `gh auth login`, then `make models`.

## Known limitations

- Research prototype; not externally validated.
- The classifier uses image orientation as a cue; resolution, CT and suspected FLAIR-like images are further source cues.
- No patient identifiers: patient-level leakage cannot be ruled out.
- One 2D slice; patient left/right cannot be verified from pixels; Grad-CAM is model attention only.
- GPU (bfloat16) and CPU can differ on borderline images. Reproduction was not tested on another machine.

## v1.0.1 (docs-only)

Release notes finalized, Phase 7 report status updated, reproduction-log note added. Code, data pipeline and model weights are identical to v1.0.
