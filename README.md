<!-- generated from docs/templates/README.md.tmpl by `make public-docs`; edit the template, not this file -->
# Brain Tumor MRI — Detection, Type Classification and Localization

[![CI](https://github.com/Yahiaelgayarrr/brain-tumor-mri/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yahiaelgayarrr/brain-tumor-mri/actions/workflows/ci.yml)
[![Docker](https://github.com/Yahiaelgayarrr/brain-tumor-mri/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/Yahiaelgayarrr/brain-tumor-mri/actions/workflows/docker.yml)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Model on Hugging Face](https://img.shields.io/badge/model-Hugging_Face-yellow)](https://huggingface.co/yahiaelgayarrr/brain-tumor-mri)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Yahiaelgayarrr/brain-tumor-mri/badge)](https://scorecard.dev/viewer/?uri=github.com/Yahiaelgayarrr/brain-tumor-mri)

A graduation project that takes one 2D contrast-enhanced T1 MRI slice (BRISC 2025) and answers three questions, and measures
how much of the usual benchmark performance survives a leakage-aware evaluation. It has a classifier, a plane classifier, a U-Net
segmenter, rule-based location text, Grad-CAM and a local Streamlit app.

> **Research prototype for education. Not a medical device. Not for diagnosis or treatment decisions.**

## The three questions

1. **Detect:** is there a tumor?
2. **Type:** glioma, meningioma or pituitary?
3. **Where:** segmentation mask, bounding box and a location sentence.

## Headline results

The **internal test** (a grouped hold-out carved from the official training set) is the headline. The **official test** row is
only paper-comparable: it is **leakage-affected**. Estimate [95% cluster-bootstrap interval], values are fractions. Every value,
with its source file and key, is in [docs/RESULTS.md](docs/RESULTS.md).

### Detection and type (classifier, primary decision rule)

| evaluation set | macro-F1 | balanced accuracy | accuracy | tumor sensitivity | tumor specificity |
|---|---|---|---|---|---|
| internal_test (headline, D-018) | 0.9712 [0.9582, 0.9831] | 0.9714 [0.9586, 0.9831] | 0.9704 [0.9569, 0.9829] | 0.9974 [0.9932, 1.0000] | 0.9950 [0.9839, 1.0000] |
| official — paper-comparable, leakage-affected: 56.6% near-duplicates | 0.9702 [0.9579, 0.9812] | 0.9692 [0.9559, 0.9811] | 0.9690 [0.9564, 0.9808] | 0.9965 [0.9918, 1.0000] | 0.9714 [0.9346, 1.0000] |
| clean_t1 (sensitivity analysis) | 0.9282 [0.8809, 0.9636] | 0.9374 [0.8847, 0.9797] | 0.9693 [0.9499, 0.9858] | 0.9966 [0.9884, 1.0000] | 1.0000 [1.0000, 1.0000] |
| clean_t2 (sensitivity analysis) | 0.9003 [0.8357, 0.9557] | 0.9212 [0.8613, 0.9748] | 0.9558 [0.9298, 0.9797] | 0.9947 [0.9835, 1.0000] | 1.0000 [1.0000, 1.0000] |

### Where: segmentation (per image, foreground only, tumor images)

| evaluation set | tumor images | Dice mean | Dice median | IoU mean | no-tumor images with a false mask |
|---|---|---|---|---|---|
| internal_test (headline, D-018) | 779 | 0.8611 [0.8427, 0.8757] | 0.9179 [0.9097, 0.9264] | 0.7835 [0.7634, 0.7997] | 2 / 200 |
| official — paper-comparable, leakage-affected: 56.6% near-duplicates | 860 | 0.8534 [0.8394, 0.8659] | 0.9249 [0.9185, 0.9306] | 0.7798 [0.7645, 0.7942] | 1 / 140 |
| clean_t1 (sensitivity analysis) | 290 | 0.7596 [0.7281, 0.7913] | 0.8683 [0.8429, 0.8865] | 0.6690 [0.6361, 0.7017] | 0 / 134 |
| clean_t2 (sensitivity analysis) | 189 | 0.7436 [0.7001, 0.7854] | 0.8536 [0.8301, 0.8779] | 0.6514 [0.6100, 0.6942] | 0 / 105 |

- Classifier then U-Net on the internal test: mean Dice 0.8586 [0.8392, 0.8735] (a missed tumor counts as 0);
  useful masks (Dice ≥ 0.5): 747 / 779.
- Location text from the predicted mask agrees with the text from the expert mask on all three words:
  0.9083 [0.8800, 0.9321].
- Plane classifier accuracy (internal test): 0.9990 [0.9967, 1.0000].

## Key findings

- **The official test leaks.** 56.6% of official test images
  (566 / 1000) have a near-duplicate in the official training set.
- **CT inside an MRI dataset.** 67 visually confirmed CT images were found and excluded
  from training and from every set except the official test.
- **Resolution is a source cue.** A probe that sees only the original crop size reaches macro-F1
  0.5292 [0.4798, 0.5795] on the internal test.
- **Orientation is a source cue the classifier uses.** Rotated or inverted dev images in the visual review: no-tumor coronal
  37 / 45 and sagittal 41 / 45, tumor coronal
  0 / 63 and sagittal 0 / 63. Orientation cue: tumor-only measures (sensitivity, segmentation, location, Grad-CAM) are not expected to depend on it; no-tumor specificity and overall accuracy may be helped by it.
- **Exploratory, post-hoc: the leak shows where a copy can act.** The official macro-F1 is not higher than the internal one
  (0.9702 against 0.9712). But official tumor images whose near-copy was among the model's training images
  scored accuracy 1.000 (n 372), against
  0.952 [0.924, 0.977] with no copy (n 294).
  Caveat: the two groups differ in class mix (glioma 45 / 372 with a copy vs 185 / 294 without; meningioma 182 / 372 vs 28 / 294), so the gap is not an exact measure of memorization.
  The split was defined after the overall score was known (`reports/metrics/p3_eval_official.json` →
  `leakage_by_partner_location`; D-018 outcome note).

### What the model does and does not rely on

| check | result | reading |
|---|---|---|
| tumor images downscaled to imitate the other resolution (internal test) | flipped to no-tumor: 0 / 731 | little reliance on resolution for these images |
| tumor images turned 90° clockwise (validation) | flipped to no-tumor: 77 / 624 | **relies** on orientation |
| tumor images mirrored left-right (validation, control) | flipped to no-tumor: 0 / 624 | little reliance on left-right |
| Grad-CAM peak inside the expert mask (internal test) | 0.3042 [0.2617, 0.3491] against 0.1515 [0.0960, 0.2100] for a centre guess | attention is on the tumor more often than a guess, but mostly the peak is outside it |
| the same, pituitary only | 0.1765 [0.1259, 0.2376] against 0.3080 [0.1894, 0.4433] | **worse** than the centre guess |
| no-tumor images: Grad-CAM energy on edge ring and background | 0.0706 [0.0640, 0.0783] of the energy on 0.4692 [0.4542, 0.4873] of the area | attention does not sit on edges; global cues are not ruled out |

## Screenshots

All three show development (validation) images.

![App answer for a meningioma sample](reports/figures/p6_app_tumor.png)
*Meningioma sample `brisc2025_train_02420_me_sa_t1.jpg`: answer, probabilities, mask and box, location sentence, Grad-CAM.*

![App answer for a no-tumor sample](reports/figures/p6_app_notumor.png)
*No-tumor sample `brisc2025_train_02631_no_ax_t1.jpg` (named in `configs/p6_app.yaml`): answer, probabilities, "No tumor region
found.", Grad-CAM. Visual impression: FLAIR-like appearance (D-019 limitation: suspected non-T1-CE no-tumor images).*

![App missed-tumor warning for a rotated slice](reports/figures/p6_app_rotation_warning.png)
*Tumor slice uploaded rotated: answered "no tumor", with the missed-tumor warning above the answer.*

## Quick start

Needs Linux (developed on Ubuntu under WSL2), `git`, `make` and [`uv`](https://docs.astral.sh/uv/). The pinned PyTorch build is for CUDA 13.2.
The repository is public (since 2026-12-01), so cloning needs no account. With the source archive, unzip it and `cd` into the
folder instead of cloning.

```bash
git clone https://github.com/Yahiaelgayarrr/brain-tumor-mri.git
cd brain-tumor-mri
```

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cu132
uv pip install --python .venv/bin/python -r requirements.txt -c constraints.txt
uv pip install --python .venv/bin/python -e . --no-deps
make models MODELS_SOURCE=hf
make app
```

Without a CUDA GPU the app runs on the CPU (slower; borderline answers can differ). Open http://localhost:8501. Upload a PNG or JPG slice. The sample picker appears only when the dataset and the split lists have
been built (full reproduction).

`make models MODELS_SOURCE=hf` is the public path: it downloads from
[huggingface.co/yahiaelgayarrr/brain-tumor-mri](https://huggingface.co/yahiaelgayarrr/brain-tumor-mri) at revision `14ba37fa390eba72133a891f85770eb8a0fb296c`, with no login, and
checks every file against the sha256 list in `configs/models.yaml`. `make models` fetches the same files from the GitHub
release `models-v1` of this public repository (since 2026-12-01), also with no login.

## Run with Docker

A CPU-only image of the app and the `btmri` command line is published by CI to
`ghcr.io/yahiaelgayarrr/brain-tumor-mri` (linux/amd64 only; the compressed layers of the first published build are
821,138,504 bytes). It carries the checksummed weights and
needs no network at run time. How it is built, what its checks prove and its known findings: [docs/DOCKER.md](docs/DOCKER.md).

**Pull and run**, with the hardening flags (read-only root, no capabilities, no privilege gain):

```bash
docker pull ghcr.io/yahiaelgayarrr/brain-tumor-mri:edge     # follows main; after the release: :1.1.0
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
           -p 127.0.0.1:8501:8501 ghcr.io/yahiaelgayarrr/brain-tumor-mri:edge
```

Open http://localhost:8501. Add `--network none` (and drop `-p`) to run the command line with no network at all, for example
`docker run --rm --network none --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges ghcr.io/yahiaelgayarrr/brain-tumor-mri:edge btmri about`.

**Build it yourself** from the committed files (`make docker-build`, then `make docker-run`), or with **Compose**, which sets
the same flags, a memory limit and the healthcheck:

```bash
docker compose up -d            # add --build to build from this folder instead of pulling
docker compose down
```

**CPU answers.** The image computes in fp32 on the CPU; the reported results were computed on the GPU in bf16. On the
784 validation images the container gave the same decision as the saved GPU
decision for 780
(`reports/metrics/p8a_k12_container_cpu.json`). Borderline images can get another answer.

Verify what you pulled (digest, attestation, SBOM, provenance): [docs/ENGINEERING.md](docs/ENGINEERING.md#how-to-verify-an-image).

## Full reproduction

Needs the quick-start environment, the released models (above; `make reproduce` reads their configurations) and, for the raw
data, a Kaggle API token installed at `~/.kaggle/kaggle.json` (never commit it). The BRISC data is downloaded only if
`data/raw` is absent.

```bash
make reproduce
```

In a clone whose `data/processed` is already built, use `make reproduce FORCE=1` (the old folder is moved aside). Each run of
the `repro-weights` stage re-runs the released models on the test sets to compare saved outputs, and appends rows to the
test-set log in `docs/03_EXPERIMENTS.md`.

Measured on: NVIDIA GeForce RTX 5070 Laptop GPU, 20 CPU threads. All times are from one end-to-end
`make reproduce FORCE=1` run (`reports/metrics/p7_repro_final.json`):

| stage | what it does | uses | wall time (s) |
|---|---|---|---|
| `raw` | check sha256 of `data/raw` (download only if absent; not needed in this run) | CPU | 6.3 |
| `models` | verify the released files (download only if absent; nothing downloaded in this run) | CPU | 0.2 |
| `repro-data` | rebuild `data/processed` and compare | CPU and GPU | 2119.9 |
| `repro-retrain` | retrain classifier, plane, segmenter; compare on validation | GPU | 1309.9 |
| `repro-weights` | released models reproduce the saved predictions | GPU | 105.9 |
| `results` | regenerate `docs/RESULTS.md` | CPU | 3.4 |
| `check-docs STRICT=1` | verify cited paths and docs | CPU | 3.4 |
| **total** | the whole chain, one command | | 3548.9 |

Reproduction was shown on the same machine and environment. Another GPU or torch build may differ in the last bits, and another
seed gives a different model. It was run in a git clone, not from the source archive.

## Reproducibility

| what was checked | result | source |
|---|---|---|
| raw files matching the checksums | 15,591 / 15,591 | `reports/metrics/p7_repro_data.json` |
| processed data rebuilt from raw: files that had to be byte-identical and differ | 0 / 16801 | `reports/metrics/p7_repro_data.json` |
| retrained from scratch (validation only): checks within tolerance | 8 / 8, largest absolute difference Δ = 0.0 | `reports/metrics/p7_repro_retrain.json` |
| retrained weight tensors that differ from the released ones (this machine) | 0 of 958: bit-identical | `reports/metrics/p7_repro_retrain.json` |
| released weights reproduce the saved predictions, test sets included (exception E-P7: equality only) | 18 / 18 exact | `reports/metrics/p7_repro_weights.json` |
| one command, end to end | 3548.9 s, all stages passed; 14 / 14 rewritten records equal apart from run bookkeeping | `reports/metrics/p7_repro_final.json` |

## Repository map

| path | content |
|---|---|
| `src/btmri/` | package: audit, data, preprocessing, models, train, eval, xai, location, inference, report |
| `configs/` | YAML configurations; `models.yaml` (checksums), `models_hf.yaml` (mirror) |
| `app/` | Streamlit app (thin UI over `src/btmri/inference`) |
| `scripts/` | model download and release helpers |
| `tests/` | pytest suite |
| `reports/` | metrics JSON, predictions, figures, environment snapshots |
| `docs/` | charter, plan, decision records, data audit, [results](docs/RESULTS.md), [app and inference](docs/APP.md), [engineering](docs/ENGINEERING.md), [container](docs/DOCKER.md), phase logs |
| `.github/`, `Dockerfile`, `compose.yaml` | CI/CD workflows and the container |
| `data/`, `models/`, `logs/` | local only, not in git |

## Limitations

- Not a medical device, not externally validated, no clinical claim.
- One 2D slice, T1 contrast-enhanced; no 3D, no lobe names, no grading.
- No patient identifiers in BRISC: patient-level leakage is reduced by grouping but cannot be ruled out.
- Source cues (orientation, resolution, CT, suspected FLAIR-like images) can help no-tumor decisions.
- Patient left/right cannot be verified from pixels. Vertical words assume an upright slice. Tilted slices were not tested.
- Grad-CAM is model attention, not proof; weak for pituitary and small tumors.
- Scores are lower on the official clean subsets, mainly for glioma segmentation.
- CPU and GPU arithmetic differ for borderline images.

## Access for examiners

- **Public repository (since 2026-12-01):** read it in the browser or clone it; no account is needed.
- **Source archive (without `git`):** `make archive REF=v1.0.1` writes `dist/brain-tumor-mri-v1.0.1.zip`; after the
  v1.1.0 release use `make archive REF=v1.1.0`. It holds tracked files only: no data and no weights (use
  `make models MODELS_SOURCE=hf`).

## Dataset credit and licences

Data: **BRISC 2025**, CC BY 4.0. Fateh et al., *BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification*,
arXiv:2506.14318 (preprint); Kaggle `briscdataset/brisc2025`, DOI 10.34740/kaggle/ds/7632487. The data is not included here.
Source datasets as recorded in [docs/05_LITERATURE.md](docs/05_LITERATURE.md): J. Cheng, figshare brain tumor dataset (2017),
DOI 10.6084/m9.figshare.1512427; M. Nickparvar, *Brain Tumor MRI Dataset*, Kaggle (2021), which combines figshare, SARTAJ and
Br35H (as described in the BRISC paper).

- **Code:** MIT ([LICENSE](LICENSE)), Copyright (c) 2026 Yahia El Gayar.
- **Released model weights:** CC BY 4.0. Public mirror:
  [huggingface.co/yahiaelgayarrr/brain-tumor-mri](https://huggingface.co/yahiaelgayarrr/brain-tumor-mri), pinned revision `14ba37fa390eba72133a891f85770eb8a0fb296c`.
- **Screenshots** show BRISC images (CC BY 4.0).
- **Medical disclaimer:** research and education only. This is not a medical device and must not be used for diagnosis or
  treatment decisions.

## How this project was built (AI assistance)

Yahia El Gayar directed this project and built it with Claude (Anthropic) in three roles:
- **Director** (a Claude chat): owned the plan and the decision records, and wrote each phase's acceptance.
- **Sub-Director** (a Claude chat per phase): turned each phase brief into task prompts and checked the results.
- **Builder** (Claude Code): wrote and ran the code, and wrote the logs and reports, following those prompts.

Yahia set the goals, chose among the options, ran all sessions on his own laptop, reviewed the results and approved each phase. Decisions and amendments are in `docs/02_DECISIONS.md`; briefs, logs, reports and Sub-Director start prompts are in `docs/phases/`. Individual task prompts are not stored in the repo.
