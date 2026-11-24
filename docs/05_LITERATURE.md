# Literature

Verification status (checked 2026-11-23 by the Director):
✅ verified (source opened) · ☑️ standard reference, details from memory, confirm DOI before the report · ⛔ not found — do not cite until a source is located.
Preprints are marked "not peer-reviewed".

## 1. Dataset sources
| Ref | What it is | Key facts we use | Status |
|---|---|---|---|
| Fateh et al., *BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification*, arXiv 2506.14318 v5 (2026); Kaggle `briscdataset/brisc2025`, DOI 10.34740/kaggle/ds/7632487 | Primary dataset | 6,000 T1-CE slices; class/plane tables; 4,793 masks; dedup before split; same-subject separation across splits not guaranteed; manifest with sha256; baselines: U-Net 75.7 weighted mIoU (foreground, weighted by tumor-type counts), EfficientNet-B0 99.20%, ResNet50 98.20% | ✅ (preprint) |
| Cheng, *Brain tumor dataset*, figshare (2017), DOI 10.6084/m9.figshare.1512427 | Source inside BRISC | 3,064 slices, 233 patients, patient IDs + masks | ✅ (via refs of 2610.00421) |
| Nickparvar, *Brain Tumor MRI Dataset*, Kaggle (2021) | BRISC's parent corpus | figshare + SARTAJ + Br35H; no-tumor from Br35H | ✅ (via BRISC paper) |
| Hira et al., *BDNeuro-MRI*, Mendeley Data v8 (2026), DOI 10.17632/zwr4ntf94j.8 | Optional external test | 5,941 T1-CE images, Epic & CSCR Hospital, Bangladesh; 70/15/15 split | ✅ |

## 2. Classic methods (figshare era)
| Ref | Problem solved | How | What we adopt | Status |
|---|---|---|---|---|
| Cheng et al. 2015, *PLoS ONE* 10(10): e0140381 | First 3-class benchmark on figshare | Tumor-region augmentation + ring-form partition, handcrafted features (up to 91.28%) | Dataset origin; motivation for learned features | ✅ (citation) / ☑️ (91.28%) |
| Deepak & Ameer 2019, *Comput Biol Med* | Small-data classification | GoogLeNet transfer features + SVM/KNN, patient-level 5-fold (~98%) | Transfer learning from ImageNet; patient-level evaluation | ☑️ |
| Swati et al. 2019, *Comput Med Imaging Graph* | Fine-tuning depth | VGG19 block-wise fine-tuning, 5-fold on 233 patients (~96.13%) | Full fine-tuning of pretrained backbones | ☑️ |
| Badža & Barjaktarović 2020, *Applied Sciences* | Evaluation protocol | Custom 22-layer CNN at 256²; record-wise 95.40% vs subject-wise 84.45% | Group-aware splits (D-006); "augmentation adds images, not patients" | ☑️ |

## 3. Leakage, shortcuts and honest evaluation (2021–2026)
| Ref | Problem solved | How | What we adopt | Status |
|---|---|---|---|---|
| Vangala et al., *Scores That Hold, Benchmarks That Leak*, arXiv 2610.00421 (Sep 2026) | Measures 3 contamination layers (duplicate, patient, source) | NCC ≥ 0.98 duplicates (28.8% of Nickparvar test has a train near-twin); figshare patient recovery (95.5% of traceable test images share a patient with train); header-only probe 0.959 BA; dHash flags 93% of a clean control; dedup changes BA by only −0.009 | NCC method + sweep (D-005); header/shortcut probe (D-004); "stable score ≠ clean benchmark" framing (D-007); released patient mapping (optional P8) | ✅ (preprint, not peer-reviewed) |
| Asare, *Benchmarking CNNs, ViTs and Foundation Models…*, arXiv 2611.11793 (Nov 2026) | Leakage-aware benchmark with external validation | Grouped validation; validation-only temperature/thresholds; test once; clean subset (773 imgs) 90.3–91.7% vs 94.5–95.6% official; BDNeuro external after dup screening (72% overlap) 77.6–95.0%; Grad-CAM pointing game ≤ 25.5%; background removal −0.4 to −1.3 pp, brain removed → near chance | Test isolation (D-006, D-011); quantitative XAI (D-016); external-test screening (P8) | ✅ (preprint, not peer-reviewed) |
| Yagis et al. 2021, *Scientific Reports* 11:22544 | Leakage in 2D-slice brain MRI | Slice-level vs subject-level splits | Supports D-006 | ✅ (citation) |
| Kapoor & Narayanan 2023, *Patterns* 4(9):100804 | Leakage taxonomy across ML science | Review | Background for the report | ✅ (citation) |
| Veneri 2026, *PeerJ Computer Science* 12:e3643, *Interpretable four-class brain tumor MRI classification using a fine-tuned ResNet50* | Explainable ResNet50 classifier | Fine-tuned ResNet50 + Grad-CAM++ | ResNet50 as compared backbone (D-010); contrast: qualitative vs our quantitative XAI | ✅ (exists) / ⛔ (96.67%, macro-F1 0.9658 not yet confirmed) |
| Mia et al. 2026, *EJCSIT* 14(7):38–55, leakage-aware dual-backbone ensemble | Leakage-aware protocol on the 7,200-image set | Exact dedup + near-dup grouping, group-stratified split | Optional related-work mention | ✅ (found, not reviewed in depth) |

## 4. Methods and tools
| Ref | Use | Status |
|---|---|---|
| Ronneberger et al. 2015, U-Net (MICCAI) | Model B architecture | ☑️ |
| Tan & Le 2019, EfficientNet (ICML) | Backbone | ✅ (citation) |
| He et al. 2016, ResNet (CVPR) | Backbone / U-Net encoder | ✅ (citation) |
| Selvaraju et al. 2017, Grad-CAM (ICCV) | XAI method | ✅ (citation) |
| Guo et al. 2017, *On Calibration of Modern Neural Networks* (ICML) | Temperature scaling, ECE | ☑️ |
| Adebayo et al. 2018, *Sanity Checks for Saliency Maps* (NeurIPS) | Optional randomization check | ☑️ |
| jacobgil/pytorch-grad-cam (GitHub) | Grad-CAM implementation | ☑️ |
| qubvel/segmentation_models.pytorch, huggingface/pytorch-image-models (timm) | Model libraries | ☑️ |

## 5. Not found — do not cite yet (⛔)
| Claimed ref | Note |
|---|---|
| *Diagnostics* 2026, 16(21):3485, leakage-aware patient-grouped benchmark | Not found by search (2026-11-23) |
| Research Square rs-11078963 (patient leakage preprint) | Not found |
| Zenodo 23988849 (leakage-aware CNN code, CPU latency) | Not found |
| github.com/ardayunianta/brain-mri-leakage-benchmark | Not found |

## 6. Claims ledger (numbers from the original brief)
| Claim | Source | Status |
|---|---|---|
| Nickparvar test: 28.8% near-twins in train | arXiv 2610.00421 Table I | ✅ |
| Header-only features: 0.959 balanced accuracy (binary) | arXiv 2610.00421 Table V | ✅ |
| dHash flags 93% of a clean control set | arXiv 2610.00421 §II-A | ✅ |
| Grad-CAM pointing game ≤ 25.5% vs expert masks | arXiv 2611.11793 §4.11 | ✅ |
| Background removal costs 0.4–1.3 pp; brain removed ≈ chance | arXiv 2611.11793 §4.10 | ✅ |
| Clean-subset accuracy ≈ 90–92% | arXiv 2611.11793 (90.3–91.7%) | ✅ |
| Deduplicated external 77.6–95% | arXiv 2611.11793 (BDNeuro) | ✅ |
| Record-wise 95.40% vs subject-wise 84.45% | Badža & Barjaktarović 2020 | ☑️ |
| 79% of test images share a duplicate group with train; 99.22% → 99.42% after dedup | unknown | ⛔ |
| 99.12% (patient in train) vs 93.60% (not); patient-disjoint 5-fold 95.19% | unknown (possibly Diagnostics 3485) | ⛔ |
| Size/aspect/colour mode alone 91.8% tumor vs no-tumor; 8×8 thumbnails 78.9% 4-class | unknown | ⛔ |
| ~28 candidate label errors (confident learning) | unknown | ⛔ |
| Leakage-aware fine-tuned CNNs ≈ 93.6–94.7% | unknown | ⛔ |
