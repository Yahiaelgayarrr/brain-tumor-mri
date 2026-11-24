# Project Charter — Brain Tumor MRI: Detection, Type Classification and Localization

| Field | Value |
|---|---|
| Owner | Yahia El Gayar (solo) |
| Programme | AMIT Learning — AI & Data Science Diploma, graduation project |
| Charter version | 1.1 (2026-11-24 — headline test changed to internal grouped hold-out, D-018) |
| Status | Approved by Director |
| Change control | Any change to scope, success criteria or deadlines requires a decision record in `docs/02_DECISIONS.md` |

## 1. Problem statement
Brain tumors seen on contrast-enhanced T1 MRI must be detected, typed and located. Public deep-learning
benchmarks in this data family report 97–99% accuracy, but 2025–2026 audits show those numbers are
inflated by duplicate images, same-patient leakage and source-dataset shortcuts. This project builds a
complete detection → classification → localization prototype **and** measures how much of its
performance survives leakage-aware evaluation.

## 2. Goals — three questions for one MRI slice
1. **Detection:** is there a tumor? (tumor / no tumor)
2. **Classification:** which type? (glioma / meningioma / pituitary)
3. **Localization:** where? (segmentation mask, bounding box, human-readable location text)

Plus one cross-cutting goal: **honest evaluation** — every headline number is reported on a leakage-reduced
internal grouped hold-out (D-018) *and* on the official BRISC test set (paper-comparable), with the gap explained.
P1 found that 56.6% of the official test images have a near-duplicate (mostly mirrored copies) in the official train set;
this finding is itself a headline result.

## 3. Deliverables
| # | Deliverable | Due |
|---|---|---|
| 1 | Reproducible git repository (code, configs, one-command re-run, trained models or download instructions) | 2026-12-01 |
| 2 | Streamlit demo: upload → tumor yes/no → type + confidence → mask overlay + bounding box + location text + Grad-CAM, with disclaimer | 2026-12-01 |
| 3 | Documentation set (`docs/`), README, metrics JSON, figures | 2026-12-01 |
| 4 | Technical report | 2026-12-15 |
| 5 | Presentation slides | 2026-12-15 |
| 6 | Demo video | 2026-12-15 |
| 7 | Defense preparation (`docs/DEFENSE.md`, rehearsal) | 2026-12-15 |

## 4. In scope
- BRISC 2025 dataset (classification + segmentation tasks), single 2D slices.
- Full data audit following the course's 8 preprocessing rules, mapped to image data.
- Duplicate / near-duplicate audit (exact + flip/rotation-aware), source-shortcut probe.
- Image standardization (brain-contour crop, grayscale, fixed size, uniform format).
- Grouped (leakage-aware) validation; official + clean test evaluation.
- Model A: 4-class classifier (EfficientNet-B0 vs ResNet50, plus baselines).
- Model B: U-Net segmentation with pretrained encoder.
- Model C: plane classifier (axial / coronal / sagittal).
- Rule-based location description from mask + brain contour.
- Grad-CAM with quantitative evaluation against expert masks.
- Calibration (ECE, temperature scaling) and a sensitivity-oriented tumor threshold.
- Optional (P8, cut first): BDNeuro-MRI external test, figshare patient-ID recovery, ablations.

## 5. Out of scope (stated limitations)
- Clinical use. This is a **research prototype, not a medical device**.
- 3D volumes, multi-slice or multi-sequence (FLAIR/T2) input.
- Lobe-level anatomical localization (needs 3D atlas registration).
- Tumor grading, survival prediction, treatment recommendation.
- Guaranteed subject-independent splits (BRISC has no patient IDs; we reduce, measure and disclose
  residual risk instead).
- TensorFlow / Keras, model sizes beyond 8 GB VRAM (e.g., ViT-L, 512×512 large batches).

## 6. Data
| Dataset | Role | Notes |
|---|---|---|
| BRISC 2025 (Kaggle `briscdataset/brisc2025`, CC BY 4.0, arXiv 2506.14318) | Primary: train / val / official test | 6,000 T1-CE slices (5,000 train / 1,000 test), 4 classes, 3 planes, 4,793 radiologist-reviewed masks |
| BDNeuro-MRI (Mendeley 10.17632/zwr4ntf94j) | Optional external classification test | Only after near-duplicate screening against BRISC |
| Figshare (Cheng) PNG copy, Hugging Face `MedOtter/Figshare_Brain_Tumor` | Optional: recover patient IDs for a BRISC subset | Contained in BRISC, so never an independent test |
| Nickparvar, SARTAJ, PMRAM | Not used for evaluation | Overlap with BRISC / pre-augmented |

Class counts verified from paper Table 1 (D-001).

## 7. System overview (details in decision records)
1. **Preprocessing** (D-004): brain-contour crop → grayscale → resize; the crop box is stored so outputs
   map back to the original image.
2. **Model A** (D-009, D-010): single 4-class classifier; tumor probability = 1 − P(no tumor); tumor
   threshold chosen on validation for target sensitivity (D-011); temperature-scaled confidence.
3. **Model B** (D-013): U-Net (ResNet34 encoder), Dice + BCE loss; runs only if Model A says "tumor".
4. **Model C** (D-014): small plane classifier from filename labels.
5. **Location logic** (D-015): bounding box, centroid, patient side (axial/coronal only; image left =
   patient right), central vs peripheral, upper/lower or anterior/posterior, tumor % of brain area.
6. **Explainability** (D-016): Grad-CAM on Model A, scored against masks vs trivial baselines.

## 8. Evaluation protocol (summary)
- **Headline test (D-018):** an internal hold-out of ≈ 1,000 images carved from official train with
  StratifiedGroupKFold over split groups (duplicates + neighbouring slices), never used for training or selection.
- **Validation:** StratifiedGroupKFold (5 folds) on the remaining dev set (≈ 4,000), grouped by split group (D-006).
  Model selection on fold 0; final classifier recipe reported as 5-fold mean ± std.
- **Test isolation:** internal-test and official test are never used for any decision (threshold, temperature, epoch,
  architecture). Each final model is evaluated on each test set once; every evaluation is logged.
- **Reported test rows:** internal-test (headline) · official BRISC test (paper-comparable, labelled leakage-affected) ·
  official clean-t1 and clean-t2 (sensitivity analyses, D-007) · external (optional, P8). Bootstrap 95% CIs everywhere.
- **Red flag:** any accuracy ≥ 99% triggers a written leakage investigation before it is reported.

## 9. Success criteria
### 9a. Must-pass (rigor; failing any one = project not done)
- [ ] Every rubric step (1–8) has visible evidence (figure / table / metrics JSON) listed in `docs/06_RUBRIC_MAP.md`.
- [ ] Duplicate audit completed and reported (count, %, within- and cross-split, threshold sweep).
- [ ] Shortcut probe reported before and after standardization.
- [ ] No duplicate cluster spans train/val folds (automated test passes).
- [ ] All metrics reported on the internal-test (headline), the official test (paper-comparable) and the official clean subsets; per-class and per-plane breakdowns.
- [ ] Classification: accuracy, balanced accuracy, macro precision/recall/F1, ROC-AUC, confusion matrix, ROC curves, ECE — baseline vs final.
- [ ] Segmentation: Dice and IoU (per image; mean and median), compared with the BRISC baseline under a stated, matching metric definition.
- [ ] Grad-CAM evaluated quantitatively against masks, compared with trivial baselines.
- [ ] Every reported number traces to a `reports/metrics/*.json` file with config, seed, git hash and timestamp.
- [ ] Fresh-clone re-run reproduces headline numbers within tolerance (P7).
- [ ] App runs end-to-end and shows the disclaimer.

### 9b. Performance targets (soft; if missed, the gap is analysed, not hidden)
| Target | Value | Measured on |
|---|---|---|
| 4-class balanced accuracy | ≥ 92% | internal-test |
| Tumor detection sensitivity | ≥ 97% at the validation-chosen threshold | internal-test |
| Calibration | ECE ≤ 0.05 after temperature scaling | internal-test |
| Segmentation Dice (tumor images) | ≥ 0.80 mean | internal-test |
| Plane classifier accuracy | ≥ 95% | internal-test |
| Grad-CAM pointing game | clearly above the centre-point baseline | internal-test tumor images |

## 10. Rubric mapping (summary; full table with evidence paths in `docs/06_RUBRIC_MAP.md`, rationale in D-003)
| Rubric step | Image-data interpretation | Main evidence | Phase |
|---|---|---|---|
| 1 Load & explore | Per-image metadata table (class, plane, split, H, W, channels, colour mode, file size, intensity stats, brain-area fraction, mask area); sample grids per class × plane; type mismatches (RGB-stored grayscale, folder vs filename label, image/mask size mismatch) | `04_DATA_AUDIT.md` §1 | P1 |
| 2 Duplicates | MD5 exact copies + NCC near-duplicates (flip/rotation-aware), within and across splits; count and %; keep-first; causes (source overlap) | §2, threshold-sweep figure | P1 (detect), P2 (act) |
| 3 Missing values | Unreadable/corrupt files, missing masks, empty masks, misaligned/size-mismatched masks, label conflicts; % per category; drop if < 5%; imputation comparison demonstrated on metadata (clearly labelled) | §3 | P1 |
| 4 Outliers | Z-score, IQR and Isolation Forest on metadata features (size, aspect, brightness, contrast, brain fraction, mask area %); boxplots/scatter; handled by standardization (transform) or removal of corrupt/non-brain images; < 5% retained | §4 | P1, P2 |
| 5 Visualizations | ≥ 7: histograms/KDE, scatter, correlation heatmap, pairplot, class-balance bars, missing/outlier heatmap, duplicate-pair grid | §5 | P1 |
| 6 Imbalance | Image level (4-class and binary tumor/no-tumor), pixel level (tumor fraction); class weights vs weighted sampling vs augmentation (SMOTE rejected for pixels, reason documented); before/after plots | §6, P3 metrics | P1, P3, P4 |
| 7 Over/underfitting | Train/val gap table, grouped 5-fold CV, epoch curves, training-size learning curve; weight decay (L2), dropout, augmentation, early stopping | P3/P4 reports | P3, P4 |
| 8 Metrics | Section 9a list + Dice/IoU + ECE + Grad-CAM scores; baseline vs final | P3–P5, P7 | P3–P7 |

## 11. Constraints
- **Hardware:** Lenovo Legion 5 15IAX10, RTX 5070 Laptop 8 GB (sm_120), 32 GB RAM, Ubuntu on WSL2.
  Train plugged in, Performance mode, mixed precision.
- **Stack:** PyTorch only (never reinstall torch), timm, segmentation-models-pytorch, albumentations,
  grad-cam, OpenCV, scikit-learn, imbalanced-learn, pandas, matplotlib, seaborn, Streamlit.
- **Data location:** inside the WSL filesystem (never `/mnt/c`).
- **Team:** solo; nominal 4-week course duration compressed into ~8 days of main work.

## 12. Top risks (full register in `docs/01_PLAN.md`)
| Risk | Mitigation |
|---|---|
| Schedule slip (already −1 day) | Fixed cut list; extras cut before rigor |
| Duplicate / patient leakage (confirmed in P1: 56.6% of official test) | Internal grouped hold-out as headline test (D-018); clean subsets as sensitivity; disclose residual risk; optional patient-ID recovery |
| Source shortcut inflates scores | Standardization + shortcut probe before/after |
| Single GPU bottleneck | Write next-phase code while models train |
| Unverified 2026 citations | Verify each with a link before use; otherwise mark "unverified" |
| Model files near GitHub's 100 MB limit | Decide Git LFS vs release assets by P6 |

## 13. Roles and workflow
Director (claude.ai) plans, decides and reviews → Sub-Director (one claude.ai chat per phase) turns the
brief into Claude Code prompts and verifies → Builder (Claude Code in WSL) implements, runs, documents →
Yahia carries text between sessions, runs the Builder, reviews and learns. The repo docs are the single
source of truth.

## 14. Ethics and disclaimer
The app and report state: *"Research prototype for education. Not a medical device. Not for diagnosis or
treatment decisions."* Dataset licences (CC BY 4.0) are credited. No patient-identifying data is used.
