# Defense Notes

How to use: each phase adds (a) concepts explained in plain words and (b) 8–12 likely examiner questions with
short answers that cite our evidence. Before the defense, rehearse answers out loud, under 45 seconds each.

## Part A — The project story (draft; finalize in P8 with real numbers)
**60-second pitch.** Brain-tumor MRI classifiers in public benchmarks often report 98–99% accuracy, but recent audits
show those scores are inflated by duplicate images, the same patients on both sides of the split, and source-dataset
shortcuts. I built a full prototype that detects a tumor, names its type, segments it and describes where it is — and
evaluated it honestly: on the official test set and on a "clean" test set with look-alikes removed, with leakage-aware
validation, calibrated confidence and a quantitative check of whether the model's attention lands on the tumor.
Headline numbers: _TBD (P7)_.

## Part B — Project-level Q&A (decisions already made)
1. **Why not just report the 99% the paper gets?** Because ≥ 99% on this data family is a known leakage signal. We
   report the official number for comparability and a clean-test number for honesty, and explain the gap (D-007, D-012).
2. **Your data has no patient IDs. How can you claim no patient leakage?** We don't claim it. We reduce it (grouped
   splits by duplicate and look-alike clusters, D-005/D-006), measure what remains (two-tier clean test, D-007) and state the residual risk.
3. **Why one 4-class model instead of tumor/no-tumor first?** One model gives both answers; "tumor" = 1 − P(no tumor).
   A cascade doubles training and calibration and doesn't fix our hardest error, glioma vs meningioma (D-009).
4. **Why didn't you use SMOTE as the rubric suggests?** SMOTE mixes two samples. Mixing two brain scans creates an
   image of no real brain. We used class weights / weighted sampling for images and showed SMOTE where it is valid — on tabular probe features (D-008).
5. **Your classes are balanced — why talk about imbalance?** The 4 classes are, but tumor vs no-tumor is 79/21 in train
   and 86/14 in test, and tumor pixels are a tiny share of each image (D-008, D-013).
6. **How did you choose the tumor threshold, and why not 0.5?** On validation only, for ≥ 98% sensitivity, because
   missing a tumor is worse than a false alarm (D-011).
7. **What does temperature scaling do?** It rescales the model's confidence so "90% sure" is right about 90% of the
   time; it never changes the predicted class (D-011).
8. **Does Grad-CAM prove the model looks at the tumor?** No. We measure it: how often the heatmap's peak falls inside
   the radiologist's mask, compared with a trivial "point at the centre" guess (D-016).
9. **Why EfficientNet-B0 and ResNet50?** B0 is the strongest BRISC baseline and light; ResNet50 is the classic
   reference. Same recipe for both, so the comparison is fair (D-010).
10. **Why is the location text so simple — no lobes?** Lobe names need 3D atlas registration; we have single 2D slices.
    We describe position relative to the brain in the slice and state the limitation (D-015).
11. **What if removing duplicates doesn't change your score?** That is a published result too (arXiv 2610.00421): a stable
    score after deduplication doesn't prove a clean benchmark, because patient and source leakage remain. We report it either way.

## Part C — Phase entries
### P0 — Scaffolding
_Concepts:_ _TBD_ · _Q&A:_ _TBD_
### P1 — Data audit
_Numbers come from `reports/metrics/*.json`; paths are in `docs/04_DATA_AUDIT.md` and `docs/phases/PHASE_1_REPORT.md`._

**Key concepts (one-sentence intuition first, then detail and our number)**
1. **Duplicate vs near-duplicate vs same patient.** *Three levels of "the same".* An exact duplicate is the same file or the same pixels; a near-duplicate is the same picture after a flip, rescale or re-save; "same patient" means different slices of one person, which we cannot see because BRISC has no patient IDs. We found 46 byte-identical groups and 134 pixel-identical groups (`p1_duplicates_exact.json`), 1,884 near-duplicate pairs at NCC ≥ 0.98 (`p1_duplicates_near.json`), and neighbouring slices at 0.96–0.98 that we treat as probable same-patient (not removed in P1; split groups at 0.95 in P2, D-018).
2. **NCC (normalized cross-correlation).** *A "how similar are these two pictures" score from −1 to 1 that ignores overall brightness and contrast.* We shrink each image to 64×64 grayscale, subtract its mean, scale it to length 1, and take the dot product. 1.0 means the same picture. Unit test: a flipped or rotated copy scores ≥ 0.999, unrelated images < 0.9 (`tests/test_ncc.py`).
3. **Dihedral transforms.** *The 8 ways to flip and rotate a square.* Copies in BRISC are often mirrored, so we compare each pair under all 8 transforms and keep the best score. Result: 1,660 of the 1,884 pairs are `flipH`, the rest are unflipped; no rotated copy at ≥ 0.97 (`p1_dup_causes.json`).
4. **Union-find.** *A bookkeeping trick that turns "A≈B" and "B≈C" into one group {A, B, C}.* It builds the duplicate clusters; a pytest checks it. At 0.98 the largest cluster has 6 images (0.12% of train) and 1,732 clusters have more than one image (`p1_duplicates_near.json`).
5. **Threshold choice by visual review.** *Numbers do not say where "same image" ends; we looked.* The NN-similarity histogram has a gap between ≈ 0.965 and ≈ 0.995, so the pair count barely moves inside the allowed range (56.9% / 56.6% / 56.6% of test images matched at 0.97 / 0.98 / 0.99). We reviewed 24 boundary pairs and 8 reference pairs: 0.96–0.98 pairs are neighbouring slices (different images), 0.98–0.99 pairs are rescaled copies of the same image. 0.98 is the lowest threshold where reviewed pairs are consistently the same image (`p1_dup_threshold_decision.json`).
6. **Shortcut probe.** *Give a model only clues that have nothing to do with anatomy; if it still scores high, the data contains a shortcut.* Our probes see file size, image size, JPEG settings, global brightness or an 8×8 thumbnail. Binary header-only balanced accuracy 0.997 (CV) / 0.933 (official test) against chance 0.50 (`p1_probe_cv.json`, `p1_probe_test_audit.json`). A label-shuffle control gives 0.503, so the pipeline itself does not leak.
7. **Why SMOTE is valid on probe features but not on pixels.** *SMOTE invents a new row by blending two neighbouring rows.* Blending two rows of numbers (width, file size) gives a plausible new row; blending two brain scans gives an image of no real brain. We used SMOTE/ADASYN only on the tabular probe features, only inside training folds (the validation folds are asserted unchanged); for images we use class weights or weighted sampling (D-008). On the near-saturated binary probe all methods are within a fraction of a point (`p1_probe_smote.json`).
8. **Z-score vs IQR vs Isolation Forest.** *Three ways to say "unusual".* Z-score counts standard deviations from the mean (> 3); IQR flags values beyond 1.5 × the interquartile range of the middle half; Isolation Forest isolates rows that random splits cut off quickly, using several features at once. IQR degenerates when Q1 = Q3: on train, width, height, aspect and mask_n_components have IQR = 0, so IQR flags every value that is not the common one (e.g. 17.6% of train for width). Isolation Forest (contamination 0.02) flags 2.0% of train and 6.3% of test; the higher test rate comes from the larger share of non-512×512 meningioma images in test (`p1_outliers.json`). We removed nothing: standardization (D-004) absorbs size and brightness; only corrupt or non-brain images would be removed, and there are none besides one possible CT cluster (Director decision).
9. **MCAR and why imputation is a demonstration.** *MCAR = "missing completely at random": the missing cells do not depend on any value.* Our metadata has 0 truly missing cells, so we hide 5/10/20% of cells at random and measure how well mean, median and KNN (k=5) fill them back (normalized RMSE = RMSE / feature spread). At 10%: mean 0.995, median 1.014, KNN 0.475. It shows the technique; no value is imputed anywhere in the pipeline (`p1_imputation_demo.json`).
10. **Pixel imbalance and Dice.** *Even when the classes are balanced, the tumor pixels are a sliver of each image.* On train tumor images the background to tumor pixel ratio is 61.5 : 1 (`p1_pixel_balance.json`). Plain pixel accuracy would be 98% for an empty mask, so segmentation is scored by Dice/IoU on the tumor (D-012) and trained with Dice + BCE (D-013).
11. **Chroma subsampling and quantization tables.** *Two JPEG export settings that identify the software that saved a file.* They are not visible in the picture but they separate no-tumor from tumor images (table overlap 0.054 train / 0.000 test, `p1_type_checks.json`), which is why a header-only model can predict the label.

**Examiner Q&A (rehearse under 45 seconds each)**
1. **Why don't you just report the official test like the paper?** Because 56.6% of the official test images (566 of 1,000) have a near-duplicate in the official train set, 90.8% for meningioma (`p1_dup_threshold_decision.json`). A model can score high there by remembering. We still report the official test, labelled "paper-comparable, leakage-affected", so readers can compare, and we make an internal grouped hold-out the headline (D-018).
2. **How do you know the near-duplicates are real and not similar-looking brains?** Three checks. A random, unselected sample of 24 of the 566 leaked test images is shown as test image | train image | difference after alignment, so anyone can inspect it (`p1_dup_pairs_random.png`). 101 test images are pixel-identical to a train image and 7 are byte-identical (`p1_duplicates_exact.json`). A one-off check of 30 pairs at 256×256 with cubic interpolation gave a minimum NCC of 0.9965 (PHASE_1_LOG, not a saved metric). The 0.96–0.98 look-alikes are different slices and we did not count them as copies.
3. **Why 0.98?** The histogram has an almost empty gap between 0.97 and 0.995, and visual review showed the 0.96–0.98 pairs are different slices while the 0.98–0.99 pairs are the same image rescaled. 0.98 is the lowest value where reviewed pairs are consistently the same image, and the result is flat around it: 56.9% / 56.6% / 56.6% at 0.97 / 0.98 / 0.99.
4. **Your metadata probe gets 0.997 — is your pipeline broken?** No. Dummy classifiers get 0.50 and a label-shuffle control gets 0.503 ± 0.011, so nothing leaks inside the pipeline. The score is real: the tumor and no-tumor images were exported with different JPEG settings (permutation importance: `jpeg_qt_chroma_mean` 0.486, then `jpeg_subsampling` 0.026, `p1_probe_cv.json`). That is a source shortcut in the data, which is exactly what the probe is meant to detect.
5. **Why did the headline test change (D-018)?** D-001 said to revisit if more than 5% of test images had train near-duplicates; we measured 56.6%. A clean-t1 subset would drop 90.8% of the meningioma test images, leaving 28 of 306 (`p1_dup_threshold_decision.json`). So the Director replaced the headline with a hold-out split inside the training pool, grouped by duplicate cluster, and kept official, clean-t1 and clean-t2 as reported rows.
6. **Why not SMOTE on images?** SMOTE blends two samples; two blended MRI slices do not make a brain. Our classes are balanced anyway (largest share 29.1%); the tumor vs no-tumor imbalance (78.7% / 21.3% train) is handled with class weights and a tumor threshold chosen on validation (D-008, D-011). SMOTE and ADASYN are demonstrated on the probe's tabular features, inside training folds only (`p1_probe_smote.json`).
7. **What did you do with outliers?** We detected them three ways (Z, IQR, Isolation Forest), looked at 36 flagged and typical images, and removed nothing. Most flagged images are genuine MRI at unusual sizes or contrast, handled by standardization. One cluster (4 images) looks like CT and is recommended for exclusion pending the Director's decision (`p1_outlier_gallery.json`, `p1_outliers.json`).
8. **What does an 8×8 thumbnail reaching 0.94 mean?** An 8×8 picture has 64 grey values, so no tumor detail survives; it still gives four-class balanced accuracy 0.915 in CV and 0.936 on the official test with boosted trees (`p1_probe_cv.json`, `p1_probe_test_audit.json`). It shows that coarse head layout, slice plane and brightness differ by class, and that neighbouring slices of the same patient can sit on both sides of a fold. It is a warning that a high score on this data does not prove the model looks at tumors; we measure that later with Grad-CAM against the masks.
9. **What is still not solved?** Patient-level leakage: there are no patient IDs, so same-patient slices below the 0.98 threshold remain (we group at 0.95 in P2 and state the residual risk). Source shortcuts that live in the pixels survive standardization (P2 re-probes). The plane labels are noisy (43 images in cross-plane pairs, paper counts differ). The CT and non-T1-CE candidates are visual impressions only.
10. **Are the segmentation images different files from the classification images?** No. All 4,793 are byte-identical to their classification copy, so they are one mapping, not 4,793 extra duplicates (`p1_cls_seg_mapping.json`).
11. **Why is the probe lower on the official test than in CV?** The header probe calls 115 meningioma test images "no tumor". Exactly 115 test meningioma images carry JPEG 4:4:4, a setting seen in train only on no-tumor images (52 of 52), and all of the probe's errors are meningioma (`p1_probe_error_analysis.json`). The shortcut is a strong tendency, not a rule. We show this by count: the audit did not save per-image predictions and a second test scoring is forbidden.
12. **Do your masks have problems?** None that matter: 0 missing, empty or size-mismatched masks. They are not strictly binary (PNG edge ringing, 10–18 distinct values) but no pixel is in the ambiguous 32–223 band, so binarizing at 127 is stable (`p1_type_checks.json`, `p1_missing_summary.json`).
### P2 — Preprocessing and splits
_TBD_
### P3 — Classification
_TBD_
### P4 — Segmentation
_TBD_
### P5 — Location and explainability
_TBD_
### P6 — App
_TBD_
### P7 — Reproduction
_TBD_
### P8 — Extras
_TBD_
