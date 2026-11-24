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
_TBD_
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
