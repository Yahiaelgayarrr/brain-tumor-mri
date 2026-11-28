# Phase 3 log

## 2026-11-26 — P3.1 Train/eval framework, test gate, metric tests, 1-epoch smoke run

**Decisions:** D-008, D-009, D-010 (+A12), D-011, D-012 (+A12, A14), D-017, D-018 (+A9, A14), D-019. CLAUDE.md L1–L7.

### P2 API reused (step 0)
- `data.datasets.fold_split(k)` -> (train, val) dev rows; `ClassificationDataset|PlaneDataset(rows, cfg, transform, final=False)` -> (x, y, basename); non-dev rows raise unless `final=True`; `PlaneDataset` drops `plane_label_noisy`.
- `data.transforms.build_transform(cfg, train)`: train = flip/affine, then Downscale + brightness/contrast with re-zeroing; val = normalize only.
- `data.sampling.class_weights / weighted_sampler / class_counts(train_rows, order, col)`.
- `data.splits.load_folds()`, `load_internal_test / load_official_test / load_clean_test(tier)` (`final=True` or `PermissionError`).
- `utils.seed.set_seed / seed_worker / make_loader`; `utils.metrics_io.write_metrics_json`; `utils.run_meta`, `code_hash`, `paths`, `show`.
- `data.counterfactual.resolution_counterfactual_from_raw(row, target_side, jpeg_quality, cfg)` -> (image, identity); `data.resolution_reference.crop_side_px / assign_bin`.
- PHASE_2_REPORT §6–8: zeroed variant, d = 10, Downscale p 0.4, counterfactual target 344 px, loaders ready. All listed inputs exist.

### What was built
- `models/factory.py` (efficientnet_b0, resnet50, resnet18, SmallCNN); `train/{classify,data,engine,runs,timing}.py`; `utils/config.py`.
- `eval/{metrics,calibration,bootstrap,gate,runner,counterfactual,predictions,__main__}.py`.
- `configs/{cls_base,cls_smoke,plane}.yaml`; Makefile `train-cls`, `train-plane`, `eval`; 7 new test files. `utils/show.py` already existed and was not changed.
- Class order is read from the config (`gl, me, pi, no`; planes `ax, co, sa`) and written into every JSON.

### Local choices
- DataLoaders: `btmri.utils.seed.make_loader` (the addendum says there is no `make_loader`; there is none in `btmri.data`, but this P2 one exists and already applies `seed_worker` and a seeded generator).
- Samples seen per class are counted from the batches actually trained on; calling `samples_seen_per_class` inside training would advance the sampler's random generator.
- Training loader `drop_last=True`; AdamW weight decay on all parameters; val loss = unweighted CE with the training label smoothing (comparable across imbalance strategies).
- Switches `aug.downscale` and `aug.enabled`; plane has Downscale off (the resolution shortcut concerns tumor vs no-tumor). Only input size 256 is supported.
- Recipe values outside the D-010 ranges print a warning and are listed in the JSON (`recipe_out_of_range`).
- `--train-fraction`: per majority class, a seeded shuffle of split groups, prefix closest to the fraction (subsets are nested).
- Metric conventions: a class with no true sample is NaN (and so is the macro average); a present but never predicted class has precision 0. PR-AUC = average precision. ECE bins are (lo, hi].
- Gate: the log row is claimed before any test row is read and filled afterwards (a crash leaves an INCOMPLETE/ABORTED row that blocks a retry); `--final` on val is refused; existing test outputs also block; the row uses the existing 7 columns.
- `--rule {argmax,threshold}`: primary rule; default is threshold when `models/<run>/threshold.json` exists, else argmax. Files: `calibration.json` {temperature}, `threshold.json` {threshold, temperature}.
- Bootstrap CIs (1,000) for the headline metrics overall and per plane; per original-scale bin are point values with n.
- Deterministic algorithms stay on: measured cost 11.3% per step (`reports/metrics/p3_step_timing.json`), below the 20% limit.

### Smoke run P3-CLS-001 (efficientnet_b0, fold 0, 1 epoch, argmax; a code-path check, not a model result)
- Train/val 3136/784 images; train class counts {'gl': 734, 'me': 837, 'pi': 923, 'no': 642}.
- Class weights from the training fold (computed and logged, NOT applied: imbalance none): {'gl': 1.0484, 'me': 0.9194, 'pi': 0.8337, 'no': 1.1986}.
- Val macro-F1 0.8715 [0.8342, 0.9031], balanced accuracy 0.8691, tumor sens/spec 0.9952/0.9187, ECE 0.0814 (`reports/metrics/P3-CLS-001_val.json`).
- Epoch took 12.3 s (includes loader start-up), peak VRAM 1.86 GB (`reports/metrics/P3-CLS-001.json`, `_history.json`).
- Counterfactual on fold-0 val tumor images, rule argmax: A1: identity 29/624, non-identity flip rate 0.0000, dP(no) +0.0002 [-0.0012, +0.0013]; A2: identity 29/624, non-identity flip rate 0.0000, dP(no) -0.0003 [-0.0018, +0.0010] (`P3-CLS-001_val.json`). A 1-epoch model: says nothing yet about the A12 question.
- Self-checks: history finite; prediction parquet has 784 rows = fold-0 val after exclusions; macro-F1 recomputed with scikit-learn from the parquet equals the JSON; `btmri.eval --split val` reproduces the training-time logits (max abs difference 0.0); counterfactual logits equal the originals on identity images and differ on the others. No `--final` run; test-set log unchanged.

### Per-epoch ETA (batch 32, 98 steps, fold 0; `reports/metrics/p3_step_timing.json`, run P3-ENV-001)
| model | params | s / train step | s / val batch | est. s / epoch | est. min / 30 epochs | peak VRAM allocated (GB) |
|---|---|---|---|---|---|---|
| efficientnet_b0 | 4,012,672 | 0.082 | 0.038 | 8.9 | 4.5 | 1.86 |
| resnet50 | 23,516,228 | 0.115 | 0.041 | 12.3 | 6.2 | 2.17 |
| small_cnn | 389,924 | 0.033 | 0.016 | 3.7 | 1.9 | 0.83 |

Estimates come from 50 timed steps after 10 warm-up steps and exclude loader start-up and the final train-fold pass, so real runs are somewhat longer (compare the smoke epoch above). Early stopping usually ends before 30 epochs.

### Problems and fixes
- Gate test fixture built the wrong number of fake plane labels for an odd row count (fixed in the test).
- An extra end-to-end check in the scratchpad (short plane run, class-weighted CE, weighted sampler, threshold + counterfactual) was declined at the permission prompt and not run. Threshold rule and plane evaluation are covered by synthetic gate tests; **the plane training loop and the two imbalance options have not been trained end-to-end yet** (their data/weights/sampler construction is tested).

### For later tasks
- `btmri.eval` evaluates torch checkpoints in `models/<run_id>/`. The non-torch baseline rows (majority, probes, logistic regression) need a small extension that goes through the same `eval.gate` (P3.2/P3.6).
- On a test set, `--counterfactual` must be passed in the same `--final` call; adding it later would be a re-evaluation.

## 2026-11-26 — P3.2 Baseline ladder, pre-sweep checks

### Ladder (generated by `btmri.eval.baseline_report`)

<!-- p3-ladder:begin -->
**Ladder, fold-0 val (argmax, 95% cluster-bootstrap CIs over split_group; * = ladder row of its rung)** — `reports/metrics/p3_baselines.json`

| rung | model | run ID | macro-F1 | balanced acc. | accuracy | tumor sens. | tumor spec. | ECE | train macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| majority | majority * | P3-BAS-001 | 0.1138 [0.0936, 0.1310] | 0.2500 [0.2500, 0.2500] | 0.2946 [0.2304, 0.3551] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] | 0.7054 [0.6449, 0.7696] | 0.1137 |
| scale-only probe | scale_lr | P3-BAS-002 | 0.4583 [0.3979, 0.5148] | 0.4996 [0.4589, 0.5445] | 0.5077 [0.4386, 0.5731] | 0.8974 [0.8401, 0.9407] | 0.7188 [0.6079, 0.8194] | 0.1145 [0.0919, 0.1810] | 0.4810 |
| scale-only probe | scale_hgb * | P3-BAS-003 | 0.5424 [0.4902, 0.5861] | 0.5475 [0.4945, 0.5961] | 0.5523 [0.4947, 0.6068] | 0.9295 [0.8858, 0.9614] | 0.6625 [0.5563, 0.7673] | 0.0741 [0.0539, 0.1284] | 0.6104 |
| 8x8 thumbnail probe | thumb8_lr | P3-BAS-004 | 0.7336 [0.6892, 0.7737] | 0.7356 [0.6949, 0.7778] | 0.7309 [0.6873, 0.7763] | 0.9631 [0.9434, 0.9815] | 0.8438 [0.7665, 0.9130] | 0.0592 [0.0454, 0.1003] | 0.7774 |
| 8x8 thumbnail probe | thumb8_hgb * | P3-BAS-005 | 0.8305 [0.7872, 0.8663] | 0.8279 [0.7897, 0.8644] | 0.8291 [0.7857, 0.8667] | 0.9856 [0.9758, 0.9947] | 0.8625 [0.7895, 0.9295] | 0.0955 [0.0663, 0.1347] | 1.0000 |
| logistic regression 32x32 | logreg32 * | P3-BAS-006 | 0.7431 [0.7016, 0.7807] | 0.7447 [0.7034, 0.7838] | 0.7423 [0.6974, 0.7837] | 0.9551 [0.9336, 0.9738] | 0.8438 [0.7688, 0.9097] | 0.1912 [0.1561, 0.2329] | 1.0000 |
| small CNN | small_cnn * | P3-BAS-007 | 0.8674 [0.8251, 0.8996] | 0.8615 [0.8168, 0.8991] | 0.8661 [0.8228, 0.9015] | 0.9888 [0.9796, 0.9964] | 0.8625 [0.7856, 0.9262] | 0.0666 [0.0448, 0.1027] | 0.9044 |

**P2 dev 5-fold CV, reference only** (4-class probes, class_weight balanced; means over 5 folds)

| probe | macro-F1 | balanced acc. | accuracy | JSON path |
|---|---|---|---|---|
| file-metadata probe (LR) | 0.4202 | 0.4439 | 0.4630 | `reports/metrics/p2_probe_cv.json` → metrics.zeroed.configs.i-4class-lr.mean |
| file-metadata probe (HGB) | 0.4862 | 0.4900 | 0.5041 | `reports/metrics/p2_probe_cv.json` → metrics.zeroed.configs.i-4class-hgb.mean |
| scale-only probe (LR) | 0.4730 | 0.5094 | 0.5145 | `reports/metrics/p2_probe_cv.json` → metrics.a12.configs.ref_scale-4class-lr.mean |
| scale-only probe (HGB) | 0.5508 | 0.5556 | 0.5584 | `reports/metrics/p2_probe_cv.json` → metrics.a12.configs.ref_scale-4class-hgb.mean |
| 8x8 thumbnail probe (LR) | 0.7432 | 0.7452 | 0.7380 | `reports/metrics/p2_probe_cv.json` → metrics.zeroed.configs.iii-4class-lr.mean |
| 8x8 thumbnail probe (HGB) | 0.8422 | 0.8405 | 0.8395 | `reports/metrics/p2_probe_cv.json` → metrics.zeroed.configs.iii-4class-hgb.mean |
<!-- p3-ladder:end -->

**Date:** 2026-11-26. **Decisions:** D-003, D-004 (+A12, A14), D-008, D-010 (+A12), D-012, D-017, D-018 (+A14). CLAUDE.md L1-L7.
No internal-test or official image was opened and no `--final` run was made; the test-set log is unchanged.

### Step 0: commit rule and P3-CLS-001 code hash
- Code was committed before any run of this task (b1b76ca); every run JSON of P3.2 has `git_dirty` = False.
- P3-CLS-001 `code_hash` = `e3077652747750f02b77476334771163f672868f628d08067c5d0a2bc8ed234b`. `python -m btmri.utils.code_hash` on the clean tree at d65f200 (before any P3.2 edit) gave the same value, so d65f200 is the code that produced P3-CLS-001. Its `git_hash` 9fa8b61 with `git_dirty` True is only because it ran before that commit.

### Step 1: sanity checks (1 epoch, fold 0, all SMOKE runs, not model results)
| run | config | train / val | samples seen per class (epoch 1) | weights applied | epoch-1 train loss | val acc | val macro-F1 | git | JSON |
|---|---|---|---|---|---|---|---|---|---|
| P3-CLS-002 | B0, none | 3136 / 784 | gl 734, me 837, pi 923, no 642 | none | 1.9472 | 0.8686 | 0.8715 | b1b76ca, dirty False | `reports/metrics/P3-CLS-002.json`, `_history.json` |
| P3-CLS-003 | B0, class_weighted_ce | 3136 / 784 | gl 734, me 837, pi 923, no 642 | loss weights gl 1.0484, me 0.9194, pi 0.8337, no 1.1986 | 1.9406 | 0.8686 | 0.8717 | b1b76ca, dirty False | `reports/metrics/P3-CLS-003.json`, `_history.json` |
| P3-CLS-004 | B0, weighted_sampler | 3136 / 784 | gl 788, me 772, pi 785, no 791 | draw weight per image gl 0.001362, me 0.001195, pi 0.001083, no 0.001558 | 1.8149 | 0.8559 | 0.8618 | b1b76ca, dirty False | `reports/metrics/P3-CLS-004.json`, `_history.json` |
| P3-PLN-001 | B0, plane task | 3122 / 783 | ax 975, co 1041, sa 1088 | none | 1.3489 | 0.9796 | 0.9804 | b1b76ca, dirty False | `reports/metrics/P3-PLN-001.json`, `_history.json` |

**1a, loss and lr (P3-CLS-002, `reports/metrics/P3-CLS-002.json` → metrics.epoch1_step_losses)**
- Steps 1-10: 4.0747, 5.1721, 4.8287, 3.8064, 5.0820, 3.9605, 4.3474, 4.4789, 4.1756, 4.1494.
- Last 10 of 98 steps: 1.5824, 0.9810, 0.7531, 1.4315, 0.9424, 0.6956, 0.5880, 0.6883, 0.8595, 0.9874.
- Why the epoch mean (1.9472; P3-CLS-001: 1.9472) is above ln 4 = 1.386: ln 4 is the loss of a head that outputs equal probabilities. timm initialises the new EfficientNet head uniformly in ±1/sqrt(number of classes) = ±0.5 (`_init_weight_goog`; checked on a freshly built model), so the first logits are large and confidently wrong. The whole first epoch is warm-up (lr starts at 1/98 of 2e-4), and the epoch value is the mean over all its steps, including these early high ones. By the last steps the loss is far below ln 4. Expected behaviour, no change made.
- `tests/test_schedule.py` checks the 30 x 98-step schedule: about 0 at step 0, 2e-4 at the end of warm-up, non-increasing afterwards, about 0 at the last step.

**1b, imbalance:** class-weighted CE applied the training-fold weights to the loss and left the sample counts equal to the class counts; the weighted sampler drew the four classes in about equal numbers (table). One epoch says nothing about which is better (that is P3's imbalance comparison).

**1c, plane:** `n_train_dropped_plane_noisy` = 14, val 1; val accuracy 0.9796 after one epoch (plane is exempt from L8). Per-class val recall: ax 0.9865 (n=222), co 0.9925 (n=266), sa 0.9627 (n=295).

No check looked wrong, so the ladder was run.

### Step 2: baseline ladder
The tables above are generated from `reports/metrics/p3_baselines.json` (run P3-REP-001). Every model: fit on fold-0 train (3136 rows), scored on fold-0 val (784 rows).
- Checks in that JSON (`metrics.ladder[].checks`): 784 prediction rows each; macro-F1 recomputed with scikit-learn from the parquet equals the JSON; each saved model reproduces its val predictions through `btmri.eval --split val`; `git_dirty` False.
- Binary columns come from P(no tumor) of the 4-class output, as for the CNN. Majority outputs probability 1 for its class, so its ECE is simply its error rate.
- Small CNN (P3-BAS-007): no early stop (early_stop_epoch = None, ran 30 of 30 epochs, best epoch 27). Train (eval mode, no augmentation) macro-F1 0.9044 vs val 0.8674, gap 0.0370. History finite.
- Converged within the iteration limit (`n_iter` in each run JSON): scale LR 8, thumbnail LR 79, 32x32 LR 142.
- No val accuracy >= 99%, so no LEAKAGE CHECK paragraph.

**Reading the ladder**
- The 8x8 thumbnail probe (HGB) reaches val macro-F1 0.8305: coarse brightness and layout carry much of the label. The CNNs must be judged against this, not against the majority class. The P2 CV value for the same probe is in the reference table.
- The scale-only probe (resize scale alone, the A12 residual shortcut) reaches macro-F1 0.5424, tumor sensitivity 0.9295, specificity 0.6625.
- The thumbnail HGB and the 32x32 LR score 1.0000 and 1.0000 on their own training rows: they memorise, so their capacity is not the limit.
- Small CNN (0.8674) vs thumbnail HGB: the 95% intervals overlap.

### What was built
- `models/baselines.py` (features + estimators; scale and thumbnail reuse `audit.probes.make_probe`, `probes_p2.feature_frame`, `probe_features.thumbnail`), `train/baselines.py`, `eval/baseline_report.py`; `configs/{baselines,cls_small_cnn}.yaml`; `make train-baselines`.
- `eval/runner.py` evaluates scikit-learn baselines (`models/<run_id>/model.joblib`) through the same gate: test rows only via the guarded loaders, features computed inside the gated call after the log row is claimed, one row per model and split. Gate tests use temporary fixtures only.
- The trainer now records the first epoch's per-step losses; `sampler_draw_weight_per_class` added to the data info.

### Local choices
- 32x32 LR: StandardScaler + LogisticRegression (lbfgs, multinomial), C = 1.0, max_iter 2000, no class weights, no tuning. Pixels via the P2 `thumbnail` function (grayscale, INTER_AREA) on the zeroed crops.
- Probes: P2 pipeline and parameters unchanged (class_weight balanced).
- Majority = `DummyClassifier(most_frequent)`. Stored "logits" of baselines are log-probabilities (floor 1e-12).
- Each LR / HGB variant has its own run ID; the ladder row of a rung is the variant with the higher fold-0 val macro-F1.
- Argmax decision rule for all ladder rows; no calibration or threshold for baselines.

### For P3.6 (`--final`, once each, internal-test and official)
Ladder rows only: P3-BAS-001 (majority), P3-BAS-003 (scale_hgb), P3-BAS-005 (thumb8_hgb), P3-BAS-006 (logreg32), P3-BAS-007 (small_cnn). The saved models live in `models/` (git-ignored): do not clean that folder before P3.6.

Metadata probe: not run in P3 (A14); see the reference table.

## 2026-11-26 — P3.3 Backbone comparison and imbalance comparison (fold 0)

**Decisions:** D-008, D-010 (+A12), D-012, D-017, D-018. Fold-0 val only; no internal-test or official image was opened, no `--final` run, test-set log unchanged.
Code committed before the first launch (b033f21); every run and evaluation JSON of this task has `git_dirty` = False. One GPU job at a time.
Rules coded in `src/btmri/eval/selection.py` (tests: `tests/test_selection.py`), applied by `btmri.eval.comparison_report`. The tables below were generated from the two comparison JSONs.

### Backbone comparison (imbalance none, Downscale on) — `reports/metrics/p3_backbone_comparison.json`
| quantity | EfficientNet-B0 | ResNet50 |
|---|---|---|
| run ID | P3-CLS-005 | P3-CLS-006 |
| macro-F1 [95% CI] | 0.9550 [0.9258, 0.9780] | 0.9639 [0.9417, 0.9815] |
| balanced accuracy [95% CI] | 0.9546 [0.9262, 0.9780] | 0.9639 [0.9440, 0.9815] |
| accuracy | 0.9528 | 0.9630 |
| recall gl | 0.9674 | 0.9783 |
| recall me | 0.9043 | 0.9091 |
| recall pi | 0.9654 | 0.9870 |
| recall no | 0.9812 | 0.9812 |
| tumor sensitivity [95% CI] | 0.9984 [0.9944, 1.0000] | 0.9984 [0.9941, 1.0000] |
| tumor specificity [95% CI] | 0.9812 [0.9503, 1.0000] | 0.9812 [0.9381, 1.0000] |
| ECE (uncalibrated) | 0.0246 | 0.0327 |
| parameters | 4,012,672 | 23,516,228 |
| s/epoch, mean | 9.3 | 12.5 |
| peak VRAM (GiB) | 1.86 | 2.17 |
| best / early-stop epoch | 9 / 14 | 9 / 14 |
| train macro-F1 (eval mode, no aug) | 1.0000 | 0.9997 |
| train − val macro-F1 | 0.0450 | 0.0358 |

**Config diff** (saved run configs; JSON key `metrics.config_diff`): only `model.name` (efficientnet_b0 → resnet50), apart from `run_id`.

**Rule:** d = F1_R50 - F1_B0 (fold-0 val macro-F1, argmax). If |d| <= 0.005 -> the model with fewer parameters. Else -> the higher macro-F1. (D-010)
**Triggered:** d = 0.9639 − 0.9550 = +0.0089; clear difference: |d| > 0.005 -> higher macro-F1. **Winner: resnet50** (P3-CLS-006).
**Caution:** the two 95% CIs overlap widely, so fold 0 alone does not show that ResNet50 is better in general. The rule compares point estimates and was fixed beforehand, so it is applied as written.

### Imbalance comparison on resnet50 (the "none" run is the reused backbone run) — `reports/metrics/p3_imbalance_comparison.json`
| quantity | none | class_weighted_ce | weighted_sampler |
|---|---|---|---|
| run ID | P3-CLS-006 | P3-CLS-007 | P3-CLS-008 |
| macro-F1 [95% CI] | 0.9639 [0.9417, 0.9815] | 0.9680 [0.9421, 0.9864] | 0.9650 [0.9421, 0.9833] |
| balanced accuracy [95% CI] | 0.9639 [0.9440, 0.9815] | 0.9680 [0.9436, 0.9867] | 0.9648 [0.9424, 0.9832] |
| accuracy | 0.9630 | 0.9668 | 0.9643 |
| recall gl | 0.9783 | 0.9891 | 0.9837 |
| recall me | 0.9091 | 0.9234 | 0.9282 |
| recall pi | 0.9870 | 0.9784 | 0.9784 |
| recall no | 0.9812 | 0.9812 | 0.9688 |
| tumor sensitivity [95% CI] | 0.9984 [0.9941, 1.0000] | 0.9984 [0.9947, 1.0000] | 1.0000 [1.0000, 1.0000] |
| tumor specificity [95% CI] | 0.9812 [0.9381, 1.0000] | 0.9812 [0.9381, 1.0000] | 0.9688 [0.9086, 1.0000] |
| ECE (uncalibrated) | 0.0327 | 0.0421 | 0.0318 |
| s/epoch, mean | 12.5 | 12.7 | 12.7 |
| peak VRAM (GiB) | 2.17 | 2.17 | 2.17 |
| best / early-stop epoch | 9 / 14 | 6 / 11 | 7 / 12 |
| train macro-F1 (eval mode, no aug) | 0.9997 | 0.9987 | 0.9988 |
| train − val macro-F1 | 0.0358 | 0.0307 | 0.0337 |
| seen per epoch, mean (min–max) | gl 734.0 (734–734), me 837.0 (837–837), pi 923.0 (923–923), no 642.0 (642–642) | gl 734.0 (734–734), me 837.0 (837–837), pi 923.0 (923–923), no 642.0 (642–642) | gl 781.5 (753–837), me 787.4 (765–826), pi 792.1 (750–819), no 775.0 (741–798) |
| applied weights | none | loss: gl 1.0484, me 0.9194, pi 0.8337, no 1.1986 | draw/image: gl 0.001362, me 0.001195, pi 0.001083, no 0.001558 |

**Rule:** best = max macro-F1 over {none, class_weighted_ce, weighted_sampler}. (i) If F1_best - F1_none <= 0.005 -> 'none'. (ii) Else candidates = non-none strategies with F1 >= F1_best - 0.005; pick the highest val tumor sensitivity (argmax rule); if still tied, the higher macro-F1. (D-008)
**Triggered:** F1_best = 0.9680, F1_none = 0.9639, difference 0.0040 ≤ 0.005 → branch (i). **Choice: none.**
**Final-recipe fold-0 run: P3-CLS-006** (ResNet50, imbalance none, Downscale on).
Class weights come from the 3,136 training-fold rows only. Sampler mean counts per class are within 1.1% of equal shares (`metrics.sampler_max_rel_dev_from_balanced`). Each config differs from the "none" run only in `train.imbalance` (and `run_id`).

**Figure** `reports/figures/p3_imbalance_before_after.png` — *Caption:* images per class in one training epoch of fold 0: no handling (the natural class counts), weighted sampler (mean over epochs, whiskers min–max), and the effective weight of class-weighted CE (count × class weight, gl 769.5, me 769.5, pi 769.5, no 769.5); the sampler and the loss weights both even out the four classes (`reports/metrics/p3_imbalance_comparison.json`).

### Checks
- Every history is finite; best and early-stop epochs are in the tables.
- Selection JSONs copy each run's `_val.json`; macro-F1 recomputed with scikit-learn from the prediction parquet differs by 0 (`metrics.*.checks`). Each `btmri.eval --split val` reproduced the training-time logits (max difference 0).
- Red flag (L8): no run reached val accuracy ≥ 0.99, so no LEAKAGE CHECK paragraph.
- Train (eval mode) macro-F1 is close to 1.0 in all runs: the models fit the training fold almost completely; the train−val gap is in the tables. The ablations and learning curves of P3.4 examine this.

### Local choices
- Report run IDs: P3-REP-002 (backbone), P3-REP-003 (imbalance).
- Exact tie on both tumor sensitivity and macro-F1 in branch (ii) is not covered by D-008: the code raises an error instead of picking.
- The 0.005 margin is inclusive, with a 1e-12 float tolerance.
- s/epoch is the mean over all epochs (including the slower first one); the median is also in the JSON.
- Rubric-map hash b033f21 is the code commit that produced the numbers.
- Step 6 of the task (writing P3.4 code during training) was not done: new files in `src/` or `tests/` would have made later runs `git_dirty`. The ablation switches and the grouped-subsampling test already exist from P3.1.
- The palette is Okabe-Ito (as in earlier phases); the dataviz validator script was not run because Node is not installed.

## 2026-11-26 — P3.4 Ablations, Downscale rule with val counterfactual, learning curves, train–val gap

**Decisions:** D-004 (+A12), D-010 (+A12), D-012, D-017, D-018. Fold-0 val only; no internal-test or official image was opened, no `--final` run, test-set log unchanged.
Code committed before the first launch (c7f9101); every run, evaluation and report JSON of this task has `git_dirty` = False. One GPU job at a time.

### What was done
- Step 0 fix: `p3_backbone_comparison.json` and `p3_imbalance_comparison.json` regenerated without retraining. Their `config` field now holds the comparison inputs (run IDs, rule, margin, decision rule) instead of the `cls_base` training config. `comparison_report` asserted that `metrics` is identical to the previous file (also compared against git HEAD).
- Ablation runs P3-CLS-009 (no augmentation) and P3-CLS-010 (no Downscale); training-size runs P3-CLS-011/012/013. Each differs from P3-CLS-006 only in the switch (config diffs are stored in the report JSONs: `aug.enabled`, `aug.downscale`, `train.train_fraction`).
- `eval --split val --counterfactual` for P3-CLS-006, P3-CLS-010, P3-CLS-009. For P3-CLS-006 the re-evaluation reproduced the saved logits (max difference 0); its `_val.json` differs from the committed one only by the added `counterfactual` block.
- New code: `selection.choose_downscale`, `eval/ablation_report.py`, `per_scale_bin` blocks in the counterfactual summary.

### Downscale rule (pre-registered)
- Rule: cost = F1_noDS - F1_DS (fold-0 val macro-F1, argmax). If cost > 0.010 -> drop Downscale; else keep it. (D-010 A12, PHASE_3_BRIEF item 5b)
- Numbers: F1 with Downscale 0.9639 (P3-CLS-006), without 0.9669 (P3-CLS-010), cost +0.0030, margin 0.010 (`reports/metrics/p3_downscale_ablation.json`).
- **Decision: keep Downscale** (cost <= 0.010 -> keep Downscale).
- **FINAL RECIPE:** ResNet50, imbalance none, augmentation on, Downscale on. **Final-recipe fold-0 run: P3-CLS-006.**

### What the counterfactual says (same JSON)
- A1 non-identity flip rate / ΔP(no): Downscale on 0.0000 [0.0000, 0.0000] / 0.0012 [0.0008, 0.0017]; no Downscale 0.0000 [0.0000, 0.0000] / 0.0016 [0.0008, 0.0027]; no augmentation 0.0067 [0.0015, 0.0144] / 0.0136 [0.0099, 0.0182].
- No escalation: the largest flip rate of any run, variant or subgroup is 0.0339 (A1.non_identity.per_scale_bin.Q1), threshold 0.20.
- **Finding:** this test shows no measurable benefit of Downscale itself: with and without it the model flips no image and the ΔP(no) intervals overlap. The model without any augmentation is more sensitive to the resolution change. So some part of the rest of the augmentation is enough on fold-0 val; this ablation does not show which part (a possible, untested reason: the random rescaling in the affine transform also resamples the image).
- Limits: one fold, one seed, and only the resolution part of the shortcut is simulated. The internal-test counterfactual (P3 final evaluation) remains mandatory.

### Regularization ablation (`reports/metrics/p3_regularization_ablation.json`)
- Without augmentation val macro-F1 changes by -0.0065 (the 95% intervals overlap), the train−val gap is 0.0425 vs 0.0358, and val loss 0.3309 vs 0.2931.
- Both arms keep weight decay, dropout, label smoothing and early stopping; the ablation isolates augmentation only. No selection is made from it.

### Learning curves and gap
- Val macro-F1 rises with training size: 314 images 0.8685, 782 images 0.9314, 1566 images 0.9454, 3136 images 0.9639 (`reports/metrics/p3_learning_curve.json`). The train−val gap falls from 0.1315 to 0.0358.
- Reading: the pretrained CNN fits its training rows almost perfectly at every size, so it is not underfitting; the gap is a variance problem that more data reduces. The curve is still rising at the last point, but neighbouring intervals overlap.
- Caveat: the 10% run (P3-CLS-011) did not stop early; its best epoch is 30 of 30, with 9 steps per epoch. It may be under-trained, so the 10% point is possibly pessimistic. The recipe was not changed.

### Figure captions
- `reports/figures/p3_counterfactual_val.png` — *Caption:* flip rate to "no tumor" and mean change in P(no tumor) on non-identity fold-0 val tumor images when the crop is reduced to the no-tumor median resolution (A1) and also JPEG-compressed (A2), for Downscale on, no Downscale and no augmentation, per true class, with 95% cluster-bootstrap CIs.
- `reports/figures/p3_learning_curve_size.png` — *Caption:* macro-F1 against the number of fold-0 training images (log scale): training subset (no augmentation) and fold-0 validation with its 95% CI band.
- `reports/figures/p3_learning_curve_epochs.png` — *Caption:* loss and macro-F1 per epoch of the final-recipe run P3-CLS-006; the train curves are measured on augmented batches while the weights are still changing; vertical lines mark the best and the early-stop epoch.
- `reports/figures/p3_train_val_gap.png` — *Caption:* train (eval mode, no augmentation) and validation macro-F1 of every fold-0 run, ladder first, with the gap; 1-epoch smoke runs are left out.

### Checks
- Every history is finite; every selection and report number equals the run's `_val.json` value; macro-F1 recomputed with scikit-learn from each CNN prediction parquet matches.
- Subsets: for each size run the subset rebuilt from its config is inside fold-0 train, splits no `split_group`, holds every class, and has the run's class counts (`metrics.points[].subset_checks`).
- Red flag (L8): no run reached val accuracy ≥ 0.99, so no LEAKAGE CHECK paragraph.

### Local choices
- Report run IDs P3-REP-004 (Downscale), 005 (regularization), 006 (learning curves), 007 (gap).
- The flip-rate escalation check covers every reported block (overall, per class, per scale bin; A1 and A2; non-identity and all).
- The gap table includes both variants of each baseline rung (marked), not only the ladder row.
- The training-size runs keep the same epoch limit and patience as the full run.

<!-- p3-4:begin -->
### Ablation runs — `reports/metrics/p3_downscale_ablation.json`
| quantity | Downscale on | no Downscale | no augmentation |
|---|---|---|---|
| run ID | P3-CLS-006 | P3-CLS-010 | P3-CLS-009 |
| val macro-F1 [95% CI] | 0.9639 [0.9417, 0.9815] | 0.9669 [0.9378, 0.9862] | 0.9575 [0.9297, 0.9777] |
| tumor sensitivity [95% CI] | 0.9984 [0.9941, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9952 [0.9887, 1.0000] |
| tumor specificity [95% CI] | 0.9812 [0.9381, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] |
| ECE (uncalibrated) | 0.0327 | 0.0301 | 0.0406 |

**Rule:** cost = F1_noDS - F1_DS (fold-0 val macro-F1, argmax). If cost > 0.010 -> drop Downscale; else keep it. (D-010 A12, PHASE_3_BRIEF item 5b)
**Triggered:** cost = 0.9669 − 0.9639 = +0.0030; cost <= 0.010 -> keep Downscale. **Decision: keep Downscale.** Final-recipe fold-0 run: **P3-CLS-006** (resnet50, imbalance none, aug {'enabled': True, 'downscale': True}).

### Resolution counterfactual, fold-0 val tumor images (argmax) — same JSON, `metrics.runs.*.counterfactual`
| run | variant | images | n | flip rate [95% CI] | ΔP(no) [95% CI] |
|---|---|---|---|---|---|
| Downscale on | A1 | non_identity | 595 | 0.0000 [0.0000, 0.0000] | 0.0012 [0.0008, 0.0017] |
| Downscale on | A1 | all | 624 | 0.0000 [0.0000, 0.0000] | 0.0012 [0.0008, 0.0017] |
| Downscale on | A2 | non_identity | 595 | 0.0000 [0.0000, 0.0000] | 0.0013 [0.0006, 0.0020] |
| Downscale on | A2 | all | 624 | 0.0000 [0.0000, 0.0000] | 0.0012 [0.0006, 0.0019] |
| no Downscale | A1 | non_identity | 595 | 0.0000 [0.0000, 0.0000] | 0.0016 [0.0008, 0.0027] |
| no Downscale | A1 | all | 624 | 0.0000 [0.0000, 0.0000] | 0.0016 [0.0008, 0.0026] |
| no Downscale | A2 | non_identity | 595 | 0.0000 [0.0000, 0.0000] | 0.0024 [0.0014, 0.0035] |
| no Downscale | A2 | all | 624 | 0.0000 [0.0000, 0.0000] | 0.0023 [0.0014, 0.0034] |
| no augmentation | A1 | non_identity | 595 | 0.0067 [0.0015, 0.0144] | 0.0136 [0.0099, 0.0182] |
| no augmentation | A1 | all | 624 | 0.0064 [0.0015, 0.0133] | 0.0130 [0.0092, 0.0178] |
| no augmentation | A2 | non_identity | 595 | 0.0067 [0.0015, 0.0144] | 0.0150 [0.0107, 0.0202] |
| no augmentation | A2 | all | 624 | 0.0064 [0.0015, 0.0133] | 0.0143 [0.0099, 0.0196] |

**Per class** (non-identity images; flip rate / ΔP(no), n)
| run | variant | group | n | flip rate [95% CI] | ΔP(no) [95% CI] |
|---|---|---|---|---|---|
| Downscale on | A1 | gl | 176 | 0.0000 [0.0000, 0.0000] | 0.0018 [0.0011, 0.0027] |
| Downscale on | A1 | me | 192 | 0.0000 [0.0000, 0.0000] | 0.0016 [0.0007, 0.0024] |
| Downscale on | A1 | pi | 227 | 0.0000 [0.0000, 0.0000] | 0.0005 [-0.0001, 0.0013] |
| Downscale on | A2 | gl | 176 | 0.0000 [0.0000, 0.0000] | 0.0025 [0.0017, 0.0036] |
| Downscale on | A2 | me | 192 | 0.0000 [0.0000, 0.0000] | 0.0009 [-0.0008, 0.0022] |
| Downscale on | A2 | pi | 227 | 0.0000 [0.0000, 0.0000] | 0.0007 [0.0001, 0.0013] |
| no Downscale | A1 | gl | 176 | 0.0000 [0.0000, 0.0000] | 0.0038 [0.0015, 0.0062] |
| no Downscale | A1 | me | 192 | 0.0000 [0.0000, 0.0000] | 0.0007 [0.0002, 0.0012] |
| no Downscale | A1 | pi | 227 | 0.0000 [0.0000, 0.0000] | 0.0008 [0.0003, 0.0014] |
| no Downscale | A2 | gl | 176 | 0.0000 [0.0000, 0.0000] | 0.0046 [0.0024, 0.0070] |
| no Downscale | A2 | me | 192 | 0.0000 [0.0000, 0.0000] | 0.0017 [0.0006, 0.0034] |
| no Downscale | A2 | pi | 227 | 0.0000 [0.0000, 0.0000] | 0.0012 [0.0005, 0.0021] |
| no augmentation | A1 | gl | 176 | 0.0000 [0.0000, 0.0000] | 0.0092 [0.0050, 0.0149] |
| no augmentation | A1 | me | 192 | 0.0209 [0.0049, 0.0426] | 0.0253 [0.0153, 0.0361] |
| no augmentation | A1 | pi | 227 | 0.0000 [0.0000, 0.0000] | 0.0071 [0.0049, 0.0100] |
| no augmentation | A2 | gl | 176 | 0.0000 [0.0000, 0.0000] | 0.0112 [0.0053, 0.0187] |
| no augmentation | A2 | me | 192 | 0.0209 [0.0049, 0.0426] | 0.0274 [0.0168, 0.0395] |
| no augmentation | A2 | pi | 227 | 0.0000 [0.0000, 0.0000] | 0.0075 [0.0051, 0.0103] |

**Per original-scale bin** (non-identity images; flip rate / ΔP(no), n)
| run | variant | group | n | flip rate [95% CI] | ΔP(no) [95% CI] |
|---|---|---|---|---|---|
| Downscale on | A1 | Q1 | 59 | 0.0000 [0.0000, 0.0000] | 0.0024 [0.0004, 0.0043] |
| Downscale on | A1 | Q2 | 147 | 0.0000 [0.0000, 0.0000] | 0.0016 [0.0007, 0.0025] |
| Downscale on | A1 | Q3 | 189 | 0.0000 [0.0000, 0.0000] | 0.0010 [0.0004, 0.0018] |
| Downscale on | A1 | Q4 | 200 | 0.0000 [0.0000, 0.0000] | 0.0009 [0.0003, 0.0017] |
| Downscale on | A2 | Q1 | 59 | 0.0000 [0.0000, 0.0000] | 0.0009 [-0.0056, 0.0060] |
| Downscale on | A2 | Q2 | 147 | 0.0000 [0.0000, 0.0000] | 0.0019 [0.0011, 0.0029] |
| Downscale on | A2 | Q3 | 189 | 0.0000 [0.0000, 0.0000] | 0.0008 [0.0004, 0.0014] |
| Downscale on | A2 | Q4 | 200 | 0.0000 [0.0000, 0.0000] | 0.0014 [0.0006, 0.0023] |
| no Downscale | A1 | Q1 | 59 | 0.0000 [0.0000, 0.0000] | 0.0054 [0.0005, 0.0103] |
| no Downscale | A1 | Q2 | 147 | 0.0000 [0.0000, 0.0000] | 0.0017 [0.0007, 0.0030] |
| no Downscale | A1 | Q3 | 189 | 0.0000 [0.0000, 0.0000] | 0.0011 [0.0005, 0.0017] |
| no Downscale | A1 | Q4 | 200 | 0.0000 [0.0000, 0.0000] | 0.0010 [0.0003, 0.0016] |
| no Downscale | A2 | Q1 | 59 | 0.0000 [0.0000, 0.0000] | 0.0053 [0.0006, 0.0101] |
| no Downscale | A2 | Q2 | 147 | 0.0000 [0.0000, 0.0000] | 0.0026 [0.0013, 0.0040] |
| no Downscale | A2 | Q3 | 189 | 0.0000 [0.0000, 0.0000] | 0.0014 [0.0008, 0.0022] |
| no Downscale | A2 | Q4 | 200 | 0.0000 [0.0000, 0.0000] | 0.0022 [0.0009, 0.0041] |
| no augmentation | A1 | Q1 | 59 | 0.0339 [0.0000, 0.0930] | 0.0281 [0.0107, 0.0556] |
| no augmentation | A1 | Q2 | 147 | 0.0068 [0.0000, 0.0219] | 0.0187 [0.0097, 0.0313] |
| no augmentation | A1 | Q3 | 189 | 0.0000 [0.0000, 0.0000] | 0.0085 [0.0051, 0.0125] |
| no augmentation | A1 | Q4 | 200 | 0.0050 [0.0000, 0.0179] | 0.0105 [0.0053, 0.0178] |
| no augmentation | A2 | Q1 | 59 | 0.0339 [0.0000, 0.0930] | 0.0240 [0.0092, 0.0482] |
| no augmentation | A2 | Q2 | 147 | 0.0068 [0.0000, 0.0219] | 0.0224 [0.0114, 0.0360] |
| no augmentation | A2 | Q3 | 189 | 0.0000 [0.0000, 0.0000] | 0.0086 [0.0052, 0.0135] |
| no augmentation | A2 | Q4 | 200 | 0.0050 [0.0000, 0.0179] | 0.0129 [0.0066, 0.0219] |

Largest flip rate of any run / variant / subgroup: 0.0339 (A1.non_identity.per_scale_bin.Q1); escalation threshold 0.20; escalate: False.

### Regularization ablation — `reports/metrics/p3_regularization_ablation.json`
| quantity | final recipe | no augmentation |
|---|---|---|
| run ID | P3-CLS-006 | P3-CLS-009 |
| val macro-F1 [95% CI] | 0.9639 [0.9417, 0.9815] | 0.9575 [0.9297, 0.9777] |
| train macro-F1 (eval mode, no aug) | 0.9997 | 1.0000 |
| train − val | 0.0358 | 0.0425 |
| val loss (best epoch) | 0.2931 | 0.3309 |
| best / early-stop epoch | 9 / 14 | 16 / 21 |

no-aug − final = -0.0065 (escalate if > 0.010: False). No selection is made from this ablation.

### Training-size curve — `reports/metrics/p3_learning_curve.json`
| fraction | run ID | n_train | gl / me / pi / no | steps/epoch | val macro-F1 [95% CI] | train macro-F1 | gap | best / stop epoch |
|---|---|---|---|---|---|---|---|---|
| 0.10 | P3-CLS-011 | 314 | 75 / 83 / 92 / 64 | 9 | 0.8685 [0.8201, 0.9034] | 1.0000 | 0.1315 | 30 / None |
| 0.25 | P3-CLS-012 | 782 | 184 / 208 / 230 / 160 | 24 | 0.9314 [0.8977, 0.9576] | 1.0000 | 0.0686 | 21 / 26 |
| 0.50 | P3-CLS-013 | 1566 | 367 / 417 / 461 / 321 | 48 | 0.9454 [0.9148, 0.9669] | 0.9994 | 0.0540 | 11 / 16 |
| 1.00 | P3-CLS-006 | 3136 | 734 / 837 / 923 / 642 | 98 | 0.9639 [0.9417, 0.9815] | 0.9997 | 0.0358 | 9 / 14 |

### Train–validation gap, all fold-0 runs — `reports/metrics/p3_train_val_gap.json`
| group | model | run ID | n_train | train macro-F1 | val macro-F1 | gap |
|---|---|---|---|---|---|---|
| ladder | majority: majority | P3-BAS-001 | 3136 | 0.1137 | 0.1138 | -0.0001 |
| ladder | scale-only probe: scale_lr (variant) | P3-BAS-002 | 3136 | 0.4810 | 0.4583 | +0.0227 |
| ladder | scale-only probe: scale_hgb | P3-BAS-003 | 3136 | 0.6104 | 0.5424 | +0.0679 |
| ladder | 8x8 thumbnail probe: thumb8_lr (variant) | P3-BAS-004 | 3136 | 0.7774 | 0.7336 | +0.0438 |
| ladder | 8x8 thumbnail probe: thumb8_hgb | P3-BAS-005 | 3136 | 1.0000 | 0.8305 | +0.1695 |
| ladder | logistic regression 32x32: logreg32 | P3-BAS-006 | 3136 | 1.0000 | 0.7431 | +0.2569 |
| ladder | small CNN: small_cnn | P3-BAS-007 | 3136 | 0.9044 | 0.8674 | +0.0370 |
| backbone | efficientnet_b0, base recipe | P3-CLS-005 | 3136 | 1.0000 | 0.9550 | +0.0450 |
| backbone | resnet50, base recipe | P3-CLS-006 | 3136 | 0.9997 | 0.9639 | +0.0358 |
| imbalance | resnet50, class_weighted_ce | P3-CLS-007 | 3136 | 0.9987 | 0.9680 | +0.0307 |
| imbalance | resnet50, weighted_sampler | P3-CLS-008 | 3136 | 0.9988 | 0.9650 | +0.0337 |
| ablation | resnet50, no augmentation | P3-CLS-009 | 3136 | 1.0000 | 0.9575 | +0.0425 |
| ablation | resnet50, no Downscale | P3-CLS-010 | 3136 | 0.9994 | 0.9669 | +0.0325 |
| training size | resnet50, 10% of train | P3-CLS-011 | 314 | 1.0000 | 0.8685 | +0.1315 |
| training size | resnet50, 25% of train | P3-CLS-012 | 782 | 1.0000 | 0.9314 | +0.0686 |
| training size | resnet50, 50% of train | P3-CLS-013 | 1566 | 0.9994 | 0.9454 | +0.0540 |
<!-- p3-4:end -->

## 2026-11-26 — P3.5 5-fold CV, temperature scaling, threshold candidates, plane classifier

**Decisions:** D-006, D-009, D-011, D-012, D-014, D-017, D-018, D-019. CLAUDE.md L1–L8.
No internal-test or official image was opened, no `--final` run was made, the test-set log is unchanged. T and every threshold come from the 784 fold-0 val rows only.

### What was done
- Code committed before the first launch (071699f): `eval/{cv_report,calibration_report,plane_report,p35_docs}.py`, cross-fitted temperature and threshold candidates in `eval/calibration.py`, plane breakdowns and noisy-label predictions in `eval/runner.py`, `tests/test_p3_5.py`. A second small commit (2aeb4f6) moved the reliability-plot legend (it hid a point) and added the replicate record; the calibration and threshold JSONs regenerated with identical `metrics`.
- Step 0 fix: `p3_regularization_ablation.json` now has `effective_downscale` (final recipe true, no-aug false), asserted against the train transform built from each run's config. All other numbers are identical (asserted).
- CV runs P3-CLS-014..017 (folds 1–4); fold 0 is P3-CLS-006 reused. The saved configs differ only in `fold` and `run_id`, and `src/btmri/{train,models,data}` and `configs/` had no change between P3-CLS-006's code commit (b033f21) and the commit before this task.
- Plane classifier P3-PLN-002; `eval --split val` for every new run.

### Problem: the run script was started a second time
- While the first copy of the run script was still training, a second copy of the same script started at 20:38:53 from another terminal (`pts/3`, no Claude environment variables; process list). This session did not start it. From then until the first copy ended (about 20:50) two GPU jobs ran at once, against the "one GPU job at a time" instruction.
- The user was asked and chose to stop it and to keep and document the duplicates. It had already exited when the stop command ran; its last training line is from 20:51:57 (P3-CLS-020, fold 3, epoch 4).
- Result: P3-CLS-018 and 019 are repeats of 014 and 015 with max |logit difference| 0.0 (`reports/metrics/p3_cv_replicates.json`); P3-CLS-020 is partial (model folder only). None is used anywhere.
- Effect on official runs: only P3-PLN-002 trained while sharing the GPU, so its seconds per epoch are inflated. P3-PLN-002 itself was not repeated; the evidence that sharing does not move numbers is that the two repeats (which also shared the GPU) are bit-identical to the originals. The second copy also overwrote the shared console log; the per-run logs in `logs/` are intact.

### Reading the results (tables below)
- **CV:** fold 0 has the lowest val macro-F1 of the five folds, so the expected optimism from selecting on fold 0 is not visible; differences between folds are larger. The fold-to-fold std is of the same size as the fold-0 differences that decided the backbone (`p3_backbone_comparison.json` → metrics) and larger than those behind the imbalance and Downscale choices, so those choices rest on pre-registered rules, not on a demonstrated advantage. The five folds share training data, so the std is not an independent-sample error bar.
- **Calibration:** T < 1 means the raw model was under-confident (a likely, untested reason: label smoothing). The cross-fitted ECE is close to the full-fit ECE. Most images sit in the top confidence bin; the other bins are small and noisy.
- **Threshold: ESCALATE (Sub-Director → Director).** Plain argmax already has a val tumor sensitivity above the whole D-011 target range [0.97, 0.99], so "highest t with sensitivity ≥ 0.98" moves the dial the wrong way: it adds missed tumors to remove false alarms. A higher target inside the range does not fix it (`p3_threshold.json` → metrics.sweep: the highest t with sensitivity ≥ 0.99 still has sensitivity 0.9904, below argmax). `threshold.json` was not written. **`--final` must wait for the decision:** without that file `btmri.eval` reports argmax only, and a test set is scored once.
- **Threshold options for the Director** (numbers in the table): (A) t = 0.5 — no missed val tumor, same false alarms as argmax, not tuned on val scores; (B) t_keep — same sensitivity as argmax, no false alarm, but it sits just under the bulk of the tumor scores, so a small downward shift on new data would add misses; (C) keep argmax and report no threshold. **Builder recommendation: A**, because a missed tumor is the worse error and it has the most margin. It was not a pre-registered rule, which must be said if chosen. t_keep's perfect specificity is optimistic because it was picked on the same rows.
- **Plane:** the best epoch is the last one (no early stop in 30 epochs); the recipe was not changed. Plane accuracy ≥ 99% is exempt from L8; per-class and per-tumor-class checks are in the tables.

### Local choices
- Report run IDs: P3-REP-008 (CV), 009 (calibration), 010 (threshold), 011 (plane), 012 (replicates).
- Cross-fitting uses scikit-learn `GroupKFold(5)` (no shuffle, deterministic) over `split_group`.
- Threshold sweep points = every distinct calibrated P(tumor) of the val images.
- Plane evaluation: cluster-bootstrap CIs also for per-class precision, per plane and per tumor class; noisy-label images are predicted in the same `btmri.eval` call, so P3.6 reports them for test sets without a second evaluation. The existing plane gate test now supplies the plane columns the real lists have.
- The plane figure is `p3_plane_cm_val.png` (task name); `06_RUBRIC_MAP.md` lists `p3_plane_cm.png` — to be settled when the test panels are added in P3.6.
- Okabe-Ito palette and a single-hue scale for the confusion matrix; the dataviz validator script was not run (Node is not installed).

<!-- p3-5:begin -->
### 5-fold CV of the final recipe (argmax) — `reports/metrics/p3_cv5_resnet50.json`
| fold | run ID | n train / val | val macro-F1 [95% CI] | balanced acc. | accuracy | tumor sens. | tumor spec. | ECE | best / stop epoch | train macro-F1 | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | P3-CLS-006 | 3136 / 784 | 0.9639 [0.9417, 0.9815] | 0.9639 | 0.9630 | 0.9984 | 0.9812 | 0.0327 | 9 / 14 | 0.9997 | 0.0358 |
| 1 | P3-CLS-014 | 3136 / 784 | 0.9825 [0.9707, 0.9920] | 0.9826 | 0.9821 | 1.0000 | 1.0000 | 0.0407 | 7 / 12 | 0.9974 | 0.0149 |
| 2 | P3-CLS-015 | 3135 / 785 | 0.9766 [0.9637, 0.9877] | 0.9766 | 0.9758 | 1.0000 | 1.0000 | 0.0464 | 6 / 11 | 0.9978 | 0.0212 |
| 3 | P3-CLS-016 | 3136 / 784 | 0.9748 [0.9617, 0.9861] | 0.9747 | 0.9745 | 0.9984 | 0.9938 | 0.0443 | 8 / 13 | 0.9987 | 0.0239 |
| 4 | P3-CLS-017 | 3137 / 783 | 0.9660 [0.9446, 0.9816] | 0.9662 | 0.9642 | 1.0000 | 0.9688 | 0.0381 | 28 / None | 1.0000 | 0.0340 |

**Per-class F1** (same JSON)
| fold | glioma | meningioma | pituitary | no tumor |
|---|---|---|---|---|
| 0 | 0.9600 | 0.9360 | 0.9723 | 0.9874 |
| 1 | 0.9702 | 0.9663 | 0.9935 | 1.0000 |
| 2 | 0.9646 | 0.9571 | 0.9848 | 1.0000 |
| 3 | 0.9617 | 0.9567 | 0.9871 | 0.9938 |
| 4 | 0.9731 | 0.9510 | 0.9556 | 0.9841 |

**Mean ± std (ddof = 1)** (same JSON)
| quantity | all 5 folds | folds 1–4 only |
|---|---|---|
| val macro-F1 | 0.9728 ± 0.0077 | 0.9750 ± 0.0069 |
| balanced accuracy | 0.9728 ± 0.0077 | 0.9750 ± 0.0068 |
| accuracy | 0.9719 ± 0.0081 | 0.9742 ± 0.0074 |
| F1 glioma | 0.9659 ± 0.0056 | 0.9674 ± 0.0052 |
| F1 meningioma | 0.9534 ± 0.0112 | 0.9578 ± 0.0063 |
| F1 pituitary | 0.9786 ± 0.0150 | 0.9802 ± 0.0169 |
| F1 no tumor | 0.9931 ± 0.0072 | 0.9945 ± 0.0075 |
| tumor sensitivity | 0.9994 ± 0.0009 | 0.9996 ± 0.0008 |
| tumor specificity | 0.9888 ± 0.0136 | 0.9906 ± 0.0149 |
| ECE | 0.0405 ± 0.0054 | 0.0424 ± 0.0037 |
| train macro-F1 (eval mode) | 0.9987 ± 0.0011 | 0.9985 ± 0.0012 |
| train − val | 0.0259 ± 0.0088 | 0.0235 ± 0.0080 |

Fold 0 was also the selection fold (backbone, imbalance and Downscale choices), so its value is slightly optimistic; folds 1-4 took no part in those choices. In every fold the best epoch was chosen on that fold's own validation images (early stopping), so all five values carry that smaller optimism. The CV measures the stability of the recipe; it is not a test result.

Red flag (L8): highest fold val accuracy 0.9821 < 0.99, so no LEAKAGE CHECK paragraph.

### Temperature scaling, fold-0 val (P3-CLS-006) — `reports/metrics/p3_calibration.json`
| quantity | before (T = 1) | after (T = 0.7758) |
|---|---|---|
| NLL | 0.1338 | 0.1205 |
| ECE (15 bins) | 0.0327 | 0.0112 |

- Cross-fitted ECE (honesty check; GroupKFold(5) over split_group; T fitted on 4 parts, ECE on the pooled held-out parts): **0.0139**; T per part: 0.760, 0.809, 0.786, 0.727, 0.789. The official T is the full-val fit.
- n = 784 rows, 449 split groups. Argmax unchanged: True. The saved val logits reproduce the checkpoint (max abs difference 0.0).
- Saved: `models/P3-CLS-006/calibration.json`.

### Tumor threshold candidates on T-scaled fold-0 val — `reports/metrics/p3_threshold.json`
n = 784 (624 tumor, 160 no tumor); tumor if P(tumor) >= t; then type = argmax over the tumor classes.
| rule | t | sensitivity | specificity | FN | FP | PPV | NPV | 4-class macro-F1 | balanced acc. |
|---|---|---|---|---|---|---|---|---|---|
| plain argmax | — | 0.9984 | 0.9812 | 1 | 3 | 0.9952 | 0.9937 | 0.9639 | 0.9639 |
| t_rule (sens ≥ 0.98) | 0.9690 | 0.9808 | 1.0000 | 12 | 0 | 1.0000 | 0.9302 | 0.9555 | 0.9580 |
| t_keep (sens ≥ argmax) | 0.9140 | 0.9984 | 1.0000 | 1 | 0 | 1.0000 | 0.9938 | 0.9682 | 0.9686 |
| t = 0.5 | 0.5000 | 1.0000 | 0.9812 | 0 | 3 | 0.9952 | 1.0000 | 0.9653 | 0.9651 |

**Status: ESCALATE (Sub-Director → Director)** — sensitivity at t_rule 0.9808 < sensitivity of argmax 0.9984.
Threshold file: not written.

### Plane classifier P3-PLN-002, fold-0 val — `reports/metrics/p3_plane_eval.json`
efficientnet_b0; train 3122 images (14 plane_label_noisy dropped), best / early-stop epoch 30 / None, train macro-F1 (eval mode) 1.0000, train − val 0.0025.
Overall (n = 783, 2 errors): accuracy 0.9974 [0.9932, 1.0000], macro-F1 0.9975 [0.9934, 1.0000], balanced accuracy 0.9972.

| true plane | n | precision | recall (= accuracy) [95% CI] | F1 | → axial | → coronal | → sagittal |
|---|---|---|---|---|---|---|---|
| axial | 222 | 1.0000 | 0.9955 [0.9840, 1.0000] | 0.9977 | 221 | 0 | 1 |
| coronal | 266 | 1.0000 | 0.9962 [0.9871, 1.0000] | 0.9981 | 0 | 265 | 1 |
| sagittal | 295 | 0.9933 | 1.0000 [1.0000, 1.0000] | 0.9966 | 0 | 0 | 295 |

**Plane accuracy within each tumor class**
| tumor class | n | correct | accuracy [95% CI] |
|---|---|---|---|
| glioma | 184 | 183 | 0.9946 [0.9803, 1.0000] |
| meningioma | 208 | 208 | 1.0000 [1.0000, 1.0000] |
| pituitary | 231 | 230 | 0.9957 [0.9855, 1.0000] |
| no tumor | 160 | 160 | 1.0000 [1.0000, 1.0000] |

**`plane_label_noisy` val images** (n = 1; excluded from every plane metric (D-019))
| image | tumor class | filename plane | predicted plane | highest probability |
|---|---|---|---|---|
| brisc2025_train_01467_me_ax_t1.jpg | meningioma | ax | ax | 0.9763 |

Loader checks: train 3122 / val 783 images, 0 plane_label_noisy, 0 non-dev (so 0 test or excluded) ids.
plane accuracy is exempt from the >= 99% rule (CLAUDE.md L8); per-class checks are in each section.

### Figure captions
- `reports/figures/p3_reliability.png` — *Caption:* accuracy against mean confidence in 15 confidence bins on fold-0 val, before and after temperature scaling (T = 0.776; ECE 0.0327 → 0.0112), with the number of images in each bin below; most images sit in the highest bins, so sparse bins move a lot.
- `reports/figures/p3_threshold_curve.png` — *Caption:* tumor sensitivity and specificity against the threshold on calibrated P(tumor), fold-0 val, with the t_rule, t_keep and 0.5 candidates and the plain-argmax operating point (dotted lines); right panel zoomed. Status of the rule: ESCALATE (Sub-Director → Director).
- `reports/figures/p3_plane_cm_val.png` — *Caption:* plane classifier confusion matrix on fold-0 val as counts and as shares of each true plane (n = 783, accuracy 0.9974).
<!-- p3-5:end -->

## 2026-11-27 — P3.6 Final evaluation (`--final`, once per model × set), baselines, A12 shortcut checks

**Decisions:** D-004/A12, D-009, D-011 (amended A15), D-012 (+A12), D-014, D-017, D-018 (+A9, A14), D-019. CLAUDE.md L1–L8.

### Director decision A15 (quoted verbatim from the task; also in `reports/metrics/p3_threshold.json` → metrics.director_decision)
> "Option A ACCEPTED. D-011 amended: primary decision rule = tumor if calibrated P(tumor) = 1 − P(no tumor) ≥ 0.5; type = argmax over the three tumor classes. Secondary labelled rows from the same single --final predictions (no re-evaluation): plain 4-class argmax and the pre-registered t = 0.969. t_keep rejected (fitted to val). In the report, state openly that the pre-registered rule contradicted its own purpose on val and was corrected on val evidence before any test access."

A15 is already in `docs/02_DECISIONS.md` (commit f84ebee). Applied by `btmri.eval.apply_a15` (P3-REP-013): `models/P3-CLS-006/threshold.json` written (threshold 0.5, T, rule text, secondary rules; plus the exact pre-registered value `t_rule` = 0.968970169241228, because the rounded 0.969 is not the same operating point), `p3_threshold.json` status "final (A15)", val sensitivity 1.0000 / specificity 0.9812 at 0.5 (`p3_threshold.json` → metrics.val_at_chosen_threshold).

### Pre-flight (no test row, image or label read) — `reports/metrics/p3_preflight.json`
| check | result |
|---|---|
| a) A15 dry run on fold-0 val (`btmri.eval --split val --counterfactual --tag a15`, clean tree bb8e9ba) | primary rule sensitivity 1.0, specificity 0.98125 (FN 0, FP 3) = `p3_threshold.json`; saved val logits reproduced (max diff 0.0) |
| a) argmax against `P3-CLS-006_val.json` | per-image argmax predictions identical; the whole saved panel is identical on the dry run's logits at T = 1 (70 numbers); uncalibrated ECE identical |
| a) one expected difference | the saved val JSON was written before calibration existed (T = 1). With T-scaled probabilities the one-vs-rest ROC-AUC of gl/me/pi and its macro mean move in the 4th decimal (values in `p3_preflight.json`), and ECE is the calibrated one. Temperature scaling cannot change an argmax but does change the ranking across images. Judged expected, not a failed check; flagged in the SUMMARY |
| b) checkpoint sha256 | P3-CLS-006, P3-PLN-002 and the five baselines equal the values recorded at their val evaluation |
| c) test-set log | 0 rows for any P3 model. The table was not empty: it holds 36 rows of the P1/P2 shortcut-audit probes (official), so "0 rows" is read as "no row for a model of this task" |
| c) pytest | 360 passed, 1 skipped (the headline-table test, which has no table yet) |
| c) commits | code committed before any run: bb8e9ba, cfee103 |

Before the first `--final` call, all 18 evaluations and every report step were rehearsed on fold-0 **validation** rows standing in for the test sets, with a temporary log (`btmri.eval.rehearsal`, outputs in git-ignored `logs/rehearsal/`).

Note for the report: the official test had been scored earlier by the P1/P2 shortcut-audit probes (logged above), among them a scale-only probe and an 8×8 probe fitted on all dev; the P3 baselines are different fits (fold-0 train). No P3 model had touched any test set.

<!-- p3-6:begin -->
### Headline results, primary rule — `reports/metrics/p3_eval_<set>.json` → rules.threshold
| set | n | accuracy | macro-F1 | tumor sens. | tumor spec. | ECE T-scaled | ECE uncal. |
|---|---|---|---|---|---|---|---|
| internal-test (headline) | 979 | 0.9704 [0.9569, 0.9829] | 0.9712 [0.9582, 0.9831] | 0.9974 [0.9932, 1.0000] | 0.9950 [0.9839, 1.0000] | 0.0205 | 0.0422 |
| official (paper-comparable, leakage-affected) | 1000 | 0.9690 [0.9564, 0.9808] | 0.9702 [0.9579, 0.9812] | 0.9965 [0.9918, 1.0000] | 0.9714 [0.9346, 1.0000] | 0.0121 | 0.0389 |
| clean-t1 | 424 | 0.9693 [0.9499, 0.9858] | 0.9282 [0.8809, 0.9636] | 0.9966 [0.9884, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0135 | 0.0420 |
| clean-t2 | 294 | 0.9558 [0.9298, 0.9797] | 0.9003 [0.8357, 0.9557] | 0.9947 [0.9835, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0134 | 0.0408 |

Every official row is **paper-comparable, leakage-affected: 56.6% near-duplicates**. All tables of this task: `reports/metrics/p3_headline_table.md`.

### The three decision rules — `p3_eval_<set>.json` → rules.*.overall.panel
| set | rule | missed tumors (FN) | false alarms (FP) | PPV | NPV | binary F1 | 4-class accuracy | 4-class macro-F1 | images where primary ≠ argmax |
|---|---|---|---|---|---|---|---|---|---|
| internal-test (headline) | primary (A15, t = 0.5) | 2 | 1 | 0.9987 | 0.9900 | 0.9981 | 0.9704 | 0.9712 | 0 |
| internal-test (headline) | argmax | 2 | 1 | 0.9987 | 0.9900 | 0.9981 | 0.9704 | 0.9712 | — |
| internal-test (headline) | t_rule 0.969 (pre-registered) | 13 | 0 | 1.0000 | 0.9390 | 0.9916 | 0.9612 | 0.9613 | — |
| official (paper-comparable, leakage-affected) | primary (A15, t = 0.5) | 3 | 4 | 0.9954 | 0.9784 | 0.9959 | 0.9690 | 0.9702 | 0 |
| official (paper-comparable, leakage-affected) | argmax | 3 | 4 | 0.9954 | 0.9784 | 0.9959 | 0.9690 | 0.9702 | — |
| official (paper-comparable, leakage-affected) | t_rule 0.969 (pre-registered) | 21 | 1 | 0.9988 | 0.8688 | 0.9871 | 0.9550 | 0.9522 | — |
| clean-t1 | primary (A15, t = 0.5) | 1 | 0 | 1.0000 | 0.9926 | 0.9983 | 0.9693 | 0.9282 | 0 |
| clean-t1 | argmax | 1 | 0 | 1.0000 | 0.9926 | 0.9983 | 0.9693 | 0.9282 | — |
| clean-t1 | t_rule 0.969 (pre-registered) | 7 | 0 | 1.0000 | 0.9504 | 0.9878 | 0.9575 | 0.9137 | — |
| clean-t2 | primary (A15, t = 0.5) | 1 | 0 | 1.0000 | 0.9906 | 0.9973 | 0.9558 | 0.9003 | 0 |
| clean-t2 | argmax | 1 | 0 | 1.0000 | 0.9906 | 0.9973 | 0.9558 | 0.9003 | — |
| clean-t2 | t_rule 0.969 (pre-registered) | 6 | 0 | 1.0000 | 0.9459 | 0.9839 | 0.9422 | 0.8860 | — |

### Reading the results
- **Official vs internal-test:** Δ macro-F1 -0.0011 [-0.0195, +0.0168], Δ accuracy -0.0014 [-0.0191, +0.0167] (`p3_eval_official.json` → gap_official_minus_internal). No inflation of the official score is visible. Both intervals include zero but do not rule out a small gap either way, and the two sets also differ in class mix.
- **Why the 56.6% may not show:** of the 566 official images with a near-duplicate in official train, 372 have one among the 3136 images this model was trained on; 106 point only to internal-test and 85 to fold-0 val (`p3_eval_official.json` → near_duplicates_vs_model_training). A model trained on all of official train would have every one of them in its training data. This is a likely explanation, not a tested one: it is a count, and no score was split by it.
- **With / without a train near-duplicate** (`p3_eval_official.json` → by_train_near_duplicate): tumor-image accuracy 0.9770 [0.9623, 0.9895] (yes, n = 566) vs 0.9524 [0.9238, 0.9774] (no, n = 434). All no-tumor images are in the 'no' group, so the 4-class macro-F1 of the 'yes' group is undefined; the groups differ in class mix and are not a controlled comparison.
- **Clean sets:** accuracy stays close to internal-test while macro-F1 is lower, mostly through meningioma (and, in clean-t2, pituitary, 20 images): meningioma recall 0.8000 [0.6000, 0.9630] on 25 images (clean-t1) and 0.7826 [0.5832, 0.9566] on 23 (clean-t2), both wide (small n). The clean lists keep the official images without a look-alike in train, which is also a selection of unusual images (D-007), so the drop cannot be attributed to leakage alone.
- **Bootstrap:** no degenerate resample in any overall interval; per-plane intervals have up to 57 (clean-t1) and 106 (clean-t2) degenerate resamples of 1,000 (a class not drawn), reported per interval as `n_degenerate`.
- **ROC-AUC, PR-AUC and ECE** use the calibrated (T-scaled) probabilities.

### A12 shortcut checks — `reports/metrics/p3_shortcut_checks.json`
| variant | n_tumor | n_identity | non-identity n | flip rate (primary) | ΔP(no) |
|---|---|---|---|---|---|
| A1 | 779 | 48 | 731 | 0.0000 [0.0000, 0.0000] | +0.0005 [+0.0002, +0.0008] |
| A2 | 779 | 48 | 731 | 0.0000 [0.0000, 0.0000] | +0.0006 [+0.0004, +0.0009] |

Largest flip rate of any rule, variant, class or bin: 0.0000 (limit 0.20). Shrinking a tumor image to the no-tumor source's resolution never turned a tumor call into 'no tumor'; P(no) rises by a very small amount. The test covers this one direction and this one resolution cue, not every difference between the sources.
Scale-only probe on internal-test: macro-F1 0.5292 [0.4798, 0.5795], sensitivity 0.9114 [0.8573, 0.9496], specificity 0.6300 [0.5294, 0.7392]. Lowest non-sparse per-class recall by scale bin: 0.8611 (glioma, Q1, n = 36).

### Plane classifier per-class checks — `reports/metrics/p3_plane_eval.json`
| set | n | accuracy | correct, glioma | correct, meningioma | correct, pituitary | correct, no tumor | plane_label_noisy (in no metric) |
|---|---|---|---|---|---|---|---|
| internal-test (headline) | 973 | 0.9990 | 228/228 | 256/256 | 289/289 | 199/200 | 6 (6 agree with the filename) |
| official (paper-comparable, leakage-affected) | 991 | 0.9970 | 252/252 | 299/301 | 298/298 | 139/140 | 9 (6 agree with the filename) |
| clean-t1 | 424 | 0.9929 | 185/185 | 23/25 | 80/80 | 133/134 | 0 (0 agree with the filename) |
| clean-t2 | 294 | 0.9898 | 146/146 | 21/23 | 20/20 | 104/105 | 0 (0 agree with the filename) |
Accuracy ≥ 99% is exempt from L8 for the plane task. On the official set the parquet holds the metric rows only; with the noisy-label images listed apart they add up to the 1,000 released images.

### Baseline vs final, internal-test and official — `reports/metrics/p3_baseline_vs_final.json`
| model | internal-test macro-F1 | official macro-F1 (leakage-affected) | internal-test sens. / spec. |
|---|---|---|---|
| majority | 0.1140 [0.0963, 0.1309] | 0.1154 [0.1048, 0.1255] | 1.0000 / 0.0000 |
| scale-only probe | 0.5292 [0.4798, 0.5795] | 0.5270 [0.4918, 0.5614] | 0.9114 / 0.6300 |
| 8x8 thumbnail probe | 0.8574 [0.8248, 0.8851] | 0.8273 [0.8023, 0.8516] | 0.9820 / 0.8900 |
| logistic regression 32x32 | 0.7802 [0.7389, 0.8156] | 0.7765 [0.7453, 0.8060] | 0.9679 / 0.8700 |
| small CNN | 0.9159 [0.8929, 0.9373] | 0.8330 [0.8076, 0.8561] | 0.9923 / 0.9600 |
| final classifier, primary (A15, t = 0.5) | 0.9712 [0.9582, 0.9831] | 0.9702 [0.9579, 0.9812] | 0.9974 / 0.9950 |
| final classifier, argmax | 0.9712 [0.9582, 0.9831] | 0.9702 [0.9579, 0.9812] | 0.9974 / 0.9950 |

### LEAKAGE CHECK (L8)
4-class accuracy is below 0.99 on every set under every rule (highest 0.9704), so the stop and the official-test paragraph of the task are not triggered. The **derived binary** accuracy (tumor vs no tumor, primary rule) is above 0.99: internal-test (headline) 0.9969, official (paper-comparable, leakage-affected) 0.9930, clean-t1 0.9976, clean-t2 0.9966 (`p3_final_checks.json` → red_flags). What was checked:
- Overlap with training: dev ↔ internal-test duplicate edges: exact 0, NCC raw 0, NCC cropped 0, tier-2 0; clean-list edges to official train: clean-t1 0, clean-t2 0 (`p2_splits.json` → edge_level_audit); no test table holds a dev id (`p3_final_checks.json` → sets). The official set has near-duplicates by release (above).
- Source confound (the likely reason, not proven): the no-tumor class comes from a different source. On internal-test an 8×8 thumbnail probe already reaches sensitivity / specificity 0.9820 / 0.8900 and the small CNN 0.9923 / 0.9600. So tumor-vs-no-tumor is partly separable from coarse appearance, and the binary figures must not be read as clinical detection performance. No external test has been run (optional P8).
- The resolution cue was tested in one direction (counterfactual above): lowering a tumor image's resolution flips no tumor call.
- Earlier tasks applied L8 to 4-class accuracy only; CV folds 1, 2 had tumor sensitivity and specificity of 1.0 on validation (`p3_cv5_resnet50.json`) without a paragraph. Flagged for the Director.

### Disclosure for the report (A15)
The pre-registered threshold rule (highest t with val sensitivity ≥ 0.98) contradicted its own purpose on validation: it missed more tumors than plain argmax. It was corrected to P(tumor) ≥ 0.5 on validation evidence, before any P3 model was evaluated on a test set. On every test set the corrected rule gives the same predictions as plain argmax (table above), so the correction changes no test number relative to argmax; the literal pre-registered rule is reported beside it.

### Self-checks — `reports/metrics/p3_final_checks.json`, `reports/metrics/p3_preflight.json`
- Test-set log: 18 rows for this task, 0 duplicates (36 earlier P1/P2 audit rows unchanged): P3-CLS-006 × internal_test; P3-CLS-006 × official; P3-CLS-006 × clean_t1; P3-CLS-006 × clean_t2; P3-PLN-002 × internal_test; P3-PLN-002 × official; P3-PLN-002 × clean_t1; P3-PLN-002 × clean_t2; P3-BAS-001 × internal_test; P3-BAS-001 × official; P3-BAS-003 × internal_test; P3-BAS-003 × official; P3-BAS-005 × internal_test; P3-BAS-005 × official; P3-BAS-006 × internal_test; P3-BAS-006 × official; P3-BAS-007 × internal_test; P3-BAS-007 × official.
- Every metric of the 18 run JSONs recomputed from its parquet (17210 numbers, plus 906 counterfactual numbers), headline values also with scikit-learn.
- T = 0.775766 and thresholds {'threshold': 0.5, 't_rule': 0.968970169241228} read from models/P3-CLS-006 (written before the first --final run at 2026-11-27T17:15:16+02:00); nothing fitted on test.
- Rows per table (dev ids in all: 0): P3-CLS-006_internal_test 979; P3-CLS-006_official 1000; P3-CLS-006_clean_t1 424; P3-CLS-006_clean_t2 294; P3-PLN-002_internal_test 973; P3-PLN-002_official 991; P3-PLN-002_clean_t1 424; P3-PLN-002_clean_t2 294; P3-BAS-001_internal_test 979; P3-BAS-001_official 1000; P3-BAS-003_internal_test 979; P3-BAS-003_official 1000; P3-BAS-005_internal_test 979; P3-BAS-005_official 1000; P3-BAS-006_internal_test 979; P3-BAS-006_official 1000; P3-BAS-007_internal_test 979; P3-BAS-007_official 1000.
- All 18 --final runs from a clean tree at ['4d03cea'].
<!-- p3-6:end -->

### What was done (P3.6, in order)
1. Code committed (bb8e9ba, cfee103): three labelled rules from one inference pass (`eval/runner.py`), `apply_a15`, `--tag` for val dry runs, two-sample cluster bootstrap, `final_report`, `final_figures`, `final_checks`, `preflight`, `rehearsal`; the official log/row label now carries the 56.6%; tests in `tests/test_eval_gate.py`, `tests/test_p3_6.py`.
2. A15 applied, rehearsal on val rows, pre-flight (above), commit 4d03cea.
3. `--final`, each exactly once, from the clean tree 4d03cea: classifier on internal-test (with `--counterfactual`; red-flag stop checked: not triggered), official, clean-t1, clean-t2; plane classifier on the four sets; baselines P3-BAS-001/003/005/006/007 on internal-test and official. No crash, no repeat.
4. Post-processing only (no model loaded): `plane_report --splits internal_test official clean_t1 clean_t2`, `final_report`, `final_figures`, `final_checks`, `p36_docs`. After the runs two things were added to the reports (0975947): near-duplicate partner counts and the derived binary accuracy; the summaries were regenerated from the same saved predictions.

### Files
- Metrics: `P3-<run>_<split>.json` (18), `p3_eval_<set>.json` (4), `p3_plane_eval.json`, `p3_baseline_vs_final.json`, `p3_shortcut_checks.json`, `p3_threshold.json`, `p3_preflight.json`, `p3_final_checks.json`, `p3_headline_table.md`, `P3-CLS-006_val_a15.json`.
- Predictions: `reports/predictions/<run_id>_<split>.parquet` for all 18 runs, plus `P3-CLS-006_val_a15.parquet`.
- `models/P3-CLS-006/threshold.json` (git-ignored).

### Local choices
- Secondary rule uses the exact pre-registered value from `p3_threshold.json`, not the rounded 0.969.
- Val dry run writes `_val_a15` outputs (new `--tag`, refused on test splits), so the earlier `P3-CLS-006_val` files are untouched.
- Gap = official − internal-test; the two sets' clusters are resampled independently (seed 42, 1,000).
- Near-duplicate split: also tumor-image accuracy and tumor-class macro-F1, because the "yes" group has no no-tumor image.
- Counterfactual under argmax is summarized from the same inference pass as the primary rule.
- Added beyond the task: near-duplicate partner counts, derived binary accuracy, the headline table's per-class / gap / near-duplicate / overlap / scale-bin tables.
- `calibration_report` now keeps the A15-amended `p3_threshold.json` (checks it, does not rewrite it).
- Report run IDs P3-REP-013..021. ROC panels are zoomed to the corner where the curves differ. Okabe-Ito palette; the dataviz validator script was not run (Node is not installed).

### Problems and how they were handled
- The saved val JSON predates calibration, so its ROC-AUC differ in the 4th decimal from the A15 dry run (pre-flight table).
- The test-set log was not empty before this task (36 P1/P2 audit rows); "0 rows" was applied to the models of this task.
- "The official parquet has 1,000 rows" holds for the classifier and baselines. The plane parquet holds fewer by design (D-019): rows + `plane_label_noisy` images = 1,000.
- The rehearsal stopped once at the plane report's dirty-tree refusal (code not yet committed); the git state was stubbed inside the rehearsal only.
- The recompute check allows 1e-6 on probabilities because baseline log-probabilities are stored as float32; every metric still matches within 1e-9.
- `plane_report` also writes one matrix per split (`p3_plane_cm_<split>.png`); kept and captioned. The four-set figure the rubric map names is `p3_plane_cm.png`.

### Figure captions (P3.6)
- `reports/figures/p3_cm_internal_test.png` — *Caption:* tumor classifier on internal-test (headline), primary rule, counts and row-normalized; the confusions are mainly between meningioma and the other two tumor types.
- `reports/figures/p3_cm_official.png` — *Caption:* the same on the official test as released (paper-comparable, leakage-affected: 56.6% near-duplicates).
- `reports/figures/p3_cm_clean_t1.png` — *Caption:* the same on clean-t1; the meningioma row has few images (wide, small n).
- `reports/figures/p3_cm_clean_t2.png` — *Caption:* the same on clean-t2; meningioma and pituitary have few images.
- `reports/figures/p3_roc_internal_test.png` — *Caption:* one-vs-rest ROC per class and binary tumor ROC on internal-test, zoomed, with the primary and argmax operating points.
- `reports/figures/p3_roc_official.png` — *Caption:* the same on the official test (leakage-affected).
- `reports/figures/p3_roc_clean_t1.png` — *Caption:* the same on clean-t1.
- `reports/figures/p3_roc_clean_t2.png` — *Caption:* the same on clean-t2; steps are large because some classes have few images.
- `reports/figures/p3_pr_binary.png` — *Caption:* binary precision-recall (tumor vs no tumor) on the four sets, full range and zoom; the tumor share differs by set.
- `reports/figures/p3_plane_cm.png` — *Caption:* plane classifier confusion matrices on the four test sets (count and share of the true plane), noisy-label images excluded.
- `reports/figures/p3_plane_cm_internal_test.png`, `p3_plane_cm_official.png`, `p3_plane_cm_clean_t1.png`, `p3_plane_cm_clean_t2.png` — *Caption:* the same matrices one set per file (official: leakage-affected).
- `reports/figures/p3_official_vs_internal.png` — *Caption:* macro-F1, balanced accuracy, tumor sensitivity and specificity with 95% cluster-bootstrap CIs on internal-test, official (leakage-affected) and the clean sets, primary rule; the axis does not start at zero.
- `reports/figures/p3_counterfactual.png` — *Caption:* internal-test resolution counterfactual, flip rate to "no tumor" and change of P(no tumor), per class and original-scale bin, variants A1 and A2.

<!-- p3-7:begin -->
## 2026-11-27 — P3.7 Phase-final docs, leakage by partner location

**Decisions:** D-007, D-011 (A15), D-012, D-017, D-018 (+A14), D-019. CLAUDE.md L1, L5, L7, L8.
No `--final` run, no inference, no model loaded: everything is recomputed from the saved test parquets or copied from earlier JSONs. The test-set log has 18 P3 rows, unchanged. No tag, no "accepted" entry.

### What was done
- Leakage by partner location: `p3_eval_official.json` → `leakage_by_partner_location` (run P3-REP-022, `btmri.eval.leakage_partner`); every section the file already had is unchanged (asserted).
- A15 secondary row: the pre-registered t = 0.9690 rule (T-scaled) **was already present** in `p3_eval_<set>.json` for all four sets, so nothing was recomputed. It was missing only from the per-set tables of `p3_headline_table.md` and was added there from the JSON. The official partner table has it too.
- Headline table regenerated by script. The title of its overlap table now says "official-train images" (it said "of those train images", which was wrong wording; counts unchanged).
- `p3_report_facts.json` (P3-REP-023): model bundle sha256 and sizes, val runs with derived binary accuracy ≥ 0.99, confusion counts. Both `best.pt` hashes equal those of the evaluated checkpoints.
- `PHASE_3_REPORT.md`, the P3 part of `DEFENSE.md` and this entry are rendered from `docs/templates/` by `btmri.eval.phase_report`; `tests/test_p3_report.py` checks them against the JSON.
- Rubric map: the P3 rows of steps 6–8 were already Done; rows or parts that belong to P4, P5 and P7 stay Planned (not N/A, they are still to be done).

### Leakage by partner location (official: paper-comparable, leakage-affected)
Source: `reports/metrics/p3_eval_official.json` → leakage_by_partner_location (official: paper-comparable, leakage-affected)

| partner location | n | gl / me / pi / no | accuracy (primary) | tumor-image accuracy (primary) | tumor-image accuracy (argmax) | tumor-image accuracy (t_rule) |
|---|---|---|---|---|---|---|
| (a) partner among the model's training images | 372 | 45 / 182 / 145 / 0 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9892 [0.9735, 1.0000] |
| (b) partner in fold-0 validation only | 85 | 9 / 45 / 31 / 0 | 0.9412 [0.8721, 0.9885] | 0.9412 [0.8721, 0.9885] | 0.9412 [0.8721, 0.9885] | 0.8941 [0.8148, 0.9630] |
| (c) partner in internal-test only | 106 | 15 / 48 / 43 / 0 | 0.9245 [0.8636, 0.9714] | 0.9245 [0.8636, 0.9714] | 0.9245 [0.8636, 0.9714] | 0.8868 [0.8182, 0.9460] |
| (d) partner excluded or dropped only (counts only) | 3 | 0 / 3 / 0 / 0 | counts only | counts only | counts only | counts only |
| (e) no train partner | 434 | 185 / 28 / 81 / 140 | 0.9585 [0.9360, 0.9781] | 0.9524 [0.9238, 0.9774] | 0.9524 [0.9238, 0.9774] | 0.9354 [0.9024, 0.9651] |

(a) vs (e), tumor images, primary rule: difference +0.0476; the intervals do not overlap, so the "no clear evidence" wording does not apply. The P3.6 sentences "No inflation of the official score is visible" and "likely explanation, not a tested one" hold for the overall gap only; this split is the test they lacked (not controlled for class mix, and specified after the score was known).

### LEAKAGE CHECK (L8), extended — L8 reading pending Director confirmation
Conservative reading used here: **any** tumor-classification accuracy ≥ 99%, 4-class or derived binary (tumor vs no tumor), validation or test.

**Validation** (12 run × rule rows; CV folds 1 and 2 have sensitivity 1.0000 / 1.0000 and specificity 1.0000 / 1.0000):

Source: `reports/metrics/p3_report_facts.json`

| run ID | rule | n | derived binary accuracy | sensitivity | specificity | 4-class accuracy | JSON |
|---|---|---|---|---|---|---|---|
| P3-CLS-005 | argmax | 784 | 0.9949 | 0.9984 | 0.9812 | 0.9528 | `reports/metrics/P3-CLS-005_val.json` |
| P3-CLS-006 | argmax | 784 | 0.9949 | 0.9984 | 0.9812 | 0.9630 | `reports/metrics/P3-CLS-006_val.json` |
| P3-CLS-006 | primary (A15, t = 0.5) | 784 | 0.9962 | 1.0000 | 0.9812 | 0.9643 | `reports/metrics/P3-CLS-006_val_a15.json` |
| P3-CLS-007 | argmax | 784 | 0.9949 | 0.9984 | 0.9812 | 0.9668 | `reports/metrics/P3-CLS-007_val.json` |
| P3-CLS-008 | argmax | 784 | 0.9936 | 1.0000 | 0.9688 | 0.9643 | `reports/metrics/P3-CLS-008_val.json` |
| P3-CLS-009 | argmax | 784 | 0.9962 | 0.9952 | 1.0000 | 0.9554 | `reports/metrics/P3-CLS-009_val.json` |
| P3-CLS-010 | argmax | 784 | 1.0000 | 1.0000 | 1.0000 | 0.9643 | `reports/metrics/P3-CLS-010_val.json` |
| P3-CLS-013 | argmax | 784 | 0.9911 | 0.9936 | 0.9812 | 0.9439 | `reports/metrics/P3-CLS-013_val.json` |
| P3-CLS-014 | argmax | 784 | 1.0000 | 1.0000 | 1.0000 | 0.9821 | `reports/metrics/P3-CLS-014_val.json` |
| P3-CLS-015 | argmax | 785 | 1.0000 | 1.0000 | 1.0000 | 0.9758 | `reports/metrics/P3-CLS-015_val.json` |
| P3-CLS-016 | argmax | 784 | 0.9974 | 0.9984 | 0.9938 | 0.9745 | `reports/metrics/P3-CLS-016_val.json` |
| P3-CLS-017 | argmax | 783 | 0.9936 | 1.0000 | 0.9688 | 0.9642 | `reports/metrics/P3-CLS-017_val.json` |

**Test:** derived binary accuracy, primary rule: internal-test 0.9969, official 0.9930, clean-t1 0.9976, clean-t2 0.9966 (`p3_final_checks.json`). Subgroup: official images with a trained-on near-duplicate have accuracy 1.0000 (n = 372).

**What overlap exists:** 56.6% = 566/1,000 official images have a near-duplicate in official train; 372 of them have one in this model's training images (`p3_eval_official.json`). The official-test numbers and that subgroup are affected by it.

**What was checked:** dev folds and internal-test are separated by split groups (grouping edges crossing: 0; clean-t2 edges to official train: 0; `p2_splits.json`), asserted by `tests/test_p2_leakage.py`; no test table holds a dev id (`p3_final_checks.json`). So duplicates across train and validation do not explain the validation figures. Source difference is the likely explanation, not proven: no-tumor images come from another source, and an 8×8 thumbnail probe already reaches sensitivity / specificity 0.9856 / 0.8625 on fold-0 val. The resolution cue was tested in one direction (no flips). Not checked: an external test set; other source cues.

**Consequence:** the binary figures are not reported as clinical detection performance. Under this reading, the internal-test value should have stopped P3.6 before the write-up (Brief item 12); it was written up with a paragraph and flagged. Director to confirm the reading.

### Local choices
- Partner groups: first match in the order (a) training rows, (b) fold-0 val, (c) internal-test, (d) excluded or dropped; (e) = no partner. Bootstrap over `split_group_all`, 1,000 resamples, seed 42.
- Report run IDs P3-REP-022, 023. Prep commits before rebuilding the JSON (as in P2.7), then the docs commit.
- Templates live in `docs/templates/` (new folder).

### Problems and fixes
- The first rebuild of `p3_eval_official.json` refused to write: an existing section looked changed. Cause: undefined values are `null` in the file and `NaN` in memory. The check now treats them as equal; no value differed.
<!-- p3-7:end -->

P3 accepted by Director 2026-11-28 ~02:45 (written ACCEPT received)
