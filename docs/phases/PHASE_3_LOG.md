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
