# Phase 4 Log — Segmentation (Model B)

## 2026-11-28 03:35 — P4.1: train/eval framework, metric tests, 1-epoch smoke runs

**Done.** U-Net training script, segmentation mode of `btmri.eval` behind the unchanged gate, metric module, tests, two 1-epoch
smoke runs on fold 0 (val only), augmentation figure, `make train-seg`. No test set was read; no `--final` run.

**Files.** `src/btmri/train/{segment,seg_loss,seg_timing}.py`, `src/btmri/eval/{seg_metrics,seg_predict,seg_runner,brain_area_check}.py`,
`src/btmri/eval/__main__.py` (`--task seg`, `--run` alias), `src/btmri/models/seg.py`, `src/btmri/data/seg_aug_figure.py`,
`src/btmri/utils/config.py` (segmentation config loader), `src/btmri/train/runs.py` (SEG run kind), `configs/seg_base.yaml`,
`configs/seg_smoke.yaml`, `tests/test_seg_metrics.py`, `tests/test_seg_train.py`, `tests/test_eval_gate.py`, `Makefile`.

**Decisions used.** D-013, D-012, D-018 (A9, A14, A16), D-010 (augmentation + Downscale), D-017, D-019; CLAUDE.md L1–L9.

**Concepts.** *Dice* is how much the predicted and true tumor areas overlap (2·overlap / sum of the two areas). *IoU* is the
overlap divided by the union. A *U-Net* is a network that shrinks the image to understand it, then enlarges it back to mark
every pixel.

**Environment.** `segmentation_models_pytorch` was already importable in `.venv`; nothing was installed, so no new pip snapshot.

**Input.** Image = `data.image_variant: zeroed` → metadata column `processed_z_path` (the same one P3's ClassificationDataset
reads; background zeroed, d = 10). Mask = metadata `mask_path`, binarized at 127.

### Sub-Director local choices (approved)
Only the labels G1, G2, G4, G6, G8 and G11 are attached to items in the P4.1 prompt. G3, G5, G7, G9 and G10 are not identified
in the prompt or in the repo, so they are not recorded here by name (open question for the Sub-Director). All STEPS values were
implemented as written.
- **G1 (loss):** `dice_bce` = (1−w)·DiceLoss + w·BCEWithLogits, w = 0.5 (range 0.3–0.7); DiceLoss = smp binary, from logits,
  summed over the whole batch (a batch with no tumor pixel at all has Dice term 0). `bce` selectable by `loss.name`.
- **G2:** weight decay 1e-2 (D-010 range by analogy, same as P3).
- **G4:** min component area 0 during training and selection.
- **G6:** D-010 geometric + brightness/contrast augmentation + Downscale p 0.4 (range 0.3–0.5).
  **Addition:** resolution-counterfactual hook for P4.4: P3's A1 function and target side (344 px), tumor images, non-identity only;
  saves `cf_pred_area`, `cf_dice`, `cf_empty` (raw and `cf_pp_*` at the model's min area) and the `cf/` masks. Unit-tested; one
  code-path dry run on **val** (outputs in a scratch folder, not kept, no number used). Not run on any test set.
  **P4.4 must pass `--counterfactual` inside the single internal-test `--final` call.**
- **G8:** size tertile cut-points from fold-0 TRAIN tumor mask areas: 693 and 1485 px (`reports/metrics/P4-SEG-001.json` → `size_tertiles`).
- **G11 (brain area):** the two candidates differ by more than 1% on 10/10 dev images (max 3316 px, max relative 6.18%;
  `reports/metrics/p4_brain_area_check.json`), so the **non-zero-pixel count** is used. Reason: `zeroed_px_frac` refers to the head mask
  dilated by 10 px. Limitation: neither candidate is brain tissue only, so "% of brain" means "% of the non-zero head area".

### Builder local choices
- **Deterministic algorithms off** (CLAUDE.md §10): they cost 27.6% per training step (0.0780 vs 0.0611 s;
  limit 20%; `reports/metrics/p4_seg_step_timing.json`). Seeds are still set. Consequence: repeating a run will not give
  bit-identical weights. `cudnn.benchmark` stays False. (P3 kept determinism on.)
- Early stopping: highest val mean Dice of tumor images, tie → lower val loss (same rule shape as P3).
- Train Dice = mean hard per-image Dice over the augmented batch images that contain tumor. Val loss = batch loss averaged by
  batch size over all val images (not comparable between `dice_bce` and `bce`).
- Dice / IoU are NaN on no-tumor images; false area is NaN on tumor images; size tertiles: small ≤ c1 < medium ≤ c2 < large.
- Eval JSON already holds the cluster-bootstrap CIs (mean/median Dice and IoU, FP rate, false area, both weighted mIoU variants).
- Min area for the `pp_*` columns comes from `models/<run_id>/postprocess.json` (`{"min_area": N}`, to be written in P4.3), else the
  config value 0.
- `num_workers` 6, eval batch = train batch. `--run-id` refuses to reuse a run's outputs unless `--overwrite`, and never retrains a
  run that appears in the test-set log.

### Smoke runs (**smoke — not used for selection**)
Source: `reports/metrics/P4-SEG-001.json`, `P4-SEG-002.json` and their `_val_seg.json`.

| quantity | P4-SEG-001 (tumor-only) | P4-SEG-002 (+ empty masks) |
|---|---|---|
| train images: tumor / no-tumor | 2494 / 0 | 2494 / 642 |
| folds.csv fold-0 train: tumor / no-tumor | 2494 / 642 | 2494 / 642 |
| val images: tumor / no-tumor | 624 / 160 | 624 / 160 |
| steps per epoch | 155 | 196 |
| first epoch, s (of which val s) | 14.6 (2.8) | 18.0 (2.3) |
| steady s/epoch estimate (steady step × steps + val) | 13.0 | 16.3 |
| projected minutes, 60 epochs / 30 epochs | 13.0 / 6.5 | 16.3 / 8.1 |
| peak VRAM, GB | 1.21 | 1.21 |
| train loss / val loss (finite) | 0.7301 / 0.4713 | 0.7216 / 0.4594 |
| val mean Dice / mean IoU (tumor) | 0.6752 / 0.5569 | 0.6342 / 0.5067 |
| val no-tumor FP | 160/160 | 40/160 |
| eval Dice − training-time Dice (abs) | 0 | 0 |
| predictions parquet / masks npz | 0.08 MB / 0.31 MB | 0.08 MB / 0.31 MB |

The single smoke epoch is also the warm-up epoch, so these scores say nothing about the final model or about arm (a) vs (b).

### Checks
- Empty prediction on a tumor image = Dice 0; empty/empty left out of tumor means and counted as TN (tests in `tests/test_seg_metrics.py`).
- Both arms validate on the same 784 images (624 tumor, 160 no-tumor).
- Every row of every training-time loader has role `dev` (asserted in the script and in a test); excluded images absent.
- Red flag (L8): val mean Dice below 0.95 in both runs → none.
- Figure `reports/figures/p4_seg_aug_check.png` — caption: *four fold-0 training tumor images before and after the train
  augmentation; the orange mask outline follows the same tissue through flip, rotation, scale and intensity changes.*

### Problems and fixes
- **L9:** a second Claude Code process (VS Code extension) was open in the repo. It was terminated with Yahia's approval before the
  GPU timing and smoke runs; CPU-only steps (tests, brain-area check, figure) had run while it was idle.
- The first version of the timing script also switched `cudnn.benchmark` on in the "off" arm, which mixed two effects. Fixed and
  re-run before deciding; only the corrected result is saved.
- The run JSONs have `git_dirty: true` because the code was committed after the runs; `code_hash` ties them to the P4.1 commit.

## 2026-11-28 — P4.2 (before launch): full list of approved Sub-Director local choices
Recorded as given in the P4.2 prompt. This closes the P4.1 open question about G3, G5, G7, G9 and G10.

| ID | approved choice |
|---|---|
| G1 | loss = 0.5·DiceLoss (batch-aggregated) + 0.5·BCE |
| G2 | weight decay 1e-2 |
| G3 | three selection runs: tumor-only BCE, tumor-only Dice+BCE (= training-set arm a), + empty masks with the winning loss; all scored on the same fold-0 val (624 tumor Dice / 160 no-tumor FP) |
| G4 | min_area 0 during training/selection, tuned afterwards on the chosen model |
| G5 | the min-area FP constraint can never bind (a larger min-area only removes components), so the rule reduces to max val tumor Dice, ties → larger area; stated in the report |
| G6 | Downscale p 0.4 in all runs + resolution counterfactual inside the single internal-test `--final` pass (Director addition) |
| G7 | BRISC mIoU in both variants (per-image, pooled) + resolution caveat; original-resolution variant optional (P8) |
| G8 | size-tertile cut-points from fold-0 train masks |
| G9 | one `--final` per set; masks saved; all later metrics from saved files |
| G10 | if official − internal > 3 pp → P3 partner-location split, exploratory |
| G11 | brain area from the processed image (fallback used: non-zero pixels) |

## 2026-11-28 04:16 — P4.2: loss ablation, training-set comparison, replicate (fold 0, validation only)

**Done.** One background job (`btmri.train.seg_p42`, PID 24557, log `logs/p4_2.log`) trained P4-SEG-003..006 one after the other with
`configs/seg_base.yaml` (≤ 60 epochs, patience 8, seed 42, deterministic off), applied both pre-registered rules and wrote the three
comparison JSONs (run IDs P4-REP-001..003 inside them). No test set was read; no `--final`.

**Files.** `src/btmri/train/seg_p42.py` (driver), `src/btmri/eval/seg_p42_report.py` (rules, JSONs, generated tables),
`tests/test_seg_p42.py`; `reports/metrics/P4-SEG-00{3,4,5,6}{,_val_seg}.json`, `reports/predictions/P4-SEG-00{3,4,5,6}_val_seg{.parquet,_masks.npz}`,
`reports/metrics/p4_{loss_ablation,trainset_comparison,seg_replicate}.json`; `models/P4-SEG-00{3,4,5,6}/` (git-ignored).

**Decisions used.** D-013, D-012, D-008 (pixel level), D-010, D-018, D-017; CLAUDE.md L1–L9 (L9: only this session's `claude` process
before launch, GPU idle).

**Concepts.** A *loss ablation* changes only the training loss to see what it contributes. A *replicate* repeats a run unchanged to see how
much a result moves by itself.

### Results (generated by `btmri.eval.seg_p42_report`; JSON sources named under the tables)
Per-run values: the `runs` sections of `p4_loss_ablation.json` (003, 004), `p4_trainset_comparison.json` (003, 005) and
`p4_seg_replicate.json` (004, 006), all in `reports/metrics/`. Size tertile cut-points 693 / 1485 px.

| run | loss | train set | best/stop epoch | minutes | train Dice @ best | val mean Dice [CI] | median Dice (IQR) | val mean IoU | median IoU (IQR) | FP k/160 | false area px (% brain), all / FP only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P4-SEG-003 | bce | tumor-only | 36/44 | 9.8 | 0.9088 | 0.8571 [0.8339, 0.8783] | 0.9176 (0.1086) | 0.7814 | 0.8477 (0.1806) | 97/160 | 631.5 (1.487%) / 1042 (2.45%) |
| P4-SEG-004 | dice_bce | tumor-only | 11/19 | 4.5 | 0.8271 | 0.8196 [0.7928, 0.8451] | 0.9056 (0.1337) | 0.7406 | 0.8274 (0.2151) | 135/160 | 1488.1 (3.729%) / 1764 (4.42%) |
| P4-SEG-005 | bce | tumor + empty masks | 36/44 | 11.6 | 0.9030 | 0.8571 [0.8366, 0.8775] | 0.9160 (0.1053) | 0.7779 | 0.8450 (0.1743) | 3/160 | 2.4 (0.005%) / 128 (0.29%) |
| P4-SEG-006 | dice_bce | tumor-only | 11/19 | 4.3 | 0.8271 | 0.8196 [0.7928, 0.8451] | 0.9056 (0.1337) | 0.7406 | 0.8274 (0.2151) | 135/160 | 1488.1 (3.729%) / 1764 (4.42%) |

Mean Dice / mean IoU of tumor images per group (n):

| group | P4-SEG-003 | P4-SEG-004 | P4-SEG-005 | P4-SEG-006 |
|---|---|---|---|---|
| gl (n=184) | 0.7580 / 0.6687 | 0.6834 / 0.5964 | 0.7578 / 0.6594 | 0.6834 / 0.5964 |
| me (n=209) | 0.9314 / 0.8811 | 0.9206 / 0.8644 | 0.9336 / 0.8818 | 0.9206 / 0.8644 |
| pi (n=231) | 0.8688 / 0.7809 | 0.8368 / 0.7435 | 0.8671 / 0.7783 | 0.8368 / 0.7435 |
| ax (n=180) | 0.8255 / 0.7555 | 0.7814 / 0.7077 | 0.8346 / 0.7594 | 0.7814 / 0.7077 |
| co (n=210) | 0.8643 / 0.7831 | 0.8347 / 0.7523 | 0.8713 / 0.7882 | 0.8347 / 0.7523 |
| sa (n=234) | 0.8749 / 0.7998 | 0.8355 / 0.7555 | 0.8617 / 0.7829 | 0.8355 / 0.7555 |
| small (n=201) | 0.8242 / 0.7368 | 0.7623 / 0.6682 | 0.8207 / 0.7291 | 0.7623 / 0.6682 |
| medium (n=228) | 0.8672 / 0.7948 | 0.8358 / 0.7604 | 0.8640 / 0.7854 | 0.8358 / 0.7604 |
| large (n=195) | 0.8791 / 0.8117 | 0.8598 / 0.7922 | 0.8866 / 0.8195 | 0.8598 / 0.7922 |

- `reports/metrics/p4_loss_ablation.json` — difference_bce_minus_dice_bce: +0.0375; paired 95% CI [+0.0251, +0.0508]; unpaired CI [+0.0018, +0.0726] → outcome **bce**.
- `reports/metrics/p4_trainset_comparison.json` — difference_arm_a_minus_include_empty: -0.0000; paired 95% CI [-0.0080, +0.0072]; unpaired CI [-0.0325, +0.0295] → outcome **include_empty**.
- `reports/metrics/p4_seg_replicate.json` — |Δ mean Dice| 0.0000, |Δ FP count| 0, per-image Dice Pearson r 1.0000, per-image mean |Δ| 0.0000.
- Selected P4 model: **P4-SEG-005** (val mean Dice 0.8571, FP rate at min_area 0 0.0187).


### Rule outcomes
- **Loss rule** (keep Dice+BCE unless BCE − Dice+BCE > 0.010): the difference is +0.0375 (`p4_loss_ablation.json`) → **L\* = bce**.
- **Training-set rule** (D-013; choose empty masks unless arm a − (b) > 0.010): arm a = P4-SEG-003; the difference is −0.00005
  (`p4_trainset_comparison.json` → `difference_arm_a_minus_include_empty.point`) → **include_empty**.
- **Selected P4 model: P4-SEG-005** (BCE, tumor + empty masks). Val no-tumor FP at min_area 0: 3/160, against 97/160 for arm a
  (`p4_trainset_comparison.json` → `val_no_tumor_fp`). The > 20% flag does not fire.
- D-013 "revisit if val mean Dice < 0.75": not triggered. L8 (val mean Dice ≥ 0.95): no run → none.

### How to read these results
- **BCE beat Dice+BCE, which is the opposite of what D-013 expected.** Under this recipe the Dice+BCE run stopped at epoch 19 (best 11) and
  the BCE run at epoch 44 (best 36), so part of the +0.0375 comes from where patience 8 stopped each run. Post-hoc observation, not a
  rule: at epoch 11 itself val Dice was 0.8349 (BCE, `P4-SEG-003.json` → history) vs 0.8196 (Dice+BCE, `P4-SEG-004.json` → history),
  still more than 0.010 apart. The claim supported here is "in this recipe, with this seed and this stopping rule, adding the Dice term
  did not help", not "Dice loss is worse in general".
- **P4-SEG-003 and 005 have almost the same mean Dice, best epoch and stop epoch.** They are different models (different steps per epoch,
  155 vs 196, and different per-class values and FP counts); the near-tie is in the mean only.
- **Replicate:** P4-SEG-006 reproduced 004 exactly (|Δ mean Dice| 0, |Δ FP| 0, `p4_seg_replicate.json`); a direct check also found equal
  histories, weight tensors and val masks. So GPU nondeterminism added no measurable noise here (one pair, not a guarantee). It says
  **nothing about seed-to-seed variation**, which was not measured; the bootstrap CIs describe sampling of val patients, not that.
- **Correction to the P4.1 entry:** it said that with deterministic algorithms off, repeating a run would not give bit-identical weights.
  This replicate did give identical weight tensors.

### Builder local choices
- Rule comparison uses a 1e-9 tolerance, so that a difference of exactly 0.010 does not switch because of floating-point rounding
  (0.80 − 0.79 = 0.010000000000000009).
- "Paired difference CI": `cluster_bootstrap_difference` draws its two sides independently (it was written for disjoint sets), so its
  interval is not paired. Both are saved: `paired_ci95` (whole split groups resampled once, per-image differences) and
  `unpaired_ci95_cluster_bootstrap_difference`. The rules use point estimates, so neither affects an outcome.
- Each training run is a separate process with the ordinary `btmri.train.segment` CLI; only `loss.name`, `train.include_empty` and `label`
  are overridden. Minutes in the table are process wall-clock (start-up, training, val evaluation), saved in each JSON.

### Problems
None: no crash, no non-finite value in any history, all four runs scored the same 784 val images, runs did not overlap in time
(`checks` in the three JSONs). The run JSONs have `git_dirty: true` (code committed after the runs, as in P4.1); their `code_hash`
matches the committed code.

## 2026-11-28 05:28 — P4.3: min-area post-processing, epoch curves, train–val gap, seed variance (fold 0, validation only)

**Done.** (1) Train-set inference without augmentation for P4-SEG-003/004/005 (`btmri.eval.seg_gap`). (2) Six seed repeats
P4-SEG-007…012 in one background job (`btmri.train.seg_p43`, log `logs/p4_3_seeds.log`). (3) Min-area sweep for P4-SEG-005
(`btmri.eval.seg_postprocess`, CPU, saved val masks). (4–6) Epoch curves, gap figure, seed summary (`btmri.eval.seg_p43_report`).
No test set was read; no `--final`.

**Files.** The four modules above, `tests/test_seg_p43.py`; `reports/metrics/p4_{postprocess,train_val_gap,epoch_curves,seed_variance}.json`,
`P4-SEG-007…012{,_val_seg}.json`; `reports/predictions/P4-SEG-007…012_val_seg{.parquet,_masks.npz}`;
`models/P4-SEG-005/postprocess.json` and `models/P4-SEG-007…012/` (git-ignored).

**Decisions used.** D-013, D-012, D-017, D-018; CLAUDE.md L1–L9 (only this session's `claude` process before launch, GPU idle,
GPU jobs one at a time).

**Concepts.** *Post-processing* edits the predicted mask after the network, here by deleting connected blobs smaller than
`min_area`. The *train–val gap* is how much better the model does on images it learned from than on unseen ones. *Seed variance*
is how much a result moves when only the random seed (weight initialisation of the new layers, batch order, augmentation draws)
changes.

### Min-area for P4-SEG-005 (`reports/metrics/p4_postprocess.json`)
Rule: choose the min_area in 0..50 px that maximizes val mean Dice over tumor images; values equal at the 4th decimal tie and the larger min_area wins; the no-tumor FP rate must not rise (non-increasing in min_area by construction, verified).

**Chosen: min_area = 42 px** (tied at the 4th decimal: [41, 42]; not at the edge of the range).

| quantity | min_area 0 | min_area 42 |
|---|---|---|
| val mean Dice (tumor, n=624) | 0.8571 | 0.8575 |
| val mean IoU | 0.7779 | 0.7787 |
| tumor images with an empty prediction | 3 | 4 |
| no-tumor FP | 3/160 | 1/160 |
| mean false area, px, all no-tumor images (% brain) | 2.41 (0.0055%) | 2.17 (0.0050%) |

Selected rows of the sweep (all 51 values are in the JSON):

| min_area | val mean Dice | tumor images made empty | FP | false area px |
|---|---|---|---|---|
| 0 | 0.857129 | 0 | 3/160 | 2.41 |
| 10 | 0.857163 | 0 | 3/160 | 2.41 |
| 13 | 0.857232 | 0 | 2/160 | 2.33 |
| 20 | 0.857345 | 0 | 2/160 | 2.33 |
| 21 | 0.857388 | 0 | 2/160 | 2.33 |
| 22 | 0.857297 | 1 | 2/160 | 2.33 |
| 27 | 0.857278 | 1 | 1/160 | 2.17 |
| 30 | 0.857252 | 1 | 1/160 | 2.17 |
| 40 | 0.857424 | 1 | 1/160 | 2.17 |
| 41 | 0.857474 | 1 | 1/160 | 2.17 |
| 42 | 0.857474 | 1 | 1/160 | 2.17 |
| 43 | 0.857124 | 1 | 1/160 | 2.17 |
| 50 | 0.857133 | 1 | 1/160 | 2.17 |

- The FP count is non-increasing in min_area (checked, `fp_non_increasing_verified`), so the D-013 side condition cannot bind (G5).
- **The Dice effect is negligible:** +0.000345 at the chosen value; the whole sweep spans
  0.000350. The choice of 42 over any other value is therefore not a stable finding; it is what the
  pre-registered rule returns. The visible effect is on the FP count (3 → 1), and that rests on 2 images.
- **Cost to state:** one tumor image loses its whole prediction (`brisc2025_train_00107_gl_ax_t1.jpg`, gl, tumor 650 px,
  prediction 37 px, Dice 0.1077). A correct prediction smaller than 42 px would also
  be deleted; the smallest val tumor mask has 6 px and 1 val tumor mask(s) are below the threshold.
- The value is fitted on these val images, so the val Dice at 42 is slightly optimistic.

Figure `reports/figures/p4_postprocess_sweep.png` — caption: *val mean tumor Dice and no-tumor false-positive rate of P4-SEG-005
against the minimum component area; the chosen value (42 px) is marked. The Dice axis is very narrow.*

### Epoch curves and the Dice+BCE early stop
Figure `reports/figures/p4_learning_curve_epochs.png` — caption: *loss (own scale per panel) and mean tumor Dice per epoch for
P4-SEG-003, 004 and 005, with best and stop epochs; train values are averages over augmented batches during the epoch, val values are
measured after it. For the tumor-only runs the val loss includes the no-tumor images they never trained on.*

Val Dice at equal epochs (histories in `P4-SEG-003.json`, `P4-SEG-004.json`; collected in `p4_epoch_curves.json`):

| epoch | 003 (BCE) | 004 (Dice+BCE) | BCE − Dice+BCE |
|---|---|---|---|
| 5 | 0.8085 | 0.7797 | +0.0288 |
| 10 | 0.8175 | 0.8004 | +0.0171 |
| 11 | 0.8349 | 0.8196 | +0.0153 |
| 15 | 0.8101 | 0.7597 | +0.0503 |
| 19 | 0.8201 | 0.7941 | +0.0260 |

004 val Dice, epochs 11–19: 11: 0.8196, 12: 0.8114, 13: 0.8109, 14: 0.7975, 15: 0.7597, 16: 0.8165, 17: 0.8059, 18: 0.8172, 19: 0.7941.

**Was it still trending up when it stopped? No clear upward trend in val Dice.** No epoch after 11 beat its
0.8196 (highest later value 0.8172). Least-squares slope per epoch:
-0.00126 over epochs 11–19, -0.00009 over
12–19. The later half of the epochs after the best averaged more than the earlier half
(0.8084 vs 0.7949), but the earlier half holds the dip at epoch 15.
The model was still improving on the training data: train Dice rose 0.8271 → 0.8403, train loss fell
0.0856 → 0.0763, and the learning rate was still 79% of its peak.
What a longer run would have reached cannot be read from this history. Descriptive only.

### Train–val gap (`reports/metrics/p4_train_val_gap.json`; best checkpoints, no augmentation, threshold 0.5, min_area 0)
| run | train Dice | val Dice | gap | gap gl / me / pi | train FP | val FP |
|---|---|---|---|---|---|---|
| P4-SEG-003 | 0.9248 | 0.8571 | +0.0677 | +0.1524 / +0.0181 / +0.0451 | 347/642 (unseen) | 97/160 |
| P4-SEG-004 | 0.8465 | 0.8196 | +0.0268 | +0.0657 / -0.0072 / +0.0265 | 537/642 (unseen) | 135/160 |
| P4-SEG-005 | 0.9163 | 0.8571 | +0.0592 | +0.1355 / +0.0112 / +0.0418 | 1/642 (seen) | 3/160 |

- Gap = train − val. P4-SEG-005 has a moderate gap in tumor Dice; most of it is glioma, the hardest class.
- 004 has the smallest gap but also the lowest train and val Dice: it stopped earlier and fits less, it does not generalise better.
- For 003/004 the 642 train no-tumor images are unseen, so their two FP figures are two samples of unseen images.
  For 005 they were trained on (label in the JSON), so its train FP is not evidence about new healthy brains; use the val figure.
- Check: re-predicting val through this code path gave the saved val mean Dice and FP counts for all three runs.

Figure `reports/figures/p4_train_val_gap.png` — caption: *mean tumor Dice on train (no augmentation) and val images for
P4-SEG-003/004/005 with the gap, and the false-positive rate of P4-SEG-005 on seen (train) and unseen (val) no-tumor images.*

### Seed variance (`reports/metrics/p4_seed_variance.json`) — reported only
Cells: val mean Dice, no-tumor FP, best/stop epoch (run number). min_area 0.

| config | seed 42 | seed 0 | seed 1 | mean ± std (ddof 1) |
|---|---|---|---|---|
| BCE, tumor-only | 0.8571, FP 97/160, ep 36/44 (003) | 0.8421, FP 125/160, ep 16/24 (007) | 0.8595, FP 103/160, ep 51/59 (008) | Dice 0.8529 ± 0.0094; FP 108.3 ± 14.7 |
| Dice+BCE, tumor-only | 0.8196, FP 135/160, ep 11/19 (004) | 0.8428, FP 60/160, ep 19/27 (009) | 0.8375, FP 85/160, ep 16/24 (010) | Dice 0.8333 ± 0.0121; FP 93.3 ± 38.2 |
| BCE, + empty masks | 0.8571, FP 3/160, ep 36/44 (005) | 0.8279, FP 5/160, ep 10/18 (011) | 0.8544, FP 2/160, ep 56/60 (012) | Dice 0.8465 ± 0.0162; FP 3.3 ± 1.5 |

| comparison | seed 42 | seed 0 | seed 1 | mean ± std | same outcome at every seed |
|---|---|---|---|---|---|
| bce_minus_dice_bce | +0.0375 → bce | -0.0006 → dice_bce | +0.0220 → bce | +0.0196 ± 0.0192 | NO |
| arm_a_minus_include_empty | -0.0000 → include_empty | +0.0143 → tumor_only | +0.0051 → include_empty | +0.0065 ± 0.0073 | NO |

Dice+BCE seed runs, best/stop epoch: P4-SEG-009 19/27,
P4-SEG-010 16/24 (004: 11/19).

- **Selection is unchanged: P4-SEG-005 (seed 42), as pre-registered.** Nothing below re-decides a rule.
- **Neither rule outcome is the same at every seed.** Loss rule: dice_bce at seed 0 (difference
  -0.0006), bce at seeds 42 and 1. Training-set rule: tumor_only at seed 0
  (+0.0143), include_empty at seeds 42 and 1.
- Seed-to-seed std of val mean Dice is 0.0094 to 0.0162 (n = 3 each, a rough estimate), i.e. about the size of
  the 0.010 rule margin or larger. One run per arm cannot resolve differences of this size.
- **Consequence for P4.2:** the +0.0375 BCE advantage is the largest of the three seeds, and seed 42 was the weakest Dice+BCE
  run. "BCE beats Dice+BCE" is not supported as a general statement; the supported one is "no consistent tumor-Dice advantage for
  either loss in three seeds, mean difference +0.0196 ± 0.0192".
- **What is consistent:** with empty masks the val no-tumor FP count is far lower at every seed than BCE tumor-only (table above).
  Mean tumor Dice of the empty-mask runs is 0.0065 ± 0.0073 below the BCE tumor-only runs.
- Post-hoc observation, not a rule: best epochs range widely (10 to 56), and within each config the seed with the earliest best
  epoch has the lowest val Dice. This suggests patience 8 on a noisy val curve contributes to the spread; not tested.
  P4-SEG-012 reached the 60-epoch cap (best 56), so it did not stop by patience.
- The final model is the seed-42 run, which is also the highest of its three seeds: its val Dice is likely optimistic as an
  estimate of the recipe.
- The P4-SEG-007…012 intervals in `03_EXPERIMENTS.md` use the run's own seed for the bootstrap (point estimates unaffected).

### Builder local choices
- Train-set gap includes IoU and per-class Dice besides the requested numbers; the val side is re-predicted as a check.
- One extra JSON, `p4_epoch_curves.json`, so that the early-stop slopes and means are code-produced (not named in the task).
- "Trending up" is described with least-squares slopes and half-window means; no threshold was set.
- Seed std = sample std (ddof 1). The training-set comparison at each seed is BCE tumor-only minus BCE + empty masks, because
  the empty-mask arm was only trained with BCE; at seed 0, where the loss rule would have kept Dice+BCE, it is conditional on BCE.
- JSON IDs P4-REP-004…007. `postprocess.json` also lists the image emptied by the filter and the smallest val tumor area.

### Checks
- min_area chosen from fold-0 val only; the loader refuses a prediction set that is not exactly the fold-0 val images; the
  recomputed per-image numbers at min_area 0 equal the saved ones.
- Seed runs: resolved config differs from the original only in `seed` and `run_id` (checked before launch and after each run);
  same data manifest hash; all histories finite.
- L8: no val mean Dice at or above 0.95 → none. Test set touched: no.

### Problems and fixes
- The gap figure's right-hand title was clipped. Fixed before the first seed run wrote its JSON; the affected CPU outputs were
  rebuilt, and the gap inference was re-run after the seed job so that all P4.3 JSONs carry the same `code_hash`.
- `git_dirty: true` in the run JSONs (code staged, committed after the runs, as in P4.1/P4.2).

## 2026-11-28 05:55 — P4.4: final evaluation of P4-SEG-005 on the four test sets (`--final`, once per set)

**Done.** Pre-flight on dev, then one `--final` run per set in the order internal-test (with the G6 counterfactual inside the same call), official, clean-t1, clean-t2; summaries, BRISC comparison, red-flag checks and figures from the saved files only. Nothing was chosen or changed after test access.

**Files.** `src/btmri/eval/{seg_final,seg_final_figures,seg_preflight}.py` (new), `src/btmri/eval/seg_runner.py` (records `postprocess_sha256`), `tests/test_seg_final.py`; outputs `reports/metrics/{P4-SEG-005_<set>_seg,p4_seg_eval_<set>,p4_brisc_comparison,p4_seg_metrics,p4_preflight}.json`, `p4_seg_headline_table.md`, `reports/predictions/P4-SEG-005_<set>_seg{.parquet,_masks.npz}` (+ `val_rehearsal`), `reports/figures/p4_{qualitative,dice_by_class_plane,notumor_fp}.png`.

**Decisions used.** D-012, D-013, D-017, D-018 (A9, A14, A16), D-019; CLAUDE.md L1–L9.

**Concepts.** A *cluster-bootstrap interval* redraws whole groups of related images to show how much a number could move. *Weighted mIoU* is the mean overlap per tumor class, averaged by how many images each class has. A *counterfactual* here is the same image degraded to a lower resolution, to see whether the mask changes.

### Model (frozen)
P4-SEG-005, sigmoid threshold 0.5, min_area 42. sha256 `best.pt` `f6718e77f54e6b241b9b5756a8752b41e7073be69c3e3f482557aa7f5cc6dde9`; `postprocess.json` `61e76284468a97f55b3af9d4b964296ef169a3b77d9489eee01597b082fb8890` (recorded in every output JSON; `p4_preflight.json`).

### Pre-flight (`reports/metrics/p4_preflight.json`, 2026-11-28T05:52:35+02:00, git 0b3ef37, dirty False; dev data and list files only)
- Rehearsal of the `--final` code path on val reproduced `p4_postprocess.json` exactly: min_area 42 mean Dice 0.857474, FP 1/160; min_area 0 mean Dice 0.857129, FP 3/160.
- Test list counts (tumor / no-tumor) matched the expected ones: internal_test 779 / 200, official 860 / 140, clean_t1 290 / 134, clean_t2 189 / 105. Every file a run needs was present (existence only).

| dev tumor masks | n | smallest (px) | < 13 px | < 27 px | < 42 px |
|---|---|---|---|---|---|
| fold0_train | 2494 | 52 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| fold0_val | 624 | 6 | 1 (0.16%) | 1 (0.16%) | 1 (0.16%) |

(also in `p4_seg_metrics.json` → dev_small_mask_share). The filter can delete a correct mask only for tumors this small; on dev that is one val image.

### The `--final` runs (test-set log in `03_EXPERIMENTS.md`: one row per set, no re-run)
| set | finished (Cairo) | git | dirty | n (tumor / no-tumor) | run JSON |
|---|---|---|---|---|---|
| internal_test | 2026-11-28T05:54:01+02:00 | 0b3ef37 | False | 979 (779 / 200) | `reports/metrics/P4-SEG-005_internal_test_seg.json` |
| official | 2026-11-28T05:54:24+02:00 | 0b3ef37 | False | 1000 (860 / 140) | `reports/metrics/P4-SEG-005_official_seg.json` |
| clean_t1 | 2026-11-28T05:54:43+02:00 | 0b3ef37 | False | 424 (290 / 134) | `reports/metrics/P4-SEG-005_clean_t1_seg.json` |
| clean_t2 | 2026-11-28T05:55:00+02:00 | 0b3ef37 | False | 294 (189 / 105) | `reports/metrics/P4-SEG-005_clean_t2_seg.json` |

### Headline (generated table: `reports/metrics/p4_seg_headline_table.md`)
| set | row | n tumor / no-tumor | mean Dice | median Dice | mean IoU | FP k/n | FP rate | weighted mIoU per-image | weighted mIoU pooled |
|---|---|---|---|---|---|---|---|---|---|
| internal_test | primary (min_area 42) | 779 / 200 | 0.8611 [0.8427, 0.8757] | 0.9179 [0.9097, 0.9264] | 0.7835 [0.7634, 0.7997] | 2/200 | 0.0100 [0.0000, 0.0255] | 78.35 [76.34, 79.97] | 79.05 [76.81, 80.95] |
| internal_test | min_area_0 (min_area 0) | 779 / 200 | 0.8605 [0.8421, 0.8750] | 0.9177 [0.9087, 0.9242] | 0.7825 [0.7626, 0.7987] | 2/200 | 0.0100 [0.0000, 0.0255] | 78.25 [76.26, 79.87] | 78.99 [76.75, 80.89] |
| official — paper-comparable, leakage-affected: 56.6% near-duplicates | primary (min_area 42) | 860 / 140 | 0.8534 [0.8394, 0.8659] | 0.9249 [0.9185, 0.9306] | 0.7798 [0.7645, 0.7942] | 1/140 | 0.0071 [0.0000, 0.0226] | 77.98 [76.45, 79.42] | 78.94 [76.97, 80.84] |
| official — paper-comparable, leakage-affected: 56.6% near-duplicates | min_area_0 (min_area 0) | 860 / 140 | 0.8530 [0.8391, 0.8654] | 0.9240 [0.9177, 0.9295] | 0.7790 [0.7638, 0.7934] | 1/140 | 0.0071 [0.0000, 0.0226] | 77.90 [76.38, 79.34] | 78.87 [76.89, 80.76] |
| clean_t1 | primary (min_area 42) | 290 / 134 | 0.7596 [0.7281, 0.7913] | 0.8683 [0.8429, 0.8865] | 0.6690 [0.6361, 0.7017] | 0/134 | 0.0000 [0.0000, 0.0000] | 66.90 [63.61, 70.17] | 68.13 [63.97, 72.37] |
| clean_t1 | min_area_0 (min_area 0) | 290 / 134 | 0.7594 [0.7278, 0.7911] | 0.8669 [0.8416, 0.8865] | 0.6683 [0.6354, 0.7008] | 0/134 | 0.0000 [0.0000, 0.0000] | 66.83 [63.54, 70.08] | 68.06 [63.87, 72.33] |
| clean_t2 | primary (min_area 42) | 189 / 105 | 0.7436 [0.7001, 0.7854] | 0.8536 [0.8301, 0.8779] | 0.6514 [0.6100, 0.6942] | 0/105 | 0.0000 [0.0000, 0.0000] | 65.14 [61.00, 69.42] | 66.81 [61.25, 72.03] |
| clean_t2 | min_area_0 (min_area 0) | 189 / 105 | 0.7430 [0.6994, 0.7850] | 0.8499 [0.8292, 0.8779] | 0.6504 [0.6090, 0.6928] | 0/105 | 0.0000 [0.0000, 0.0000] | 65.04 [60.90, 69.28] | 66.73 [61.19, 71.95] |

### Tumor images, primary row (min_area 42) — `p4_seg_eval_<set>.json` → rows.primary
Cells: mean Dice [95% CI] (n).

| group | internal_test | official | clean_t1 | clean_t2 |
|---|---|---|---|---|
| gl | 0.7708 [0.7201, 0.8112] (229) | 0.7386 [0.7011, 0.7727] (254) | 0.7058 [0.6611, 0.7499] (185) | 0.7049 [0.6515, 0.7529] (146) |
| me | 0.9197 [0.9020, 0.9347] (261) | 0.9355 [0.9253, 0.9430] (306) | 0.8871 [0.8381, 0.9281] (25) | 0.8805 [0.8315, 0.9245] (23) |
| pi | 0.8797 [0.8643, 0.8936] (289) | 0.8669 [0.8519, 0.8800] (300) | 0.8443 [0.8043, 0.8789] (80) | 0.8685 [0.8428, 0.8934] (20) |
| ax | 0.8361 [0.7883, 0.8723] (248) | 0.8406 [0.8120, 0.8679] (346) | 0.7139 [0.6431, 0.7712] (110) | 0.5903 [0.4468, 0.7124] (36) |
| co | 0.8647 [0.8416, 0.8855] (288) | 0.8539 [0.8300, 0.8767] (257) | 0.7675 [0.7137, 0.8164] (81) | 0.7485 [0.6815, 0.8068] (59) |
| sa | 0.8823 [0.8633, 0.8994] (243) | 0.8701 [0.8486, 0.8904] (257) | 0.8041 [0.7539, 0.8448] (99) | 0.7992 [0.7471, 0.8397] (94) |
| small | 0.8342 [0.8019, 0.8624] (266) | 0.8062 [0.7798, 0.8303] (305) | 0.7057 [0.6472, 0.7613] (113) | 0.6575 [0.5633, 0.7407] (63) |
| medium | 0.8572 [0.8272, 0.8799] (259) | 0.8728 [0.8522, 0.8923] (252) | 0.8020 [0.7530, 0.8479] (83) | 0.7822 [0.7184, 0.8334] (53) |
| large | 0.8932 [0.8751, 0.9094] (254) | 0.8847 [0.8632, 0.9047] (303) | 0.7871 [0.7340, 0.8349] (94) | 0.7899 [0.7327, 0.8450] (73) |

| quantity | internal_test | official | clean_t1 | clean_t2 |
|---|---|---|---|---|
| Dice IQR | 0.8425–0.9524 | 0.8428–0.9546 | 0.7077–0.9310 | 0.6892–0.9249 |
| IoU median (IQR) | 0.8483 (0.7278–0.9091) | 0.8604 (0.7284–0.9131) | 0.7673 (0.5476–0.8709) | 0.7446 (0.5258–0.8602) |
| empty predictions on tumor images, min_area 42 | 5 | 8 | 7 | 4 |
| no-tumor FP k/n, min_area 42 | 2/200 | 1/140 | 0/134 | 0/105 |
| empty predictions on tumor images, min_area 0 | 2 | 3 | 3 | 2 |
| no-tumor FP k/n, min_area 0 | 2/200 | 1/140 | 0/134 | 0/105 |
| mean false area, all no-tumor images, px (% brain) | 4.00 (0.0075%) | 2.16 (0.0045%) | 0.00 (0.0000%) | 0.00 (0.0000%) |
| mean false area, FP images only, px (% brain) | 400.5 (0.751%) | 303.0 (0.634%) | — (no FP) | — (no FP) |
| distance to annotation ceiling (ceiling − mean Dice) | 0.1173 | 0.1250 | 0.2187 | 0.2348 |

**Official, images listed in `exclusions.csv`** (inside the as-released row; paper-comparable, leakage-affected: 56.6% near-duplicates): 10 images (5 tumor, 5 no-tumor); mean Dice on the tumor ones 0.8858; false masks on the no-tumor ones 1. By reason: label_conflict: n 2; non_mri_ct: n 8. The one official false positive is among these excluded no-tumor images.

**How to read it**
- Glioma is the hardest class on every set. The internal-test mean is below the median: a tail of failures pulls the mean down.
- Official − internal mean Dice = -0.0077 [-0.0290, +0.0146] (`p4_seg_metrics.json` → gap_official_minus_internal). Not above 0.03 and not positive, so **the partner-location split was not triggered and was not run**.
- **Clean-t1 and clean-t2 are far lower than both internal-test and official.** Two things are visible and neither is tested as a cause: their class mix leans to glioma (class counts in the table above), and per-class Dice is also mostly lower (the exception: clean-t2 pituitary, n = 20, is close to internal-test and official). The internal-test has no tier-1 near-duplicate in training (leakage check below) and still scores far above the clean sets, so removing leakage alone does not explain the drop. These rows are sensitivity analyses and are reported as they are.
- On every test set the FP count is the same at min_area 42 and 0: **the filter chosen on val gave no false-positive benefit on test**, and it emptied some additional tumor predictions (rows above). Mean Dice differs by less than 0.001. min_area stays 42 (pre-registered; Director answer).
- Where a count is 0 (no-tumor FP on the clean sets, "became empty" in the counterfactual) the bootstrap interval is [0, 0]: this is a limit of the method, not proof that the true rate is zero.
- The model is the seed-42 run, the highest of its three seeds on val (P4.3): the recipe's typical result may be somewhat lower. Patience 8 on a noisy val curve is a stated limitation.

### BRISC comparison — `reports/metrics/p4_brisc_comparison.json` (weighted mIoU, x100, primary row)
| set | per-image [95% CI] | pooled-pixel [95% CI] | weights gl / me / pi |
|---|---|---|---|
| internal-test (headline) | 78.35 [76.34, 79.97] | 79.05 [76.81, 80.95] | 229 / 261 / 289 |
| official (paper-comparable, leakage-affected: 56.6% near-duplicates) | 77.98 [76.45, 79.42] | 78.94 [76.97, 80.84] | 254 / 306 / 300 |
| clean-t1 | 66.90 [63.61, 70.17] | 68.13 [63.97, 72.37] | 185 / 25 / 80 |
| clean-t2 | 65.14 [61.00, 69.42] | 66.81 [61.25, 72.03] | 146 / 23 / 20 |
| BRISC U-Net, official test (literature) | 75.7 (variant not stated) | | |

Official minus BRISC: +2.28 (per-image), +3.24 (pooled). **This is not a claim of beating BRISC.** Caveats (in the JSON): BRISC does not say whether its IoU is per image or pooled over pixels; both are given and neither is claimed to be the matching variant; our IoU is computed on 256x256 brain crops, not on the paper's image resolution; architecture and training differ (ResNet34 encoder, fold-0 model trained on part of the training set, tumor + empty masks, BCE); the official test is leakage-affected (near-duplicates of training images). On the clean sets our numbers are below 75.7; BRISC reports no clean-set number.

### G6 resolution counterfactual — `p4_seg_eval_internal_test.json` → counterfactual
A1 (downscale to 344 px, back to 256); 779 internal-test tumor images, 48 unchanged (identity), 731 used. Primary row (min_area 42):

| group | n | became empty | area change, px | area change, % | ΔDice |
|---|---|---|---|---|---|
| overall | 731 | 0 (share 0.0000 [0.0000, 0.0000]) | 3.61 [1.11, 6.34] | 0.29 [0.09, 0.50] | -0.0004 [-0.0016, +0.0009] |
| gl | 222 | 0 (share 0.0000 [0.0000, 0.0000]) | 8.94 [2.15, 15.92] | 0.57 [0.14, 1.04] | +0.0002 [-0.0026, +0.0034] |
| me | 223 | 0 (share 0.0000 [0.0000, 0.0000]) | 2.16 [0.21, 4.66] | 0.13 [0.01, 0.28] | -0.0002 [-0.0010, +0.0005] |
| pi | 286 | 0 (share 0.0000 [0.0000, 0.0000]) | 0.60 [-2.14, 3.96] | 0.08 [-0.28, 0.57] | -0.0010 [-0.0031, +0.0006] |

min_area 0: became empty 1 of 731, ΔDice -0.0004 [-0.0016, +0.0009]. Reading: degrading tumor images to the no-tumor source's resolution leaves the masks almost unchanged. It says nothing about other source cues, and it does not test no-tumor images.

### Red flags (L8, A16)
- Mean Dice ≥ 0.95: on no set → no.
- Derived image-level accuracy ("non-empty mask = tumor") ≥ 0.99 → **yes**; hence the LEAKAGE CHECK below.

| set | accuracy, min_area 42 | accuracy, min_area 0 |
|---|---|---|
| internal_test | 0.9928 | 0.9959 |
| official | 0.9910 | 0.9960 |
| clean_t1 | 0.9835 | 0.9929 |
| clean_t2 | 0.9864 | 0.9932 |

**LEAKAGE CHECK.** What overlap exists with the 3,136 images the model was trained on (`p4_seg_eval_<set>.json` → leakage_check; metadata only):

| set | n | same file name | byte-identical (sha256) | same `split_group` | tier-1 near-duplicate (NCC ≥ 0.98) | same `split_group_all` |
|---|---|---|---|---|---|---|
| internal_test | 979 | 0 | 0 | 0 | 0 | 26 |
| official | 1000 | 0 | 5 | 0 | 372 | 467 |
| clean_t1 | 424 | 0 | 0 | 0 | 0 | 91 |
| clean_t2 | 294 | 0 | 0 | 0 | 0 | 0 |

The internal-test shares no file, byte-identical copy, split group or tier-1 near-duplicate with training. 26 internal-test images do share a `split_group_all` group (the stricter graph over all 6,000 images) with a training image: D-018 isolates by `split_group`, so the split is as defined, but this residual relatedness is stated. The official test is leakage-affected as known (372 images with a near-duplicate in training; the byte-identical copies are among the official/train twins P1 already recorded in `p1_duplicates_exact.json`). **Source confound:** all no-tumor images come from a different source than the tumor images, and the U-Net was trained on no-tumor images of that source with empty masks. The very low false-positive rate, and so the high derived accuracy, may partly reflect recognising the source rather than the absence of a tumor; no data here can separate the two. The counterfactual shows only that resolution alone does not make tumor masks vanish.

### Figures
- `reports/figures/p4_qualitative.png` — caption: *internal-test: the best, median and worst Dice image of each tumor class (chosen by rank, ties by file name), with ground-truth and predicted outlines; file names start with `train_` because the internal-test is carved from the official train set.*
- `reports/figures/p4_dice_by_class_plane.png` — caption: *per-image Dice on internal-test tumor images by class and plane (box = quartiles, line = median, dots = images), n per cell.*
- `reports/figures/p4_notumor_fp.png` — caption: *share of no-tumor images with a predicted mask on the four sets, with cluster-bootstrap intervals (degenerate at zero events), at min_area 42 and 0; right: the internal-test false masks.*

### Builder local choices
- Report run IDs P4-REP-008…014. The run JSON is `P4-SEG-005_<set>_seg.json`; `p4_seg_eval_<set>.json` is built from it and the saved predictions, and stops if any aggregate differs.
- "Became empty" = non-empty on the original and empty on the counterfactual; area change % = change of the summed area (the median per-image % is also in the JSON).
- L8 was applied to the image-level decision derived from the mask, in either row, on any set.
- Partner-location split: rule read as "run and report when the gap is positive"; the gap is negative.
- Qualitative picks by primary Dice; median = lower middle image; up to 4 false-positive examples, largest first.

### Problems and fixes (all before test access)
- The first pre-flight stopped in its report rehearsal: the rehearsal used 50 bootstrap resamples and compared the intervals with the run's 1,000. Fixed to 1,000 and the whole pre-flight re-run.
- Two figure layout faults (overlapping labels, legend over data) seen on val renderings were fixed, then the pre-flight was re-run. The val rehearsal evaluation therefore ran three times; validation has no gate.
- The task asks for one commit; to get `git_dirty: false` the code was committed first (`cabad35`, `782ea4e`, `0b3ef37`) and the outputs and docs follow in the task commit.

## 2026-11-28 06:20 — P4.5: end-to-end pipeline metrics and exploratory analyses (saved files only)

**What:** gated the saved U-Net internal-test predictions with the saved classifier decisions; three post-hoc analyses. No model inference, no `--final` run, no new test-log row, no choice changed. Decisions: D-011 (A15), D-012, D-013, D-018 (A16).

**Files:** `src/btmri/eval/pipeline.py`, `src/btmri/eval/seg_exploratory.py`, `tests/test_pipeline.py`; `reports/metrics/p4_pipeline_metrics.json`, `p4_seg_exploratory.json`, `p4_seg_headline_table.md` (pipeline section appended); `reports/figures/p4_pipeline.png`. Code commit `da9be94`.

**Commands:** `python -m btmri.eval.pipeline`, `python -m btmri.eval.seg_exploratory`, `pytest -q`.

### Input checks (`reports/metrics/p4_pipeline_metrics.json` → decision_check, mask_check)

- Join on image name: 979 images 1:1 (779 tumor / 200 no-tumor), same true class and split group on both sides.
- Decisions recomputed from logits / T equal the saved columns on all rows. FN / FP: A15 2 / 1, argmax 2 / 1, t_rule 13 / 0; each equals `p3_eval_internal_test.json`. (The task's "FN 13 / FP 0" is read as t_rule's; argmax's own P3 row is the one given here.)
- The 979 saved masks give the same areas as the prediction table (raw and min_area 42).

### Pipeline results (`reports/metrics/p4_pipeline_metrics.json`; table also in `p4_seg_headline_table.md`)

A **gate** means the U-Net's mask is shown only if the classifier says tumor, so it can lose tumors and can remove false masks.

| row | mean Dice | useful localization (Dice ≥ 0.5) | no-tumor false masks | JSON |
|---|---|---|---|---|
| A15 (t = 0.5), min_area 42 (primary) | 0.8586 [0.8392, 0.8735] | 0.9589 [0.9382, 0.9749] | 1/200 | `reports/metrics/p4_pipeline_metrics.json` → rows.primary_A15 |
| argmax, min_area 42 | 0.8586 [0.8392, 0.8735] | 0.9589 [0.9382, 0.9749] | 1/200 | `reports/metrics/p4_pipeline_metrics.json` → rows.argmax |
| t_rule 0.969 (pre-registered), min_area 42 | 0.8470 [0.8269, 0.8636] | 0.9461 [0.9247, 0.9647] | 0/200 | `reports/metrics/p4_pipeline_metrics.json` → rows.t_rule |
| A15 (t = 0.5), min_area 0 | 0.8580 [0.8385, 0.8728] | 0.9576 [0.9367, 0.9740] | 1/200 | `reports/metrics/p4_pipeline_metrics.json` → rows.primary_A15_min_area_0 |

- Primary: median 0.9177 [0.9087, 0.9260], quartiles 0.8416 to 0.9522, mean IoU 0.7812 [0.7611, 0.7979]. U-Net alone: mean Dice 0.8611 [0.8427, 0.8757]; pipeline minus alone -0.0025 [-0.0064, 0.0000].
- Per class (mean Dice; useful share): gl 0.7708 [0.7201, 0.8112]; 0.8952 [0.8346, 0.9420]; me 0.9124 [0.8930, 0.9293]; 0.9770 [0.9551, 0.9938]; pi 0.8797 [0.8643, 0.8936]; 0.9931 [0.9823, 1.0000].
- Descriptive curve, pipeline (U-Net alone): ≥ 0.3 0.9718 (0.9743), ≥ 0.5 0.9589 (0.9615), ≥ 0.7 0.9050 (0.9076), ≥ 0.9 0.5751 (0.5777).
- Fully correct (type and Dice ≥ 0.5, descriptive): 721/779 = 0.9255 [0.9000, 0.9465].
- No-tumor: pipeline false masks 1/200, rate 0.0050 [0.0000, 0.0160]. Classifier FP 1, U-Net FP 2, both 1; the gate removed 1 U-Net false mask.
- Lost tumor images (classifier miss or Dice < 0.5): 32 of 779; by cause classifier_miss 2, unet_empty_mask 5, unet_low_overlap 17, unet_no_overlap 8; by class gl 24, me 6, pi 2. Every image is listed in `reports/metrics/p4_pipeline_metrics.json` → lost_tumor_images.
- A15 and argmax give the same pipeline numbers here: they open the gate on the same images of this set. t_rule loses more tumors; its false masks drop to 0.
- Reading: on internal-test the gate costs little tumor Dice and removes few false masks, because the U-Net alone already draws almost none. Counts this small cannot show a benefit of the gate; a bootstrap interval of [0, 0] is a limit of the method, not a zero rate. Nothing here changes any choice.

### Post-hoc exploratory a: class-standardized comparison (`reports/metrics/p4_seg_exploratory.json` → class_standardized)

**Standardizing** re-weights each set's per-class means to the internal-test class mix, to separate "more of the hard class" from "the same class scores lower". Primary row, tumor images.

| set | n gl / me / pi | Dice gl / me / pi | IoU gl / me / pi | mean Dice | Dice at internal mix | gap vs internal | class mix / within class | other order: mix / within | JSON |
|---|---|---|---|---|---|---|---|---|---|
| internal_test | 229 / 261 / 289 | 0.7708 / 0.9197 / 0.8797 | 0.6737 / 0.8654 / 0.7966 | 0.8611 [0.8427, 0.8757] | 0.8611 [0.8454, 0.8741] | +0.0000 | — | — | `reports/metrics/p4_seg_exploratory.json` → sets.internal_test |
| official | 254 / 306 / 300 | 0.7386 / 0.9355 / 0.8669 | 0.6490 / 0.8862 / 0.7819 | 0.8534 [0.8394, 0.8659] | 0.8521 [0.8407, 0.8633] | -0.0077 | +0.0012 / -0.0090 | +0.0007 / -0.0084 | `reports/metrics/p4_seg_exploratory.json` → sets.official |
| clean_t1 | 185 / 25 / 80 | 0.7058 / 0.8871 / 0.8443 | 0.6134 / 0.8125 / 0.7528 | 0.7596 [0.7281, 0.7913] | 0.8180 [0.7933, 0.8414] | -0.1015 | -0.0583 / -0.0431 | -0.0474 / -0.0540 | `reports/metrics/p4_seg_exploratory.json` → sets.clean_t1 |
| clean_t2 | 146 / 23 / 20 | 0.7049 / 0.8805 / 0.8685 | 0.6112 / 0.8024 / 0.7715 | 0.7436 [0.7001, 0.7854] | 0.8244 [0.8003, 0.8491] | -0.1175 | -0.0808 / -0.0367 | -0.0606 / -0.0569 | `reports/metrics/p4_seg_exploratory.json` → sets.clean_t2 |

- **How much of the clean-vs-internal gap is class mix:** clean-t1 47–57%, clean-t2 52–69% (the range is the two orders of the split, which is not unique). The rest is within class: every class has a lower mean on both clean sets (pituitary on clean-t2 only slightly). Meningioma n is small there, and the within-class part has no tested cause.

### Post-hoc exploratory b: official Dice by partner location (`reports/metrics/p4_seg_exploratory.json` → official_partner_location)

Official row: paper-comparable, leakage-affected: 56.6% near-duplicates. Same group code as P3 §3.11; group sizes equal P3's.

| group | n (tumor) | gl / me / pi / no | mean Dice, tumor [95% CI] | JSON |
|---|---|---|---|---|
| (a) partner among the model's training images | 372 (372) | 45 / 182 / 145 / 0 | 0.9100 [0.8982, 0.9211] | `reports/metrics/p4_seg_exploratory.json` → groups.in_model_training_rows |
| (b) partner in fold-0 validation only | 85 (85) | 9 / 45 / 31 / 0 | 0.8880 [0.8619, 0.9121] | `reports/metrics/p4_seg_exploratory.json` → groups.else_in_fold0_val |
| (c) partner in internal-test only | 106 (106) | 15 / 48 / 43 / 0 | 0.8797 [0.8465, 0.9059] | `reports/metrics/p4_seg_exploratory.json` → groups.else_in_internal_test |
| (d) partner excluded or dropped only (counts only) | 3 (3) | 0 / 3 / 0 / 0 | counts only | `reports/metrics/p4_seg_exploratory.json` → groups.else_only_excluded_or_dropped |
| (e) no train partner | 434 (294) | 185 / 28 / 81 / 140 | 0.7621 [0.7313, 0.7958] | `reports/metrics/p4_seg_exploratory.json` → groups.no_partner |

- (a) minus (e): +0.1479; intervals do not overlap. **This is not a memorization estimate:** (e) is mostly glioma and (a) mostly meningioma and pituitary (class columns above), and glioma scores lowest on every set. Groups (b) and (c), whose partner the model never trained on, have a mix close to (a) and score only a little below it, which suggests that much of the (a)–(e) difference comes from class mix and other differences between the groups rather than memorization; this is not tested. Per-class results within groups were not computed (not asked).

### Post-hoc exploratory c: internal-test images related to dev images (`reports/metrics/p4_seg_exploratory.json` → internal_linked_through_split_group_all)

A **split group** is a set of images treated as related; `split_group` was built on official-train only, `split_group_all` on all 6,000 images.

| set | images (tumor) | groups | direct edge to a dev image | reachable without an official-test image | mean Dice linked | mean Dice other | linked minus other | JSON |
|---|---|---|---|---|---|---|---|---|
| linked to training images (primary) | 26 (25) | 8 | 0 | 0 | 0.8002 [0.6425, 0.8755] | 0.8631 [0.8452, 0.8794] | -0.0629 [-0.1963, 0.0177] | `reports/metrics/p4_seg_exploratory.json` → sets.trained_on |
| linked to any dev image | 31 (29) | 12 | 0 | 0 | 0.8031 [0.6893, 0.8740] | 0.8633 [0.8458, 0.8790] | -0.0602 [-0.1704, 0.0164] | `reports/metrics/p4_seg_exploratory.json` → sets.any_dev |

- The task said "26 images whose group contains a dev image". With all dev images the count is 31; 26 is the count for images the U-Net trained on. Answered by the user in-session: 26 primary, 31 as a second row.
- Link: every one of the 26 reaches a training image only through an official-test image (each shortest path holds one; 8 distinct official-test images, listed per image in the JSON). Edge types, counted over the edges of all those paths: ncc>=0.93 × 67; ncc>=0.93 + embedding cosine>=0.87 (tier-2) × 4; embedding cosine>=0.87 (tier-2) × 2. No tier-1 (NCC ≥ 0.98) edge is on any path. The rebuilt graph reproduces the stored `split_group_all`.
- Class mix of the linked tumor images: gl 7, me 0, pi 18. At that mix the difference is -0.0511. The linked images do not score higher than the rest; the interval includes zero and the group is small (7 clusters).
- **Limitation (for the report):** D-018 isolates the internal-test by `split_group`, which cannot see links that pass through official-test images. 26 internal-test images (25 tumor) are therefore related to training images in the stricter all-6,000 graph. The split is as defined, and is "leakage-reduced", not leakage-free.

### Red flags (L8, A16)

- Pipeline mean Dice ≥ 0.95: no. Derived image-level accuracy ("non-empty pipeline mask = tumor") ≥ 0.99: **yes** (`reports/metrics/p4_pipeline_metrics.json` → rows.*.derived_binary): primary_A15 0.9918, argmax 0.9918, t_rule 0.9816, primary_A15_min_area_0 0.9949.
- **LEAKAGE CHECK.** Internal-test against the 3136 training images (`p4_seg_eval_internal_test.json` → leakage_check): same file name 0, byte-identical 0, same `split_group` 0, tier-1 near-duplicate 0, same `split_group_all` 26 (analysed in c above). **Source confound:** all no-tumor images come from a different source than the tumor images, and both models saw that source in training, so the high tumor / no-tumor accuracy may partly reflect recognising the source; no data here can separate the two. This number combines the classifier's decision with the U-Net's empty masks and adds no new test evidence.

### Figure

- `reports/figures/p4_pipeline.png` — caption: *internal-test: mean Dice and useful-localization share of the pipeline and of the U-Net alone with 95% cluster-bootstrap intervals (axes do not start at 0), and the no-tumor false-mask breakdown, for each classifier rule and post-processing row.*

### Builder local choices

- Run IDs P4-REP-015 (pipeline), P4-REP-016 (exploratory). Quartiles and median by numpy linear percentiles. Rows argmax and t_rule use min_area 42.
- U-Net alone is compared at the same min_area as the row. Causes of loss: classifier_miss, unet_empty_mask, unet_no_overlap (Dice 0), unet_low_overlap.
- Class standardization is direct standardization with the internal-test class shares; both orders of the split are reported. Linked-image paths are breadth-first shortest paths, neighbours in index order.
- `seg_final` rewrites `p4_seg_headline_table.md`, so `pipeline` must be run after it.

### Problems

- First test run: 2 failures from a test fixture (a column also used as index name); fixture fixed, no source change.
- As in P4.4, the code was committed first (`da9be94`) so the JSON files record `git_dirty: false`; outputs and docs follow in the task commit.

<!-- p4-6:begin -->
## 2026-11-28 — P4.6: phase-final documents and per-class partner groups (saved files only)

**Done.** (0) Post-hoc per-class analysis inside official partner groups a, b, c, e, with each group re-weighted to group (e)'s class mix, added to `p4_seg_exploratory.json` → partner_by_class (the earlier sections are unchanged). (1) `PHASE_4_REPORT.md`, the DEFENSE P4 section and this entry generated from `docs/templates/` by `python -m btmri.eval.p4_report`. (2) GLOSSARY terms; rubric map rows for steps 6, 7 and 8 (Dice / IoU) set to Done. No inference, no `--final` run, no new test-log row.

**Files.** `src/btmri/eval/{seg_exploratory,p4_report}.py`, `tests/{test_pipeline,test_p4_report}.py`, `docs/templates/{PHASE_4_REPORT,DEFENSE_P4,PHASE_4_LOG_P46}.md.tmpl`, `reports/metrics/{p4_seg_exploratory,p4_report_facts}.json`, the documents named above.

**Decisions used.** D-012, D-013, D-018, D-019; CLAUDE.md L1–L9. D-013, D-008 and every Director-owned file are unchanged.

**Concepts.** *Re-weighting to a common class mix* gives each group's score as if all groups held the three tumor classes in the same shares.

**Partner groups per class** (official — paper-comparable, leakage-affected: 56.6% near-duplicates):

Source: `reports/metrics/p4_seg_exploratory.json` → partner_by_class

| set · partner group | glioma | meningioma | pituitary | group mean Dice (own mix) | re-weighted to group (e)'s class mix |
|---|---|---|---|---|---|
| official — paper-comparable, leakage-affected: 56.6% near-duplicates · (a) partner among the model's training images | 0.8299 [0.7749, 0.8807] (n=45) | 0.9504 [0.9448, 0.9555] (n=182) | 0.8841 [0.8627, 0.9009] (n=145) | 0.9100 [0.8982, 0.9211] | 0.8563 [0.8183, 0.8919] |
| official — paper-comparable, leakage-affected: 56.6% near-duplicates · (b) partner in fold-0 validation only | 0.8341 [0.7173, 0.9111] (n=9) | 0.9413 [0.9245, 0.9545] (n=45) | 0.8262 [0.7848, 0.8699] (n=31) | 0.8880 [0.8619, 0.9121] | 0.8421 [0.7650, 0.8943] |
| official — paper-comparable, leakage-affected: 56.6% near-duplicates · (c) partner in internal-test only | 0.8114 [0.6681, 0.9267] (n=15) | 0.9019 [0.8518, 0.9379] (n=48) | 0.8787 [0.8568, 0.9008] (n=43) | 0.8797 [0.8465, 0.9059] | 0.8386 [0.7411, 0.9134] |
| official — paper-comparable, leakage-affected: 56.6% near-duplicates · (e) no train partner | 0.7058 [0.6611, 0.7499] (n=185) | 0.8939 [0.8518, 0.9307] (n=28) | 0.8452 [0.8051, 0.8780] (n=81) | 0.7621 [0.7313, 0.7958] | 0.7621 [0.7333, 0.7926] |

Descriptive only; the class cells of groups (b) and (c) are small.

**LEAKAGE CHECK.** `PHASE_4_REPORT.md` §3.12 restates the test and pipeline checks with the G6 counterfactual and the P3 8×8-thumbnail probe, and adds the validation paragraph that P4.2/P4.3 did not write (3 val rows with derived accuracy at 0.99 or more; `p4_report_facts.json`).

**Phase 4 tasks and commits.** P4.1 033bcf2 · P4.2 fe4dbd9 · P4.3 c62b54d · P4.4 cabad35, 782ea4e, 0b3ef37, 7a55d93 · P4.5 da9be94, 541fd3f · P4.6 0de5adc, b4129f3, 7cc4dbb (prep) and the commit carrying this entry.

**Local choices and deviations.** Code was committed before the JSON files were written (prep commits), as in P3.7 and P4.4/P4.5, so one task has more than one commit.

**Status.** No `p4` tag and no acceptance entry. Waiting for the Director (open questions in `PHASE_4_REPORT.md` §10).
<!-- p4-6:end -->

**2026-11-28 06:39 — P4.6-fix1 (docs only).** `docs/DEFENSE.md` Part B Q6 rewritten to match amendment A15 (D-011); numbers from `p3_threshold.json` and `p3_eval_internal_test.json`; no inference, no `--final`, no tag.

P4 accepted by Director 2026-11-28 ~07:00 (written ACCEPT received)
