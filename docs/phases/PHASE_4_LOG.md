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
