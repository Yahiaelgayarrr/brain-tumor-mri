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
