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
