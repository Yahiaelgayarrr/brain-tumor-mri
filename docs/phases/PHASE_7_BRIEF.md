# Phase 7 Brief: Reproduction, consolidated results, README, release v1.0

**Deadline:** 2026-12-01 23:59 (Cairo) — MAIN DEADLINE · **Sub-Director:** Opus 5.5, high effort
**Decisions:** D-017 (reproducibility), D-018 (+ A9/A14/A16), D-019 (+ A10/A11), D-020/A21, D-021, all outcome notes; CLAUDE.md L1–L9

## Objective
Prove that the project is reproducible and that the reported numbers come from the released weights. Generate one consolidated,
JSON-driven results table. Write the README. Verify that every doc is consistent and every rubric evidence path exists. Then tag
`v1.0`. This completes the main deliverable.

## Why it matters
- **For the project:** "reproducible codebase" is a charter deliverable, and the rubric is graded on visible evidence.
- **For the defense:** "Can someone else get your numbers?" → yes, with one command and checksummed weights.

## Inputs
- Tag `p6`; release `models-v1`; all `reports/metrics/*.json`, `reports/predictions/*`, `configs/ct_review.yaml`; docs.

## Scope: what "reproduce" means here (time-boxed, final pipeline only)
Ablations, sweeps and seed runs are **not** re-trained; their JSONs stay as evidence. Reproduction covers the final pipeline.

| ID | Check | Pass condition |
|---|---|---|
| R1 | **Fresh clone** in a new folder (e.g. `~/projects/btmri-repro`), new `.venv` from `requirements-torch.txt` + `requirements.txt` (uv). Raw data: Kaggle download or a read-only copy of `data/raw` (state which). | Environment builds; `make env-check` passes |
| R2 | **Data pipeline rebuild**: metadata, duplicate audit, CT-screen scores + rankings (recomputed from raw), recorded visual verdicts re-applied from `configs/ct_review.yaml`, exclusions, standardization, split groups, internal-test, folds, clean lists | sha256 of every `data/processed` artifact (csv/parquet; crops by manifest hash) **identical** to the original |
| R3 | **Retrain the final models from scratch** (P3-CLS recipe fold 0, plane P3-PLN recipe, P4-SEG-005 recipe) and recompute T, the A15 rule check, min-area and the guard threshold on fold-0 val | Val macro-F1 within ±0.010, plane val acc within ±0.005, val Dice within ±0.010 of P3/P4; T within ±0.05; min-area and guard threshold equal or explained |
| R4 | **Released-weights verification**: `make models` (sha256-verified) then recompute predictions with the released checkpoints at the evaluated batch sizes on fold-0 val **and** internal-test / official / clean sets | Predictions equal to the saved P3/P4/P5 prediction files (max \|Δp\| ≤ 1e-6, mask Dice = 1.0, or the documented bf16 tolerance). **Exception E-P7:** this re-runs already-evaluated models only to verify saved outputs; it is allowed, logged in the test-set log as `reproduction`, and nothing is chosen from it |
| R5 | **Consolidated results**: `btmri.report.consolidate` → `reports/metrics/p7_final_results.json` + `docs/RESULTS.md` (generated, never hand-typed): headline table (internal-test) + official / clean rows, baseline ladder, segmentation, pipeline, location, Grad-CAM, shortcut checks, data-quality findings, each with its JSON path | Every number traces to a JSON path; a test checks the table against the JSONs |
| R6 | **Docs consistency**: script `btmri.report.check_docs` verifies every path in `06_RUBRIC_MAP.md` and in `RESULTS.md` exists; rubric statuses all Done or N/A with reason; `03_EXPERIMENTS` has every run ID present in `reports/metrics`; DEFENSE + GLOSSARY consolidated (P0–P6) | Script passes with 0 missing |
| R7 | **README.md**: overview + disclaimer; the 3 questions; headline results (from `RESULTS.md`); key findings (56.6% official-test leakage, 67 CT images, resolution and orientation cues, what the model does and doesn't rely on); quick start (`uv venv`, install, `make models`, `make app`); full reproduction (`make reproduce`, times, hardware); repo map; limitations; dataset credit (BRISC CC BY 4.0) and code licence | Commands copy-paste-run in the fresh clone |
| R8 | **`make reproduce`** target that runs R2 → R3 → R4 → R5 → R6 in order, with a log under `logs/` | Runs end to end in the fresh clone |
| R9 | **Release**: tag `v1.0` after the Director's ACCEPT; GitHub release notes (summary + results table + checksums). Repo visibility: **Yahia decides** (Director recommendation: public at v1.0 — examiners need access, data is not in the repo, the BRISC licence allows derived models) | Tag pushed after ACCEPT |

## Out of scope
- Re-running ablations, seed runs or sweeps; any new modelling; any change of decisions or thresholds; P8 extras.
- Using any reproduction result to change a reported number. If R3 is out of tolerance, **report and explain** (nondeterminism,
  `deterministic off` in P4) — the headline stays with the released P3/P4 weights.

## Required outputs
- `reports/metrics/p7_repro_data.json` (R2 hashes), `p7_repro_retrain.json` (R3), `p7_repro_weights.json` (R4), `p7_final_results.json`;
  `docs/RESULTS.md`; `README.md`; `Makefile` `reproduce`; `btmri.report` (consolidate, check_docs) + tests; `PHASE_7_LOG/REPORT`;
  DEFENSE (reproducibility Q&As) + GLOSSARY; release notes draft.

## Acceptance criteria
- [ ] R1–R8 pass (R3 may pass "with explanation" if outside tolerance only due to documented nondeterminism).
- [ ] RESULTS.md generated from JSON with a passing consistency test; check_docs passes with 0 missing.
- [ ] README commands verified in the fresh clone.
- [ ] Test-set log shows R4 rows labelled `reproduction` only.
- [ ] pytest green in both clones; all commits pushed.

## Time plan (GPU ≈ 1–1.5 h)
R1 (20 min) → R2 (≈ 45 min, CPU/GPU) ‖ write R5–R7 meanwhile → R3 (cls ≈ 10 min, plane ≈ 10 min, seg ≈ 30 min) → R4 (≈ 10 min) → R5/R6 → README → report.
If time is short: R3 for the classifier and segmenter only (plane via R4); R7 trimmed to essentials. **Never cut R2, R4, R5.**

## Builder effort guidance
R1 low · R2 **high** · R3 medium · R4 **high** · R5–R6 medium · R7 medium · docs medium.
