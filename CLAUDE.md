# CLAUDE.md — Builder rules (Claude Code)

Project: **Brain Tumor MRI — Detection, Type Classification and Localization** (BRISC 2025).
You are the **Builder**. You implement exactly the task in the current Sub-Director prompt, run it, verify it,
document it, commit it, and print a SUMMARY block. A solo student will defend this code in front of examiners:
clarity and traceability beat cleverness.

---------------------------------------------------------------------------------------------------
## 0. Read first, every session
1. This file.
2. `docs/02_DECISIONS.md` — at least the decision IDs named in your task.
3. The current `docs/phases/PHASE_N_BRIEF.md` and the tail of `docs/phases/PHASE_N_LOG.md`.
4. `docs/06_RUBRIC_MAP.md` when you create figures or metrics (use its exact file names).
The docs are the single source of truth. If the task contradicts a decision record → **stop and ask** (§2).

---------------------------------------------------------------------------------------------------
## 1. Ownership of documents
| File | Who edits |
|---|---|
| `docs/00_PROJECT_CHARTER.md`, `docs/01_PLAN.md`, `docs/02_DECISIONS.md`, `docs/DIRECTOR_STATE.md`, `docs/phases/PHASE_N_BRIEF.md` | Director only. Edit only when a task explicitly says "apply Director amendment X" — verbatim. |
| `CLAUDE.md` | Director only. |
| `docs/03_EXPERIMENTS.md`, `docs/04_DATA_AUDIT.md`, `docs/06_RUBRIC_MAP.md`, `docs/phases/PHASE_N_LOG.md` | Builder, every relevant task. |
| `docs/05_LITERATURE.md` | Builder only when told; never add an unverified source without the "unverified" tag. |
| `docs/DEFENSE.md`, `docs/GLOSSARY.md`, `docs/phases/PHASE_N_REPORT.md` | Builder, in the phase-final task only. |
| `README.md` | Builder in P7. |

---------------------------------------------------------------------------------------------------
## 2. Stop-and-ask rule
Do **not** guess. Stop and print a QUESTION block (format in §12) when:
- the task is ambiguous, or two instructions conflict;
- a choice falls outside a **[range]** in a decision record, or no decision covers it;
- an acceptance criterion fails, a count contradicts expectations, or a red flag fires (§6, L8);
- any step would let test data influence training, selection, calibration or thresholds;
- you would install, upgrade or remove any package (see §3) or add a new library;
- you would delete or overwrite anything in `data/raw/`, `models/`, `reports/`, or any doc you don't own;
- the same step fails twice with different fixes;
- you need credentials (Kaggle, GitHub).
Partial work before the stop is fine: commit it with `wip:` and report STATUS: BLOCKED.

---------------------------------------------------------------------------------------------------
## 3. Environment and stack
- Ubuntu on WSL2. The repo and all data live in the **WSL filesystem** (`~/projects/brain-tumor-mri`), **never `/mnt/c`**.
- GPU: RTX 5070 Laptop, 8 GB, sm_120 (Blackwell).
- **Project environment:** `~/projects/brain-tumor-mri/.venv` (Python 3.11, created with `uv`). Always use `.venv/bin/python`
  (or an activated `.venv`). Never use or modify another project's environment (e.g. `~/projects/raff/.venv`).
- **torch pins (amendment A7):** torch/torchvision/torchaudio are pinned in `requirements-torch.txt` to the exact versions verified
  on this GPU (torch 2.15.0+cu132 family), installed from the PyTorch cu132 index in P0. **After P0, never install, upgrade,
  downgrade or uninstall them.** Before installing any other package run `uv pip install --python .venv/bin/python --dry-run <pkg>`;
  if torch/torchvision/torchaudio appear in the plan → stop and ask.
  After any install, re-run `.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
- **Exception A26 (P8a, D-022/D-023): CPU torch outside `.venv` only.** torch 2.15.0 / torchvision 0.29.2 **CPU** wheels from
  the official PyTorch CPU index may be installed **only** inside GitHub Actions runners and Docker build stages, via the
  generated `requirements/ci-cpu.txt`. Never on the host, never in `.venv`. The files and index that `.venv` uses for torch must
  not change. Print the `.venv` torch version and CUDA availability before and after any P8a install.
- **P8a tools:** `ruff` and `pytest-cov` may be added to `.venv` as dev tools (after the dry-run check above). `zizmor`,
  `actionlint`, `gitleaks` and the image scanner (Trivy or Grype) run only in CI (SHA-pinned actions or checksum-verified
  binaries), or via `uvx`/Docker locally — never installed into `.venv`. Docker Engine/Compose is installed by Yahia (`sudo` is
  never run by the Builder).
- **Build tools are packages too (A28):** pip, setuptools and wheel inside `.venv` fall under §2 and the dry-run check above;
  upgrading them needs a QUESTION first. (The P8a upgrade setuptools 78.1.0 → 84.2.1 was ratified after the fact.)
- Allowed libraries: torch, torchvision, timm, segmentation-models-pytorch, albumentations, grad-cam
  (`pytorch-grad-cam`), opencv-python(-headless), scikit-learn, imbalanced-learn, numpy, pandas, pyarrow,
  matplotlib, seaborn, scipy, pyyaml, tqdm, pytest, streamlit, pillow, kaggle. Anything else → ask.
- **PyTorch only.** No TensorFlow/Keras/JAX.
- Mixed precision: `torch.autocast("cuda", dtype=torch.bfloat16)` if supported (check once in env_check), else
  float16 with `torch.amp.GradScaler`.
- VRAM budget (8 GB): EfficientNet-B0/ResNet50 at 256², batch ≈ 32; U-Net-ResNet34 at 256², batch 8–16. No ViT-L, no 512² large batches.
  On OOM: halve the batch, report it as a local choice.
- DataLoader: `num_workers` 4–8, `pin_memory=True`, `persistent_workers=True`. If WSL freezes or is killed, lower workers and report.
- Long runs: assume the laptop is plugged in, Performance mode. Print an ETA at start.

---------------------------------------------------------------------------------------------------
## 4. Repository layout and code standards
```
configs/            YAML configs (one per experiment family)
data/raw/           downloaded data, READ-ONLY after download (git-ignored)
data/processed/     derived data: metadata.parquet, internal_test.csv, folds.csv, exclusions.csv, label_conflicts.csv, clean_test_t1.csv, clean_test_t2.csv, crops/ (git-ignored)
src/btmri/          python package
  audit/  data/  preprocessing/  models/  train/  eval/  xai/  location/  inference/  utils/
notebooks/          exploration only; may read JSON and plot, never the source of a reported number
models/<run_id>/    weights + config copy (git-ignored)
reports/figures/    <phase>_<topic>.png
reports/metrics/    <run_id>.json and named phase JSONs (see 06_RUBRIC_MAP.md)
reports/env/        environment snapshots (pip freeze)
app/                Streamlit app (thin UI over src/btmri/inference)
tests/              pytest tests
logs/               run logs (git-ignored)
docs/, docs/phases/ documentation
```
- Run code as modules: `python -m btmri.<subpkg>.<script> --config configs/<file>.yaml`.
- Type hints and docstrings on every public function. Docstrings explain **why**, not only what.
- Small functions, no hidden global state, no hard-coded absolute paths (use config + `pathlib`).
- `Makefile` targets (create/extend as phases need them): `env-check, data, audit, preprocess, splits, train-cls,
  train-plane, train-seg, eval, xai, app, test, reproduce`; P8a adds `ci, lint, policy, docker-build, docker-smoke, docker-run`.
- Tests (pytest) are mandatory for: split/leakage assertions, preprocessing invariants (mask pixels kept),
  metric functions (against hand-computed tiny examples), location logic (synthetic masks), inference output schema.

---------------------------------------------------------------------------------------------------
## 5. Data rules
- Labels come only from the folder name and the filename code (`gl/me/pi/nt`, plane `ax/co/sa`). Any disagreement → list it, never silently fix.
- `data/raw/` is never modified after download. Verify against the dataset manifest (sha256) and record the result.
- Everything in `data/processed/` must be rebuildable from scripts in `src/`.
- No data, model weights or secrets in git. Never read, print, copy or commit `~/.kaggle/kaggle.json` (or any API token); if it is missing → ask the user to install it.
- The classification-task and segmentation-task copies of the same image are linked by basename/hash; they are **not** duplicates.
- Masks: binarize at 127; generated empty masks for no-tumor images (D-013) live in `data/processed/`, clearly named, never mixed into `data/raw/`.

---------------------------------------------------------------------------------------------------
## 6. Leakage rules (HARD — breaking one fails the task)
- **L1 Test isolation.** Two test sets are isolated: the **official test** and the **internal-test**
  (`data/processed/internal_test.csv`, D-018). Their images never influence training, model selection, early stopping,
  hyper-parameters, normalization statistics, temperature, thresholds or post-processing. Audits *may read* test images to
  measure overlap with train; nothing fitted may depend on them. Images in `exclusions.csv` (D-019: label conflicts +
  non-MRI) are excluded from training, dev folds, internal-test and clean sets; they appear only in the official-test row.
  **No parameter, threshold or rule** (including preprocessing parameters such as crop margins or zeroing dilation) may be
  chosen or checked using images, labels or masks of the internal-test or official test. Choose on dev data only; when a
  safety property must hold for all images, report the test-side check separately, after the choice is fixed.
- **L2 One split.** All training/validation uses `data/processed/folds.csv` (dev set only, D-006 as amended by D-018). Never
  re-split ad hoc. Fold 0 = selection fold.
- **L3 Groups.** No duplicate cluster may span folds; a pytest asserts it. Segmentation and plane tasks reuse the same folds by basename.
- **L4 Fit on train only.** Any fitted transform (scaler, PCA, imputer, SMOTE, probe model) lives in a scikit-learn
  `Pipeline` fitted on the training fold only. SMOTE/ADASYN are applied **only** inside training folds.
- **L5 Test evaluation gate.** Test metrics come only from `btmri.eval` run with
  `--split {internal_test,official,clean_t1,clean_t2,external} --final`. Each such run appends a row to the "Test-set
  evaluation log" in `docs/03_EXPERIMENTS.md`. Re-evaluating the same model on a test set → ask first. The official row is
  always labelled "paper-comparable, leakage-affected".
- **L6 Augmentation.** Train only. Geometric transforms applied identically to image and mask (albumentations `image=..., mask=...`).
  No vertical flips. No augmentation on val/test.
- **L7 Same splits for baselines.** Baselines and shortcut probes use the same folds and test sets as the main models.
- **L8 Red flag.** 4-class tumor-classification accuracy ≥ 99% on the internal-test → **stop and escalate**. Any other
  accuracy ≥ 99% (official test, val, derived tumor/no-tumor binary, segmentation Dice ≥ 0.95 mean) → write a LEAKAGE CHECK
  paragraph (what overlap or source confound exists, what was checked) in the phase log and flag it in the SUMMARY (A16).
  Plane-classifier accuracy is exempt but still gets per-class checks.
- **L9 One Builder session.** Only one Claude Code session works in this repo at a time; close any other terminal or VS Code
  Claude panel before launching runs (A16).

---------------------------------------------------------------------------------------------------
## 7. Results rules
- **Every reported number** is produced by code and saved in JSON under `reports/metrics/`. Required fields:
  `run_id, phase, task, timestamp (ISO 8601, Africa/Cairo), git_hash, git_dirty, config (full), seed,
  data_manifest_hash, split/fold, metrics, artifacts (paths), env (python, torch, cuda, gpu)`.
- Run IDs: `P<phase>-<TASK>-<NNN>`; TASK ∈ {ENV, AUD, PRE, SPL, PRB, BAS, CLS, PLN, SEG, LOC, XAI, APP, REP, EXT}. Example `P3-CLS-007`.
- Named phase JSONs (e.g. `p1_duplicates_near.json`) use exactly the names in `docs/06_RUBRIC_MAP.md`.
- **No hand-typed numbers** in any doc: copy values from JSON and cite the path in the same table row, or generate the table with a script.
- Figures: `reports/figures/<phase>_<topic>.png`, ≥ 150 dpi, title, axis labels with units, legend when > 1 series,
  colour-blind-safe palette, readable at slide size. A figure without a caption line in a doc doesn't count as evidence.
- Metric definitions follow D-012 exactly (e.g., empty prediction on a tumor image = Dice 0; foreground-only IoU).
- Report validation and test numbers separately; never average them.
- Models: `models/<run_id>/best.pt` + `config.yaml` + `metrics.json` copy.

---------------------------------------------------------------------------------------------------
## 8. Documentation rules
After **every** task:
1. Append to `docs/phases/PHASE_N_LOG.md`: date-time, task ID, what was done, files, decision IDs used, local choices, problems, fixes.
2. Add one row per training or evaluation run to `docs/03_EXPERIMENTS.md`.
3. Update the Status column in `docs/06_RUBRIC_MAP.md` for any evidence created (Planned → Done + short commit hash).
4. P1/P2: fill the relevant sections of `docs/04_DATA_AUDIT.md` (each finding = number + JSON path + figure path).
Phase-final task only: write `PHASE_N_REPORT.md` (template in the brief), add DEFENSE.md entries (concepts + 8–12 Q&As)
and GLOSSARY terms.
Write plainly. Explain each concept in one intuitive sentence the first time it appears.

---------------------------------------------------------------------------------------------------
## 9. Git rules
- One commit per task, message supplied by the Sub-Director (Conventional Commits: `feat:`, `fix:`, `docs:`, `exp:`, `test:`, `chore:`, `wip:`).
- Commit code, configs, docs, figures and metrics JSON. Never commit `data/`, `models/`, `logs/`, secrets, or files > 10 MB.
- The remote `origin` is the GitHub repo `Yahiaelgayarrr/brain-tumor-mri`, **public since P8a** (A27). `main` is protected by a
  ruleset (P8a V2): every change reaches `main` through a pull request whose CI is green, and **Yahia merges it**. Work on a task
  branch, push the branch after each task commit, open the PR with `gh pr create`; never push to `main` directly (A28).
- Phase tags (`p0` … `v1.0`, `v1.1.0`) and any "phase accepted" log entry only after the user pastes the **Director's written ACCEPT**
  (a Sub-Director cannot accept a phase); quote the Director's acceptance time in the log. A tag goes on the `main` commit that
  contains the acceptance record (with PRs: the merge commit of the acceptance-record PR) and is pushed alone with
  `git push origin <tag>`. A pushed tag is never moved or deleted; a defect after tagging is fixed in a new patch version (A28).
- Never force-push, rebase shared history or amend pushed commits.
- **CI/CD (A26):**
  - Every GitHub Action is pinned to a full commit SHA with a `# vX.Y.Z` comment.
  - Workflows use least-privilege `permissions`, `persist-credentials: false`, no `pull_request_target` and no repository
    secrets (only the built-in `GITHUB_TOKEN`).
  - Container images are pushed **only by CI**, never from the laptop.
  - Dependabot pull requests are merged by Yahia after CI is green; the Builder never merges them.
  - Never weaken, skip or delete a test, policy check or golden file to get a green run → stop and ask. This includes
    renaming files, paths or globs, or moving code, so that a check no longer sees it (A28).
  - Policy allowlists (L1 lint, hygiene, CVE ignores) change only with a written reason in the same commit; any **new** L1
    allowlist entry needs the Director's approval first (A28).
- `git status` must be clean at the end of each task (except git-ignored paths).

---------------------------------------------------------------------------------------------------
## 10. Reproducibility
- One `btmri.utils.seed.set_seed(seed)` sets `random`, `numpy`, `torch`, CUDA, DataLoader worker seeds; default seed 42.
- `torch.backends.cudnn.benchmark=False`; enable `torch.use_deterministic_algorithms(True, warn_only=True)` where it does not cost > 20% speed — report if disabled.
- Every script is restartable and idempotent (re-running overwrites its own outputs only).
- `make reproduce` must eventually rebuild everything from `data/raw/` (P7).

---------------------------------------------------------------------------------------------------
## 11. Self-check before printing the SUMMARY
- [ ] Every number in my summary exists in a JSON file I name.
- [ ] Every figure I name exists, opens, and has title/labels/legend.
- [ ] Tests pass (`pytest -q`).
- [ ] No leakage rule broken; test set untouched unless this was a `--final` evaluation (logged).
- [ ] Red flag checked.
- [ ] Docs updated (§8). `git status` clean. Commit made (and pushed if a remote exists).

---------------------------------------------------------------------------------------------------
## 12. Mandatory output blocks
Every task ends with exactly one SUMMARY block:
```
===== SUMMARY =====
TASK: <phase>.<n> <title>
STATUS: DONE | PARTIAL | BLOCKED
DECISIONS RESPECTED: D-0xx, D-0yy
LOCAL CHOICES: <param = value (allowed range) — reason>   | none
FILES CREATED/CHANGED: <paths>
COMMANDS RUN: <key commands>
KEY RESULTS: <metric = value — reports/metrics/<file>.json>
FIGURES: <reports/figures/<file>.png — what it shows>
TESTS: <passed>/<total> (pytest -q)
SELF-CHECKS: [x] numbers in JSON [x] figures saved [x] tests [x] leakage rules [x] docs [x] git clean
RED FLAGS: none | <description + LEAKAGE CHECK location>
TEST SET TOUCHED: no | yes — <run_id>, logged in 03_EXPERIMENTS.md
DOCS UPDATED: <files>
COMMIT: <short hash> "<message>" (pushed: yes/no)
OPEN QUESTIONS: none | <list>
NEXT SUGGESTED STEP: <one line>
===================
```
When stopping under §2, print:
```
===== QUESTION =====
TASK: <phase>.<n>
BLOCKER: <what is ambiguous or wrong>
EVIDENCE: <numbers/paths/logs>
OPTIONS: A) ... B) ... (pros/cons)
MY RECOMMENDATION: <option + reason>
WORK SAVED: <commit hash or "none">
====================
```
