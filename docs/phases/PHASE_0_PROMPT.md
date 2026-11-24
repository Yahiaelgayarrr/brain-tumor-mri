# P0 Claude Code prompt — Scaffold the repository (Builder: Sonnet 5.5, medium effort)

[EFFORT: medium]  [MODEL: Sonnet 5.5]
TASK P0.1 — Scaffold the repository, install the documentation set, verify amendments, check the environment, create the private GitHub repo

## CONTEXT
You are the Builder for the graduation project "Brain Tumor MRI — Detection, Type Classification and Localization".
Your rules are in `_inbox/CLAUDE.md`. Read it completely FIRST and follow it for this and every later task.
The current directory must be `~/projects/brain-tumor-mri` (WSL filesystem). This phase has no Sub-Director:
your SUMMARY goes straight to the Director. Do not download any dataset (that is Phase 1).

## GOAL
A clean git repository with the agreed layout, all documents in their final places, a working Python package
skeleton, an environment-check JSON proving the GPU stack works, one commit, and a private GitHub repo with it pushed.

## STEPS
1. **Location check.** Print `pwd`, `df -h .`, `free -g`, `nproc`. If the path starts with `/mnt/` → STOP and ask (QUESTION block).
2. **Inbox check.** Verify these 14 files exist and are non-empty in `_inbox/`:
   CLAUDE.md, 00_PROJECT_CHARTER.md, 01_PLAN.md, 02_DECISIONS.md, 03_EXPERIMENTS.md, 04_DATA_AUDIT.md,
   05_LITERATURE.md, 06_RUBRIC_MAP.md, DEFENSE.md, GLOSSARY.md, DIRECTOR_STATE.md, PHASE_1_BRIEF.md,
   PHASE_1_SUBDIRECTOR_PROMPT.md, P0_PROMPT.md. Any missing or empty → STOP and ask.
3. **Git + layout.** `git init -b main`. Create: `configs/ data/raw/ data/processed/ src/btmri/{audit,data,preprocessing,models,train,eval,xai,location,inference,utils}/
   notebooks/ models/ reports/figures/ reports/metrics/ reports/env/ app/ tests/ logs/ docs/phases/` (with `.gitkeep` where empty).
   `.gitignore`: `data/`, `models/`, `logs/`, `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `.venv/`, `*.pt`, `*.pth`, `*.ckpt`,
   `kaggle.json`, `.env`, `.DS_Store`, `*.egg-info/`.
4. **Install documents (move, content byte-for-byte unchanged):**
   - `CLAUDE.md` → repo root
   - `00_…06_`, `DEFENSE.md`, `GLOSSARY.md`, `DIRECTOR_STATE.md` → `docs/`
   - `PHASE_1_BRIEF.md`, `PHASE_1_SUBDIRECTOR_PROMPT.md` → `docs/phases/`
   - `P0_PROMPT.md` → `docs/phases/PHASE_0_PROMPT.md`
   Then remove the empty `_inbox/`.
5. **Verify Director amendments (already applied by the Director — do NOT edit, only check with grep):**
   - A1: `docs/01_PLAN.md` contains "Final model = fold-0 model (D-011); grouped 5-fold CV reports the recipe's mean ± std"
   - A2: `docs/00_PROJECT_CHARTER.md` contains "Class counts verified from paper Table 1 (D-001)"
   - A3: `docs/02_DECISIONS.md` contains "Published evidence goes both ways"
   - A4: both `docs/02_DECISIONS.md` and `docs/01_PLAN.md` contain "72% of its images duplicate the Kaggle composite"
   - A5: `docs/01_PLAN.md` contains "patient mapping released with arXiv 2610.00421"
   - A6: `docs/DIRECTOR_STATE.md` contains "Step D ✅"
   Report each as found / missing. Any missing → report under RED FLAGS (do not fix).
6. **Python environment.** Find the interpreter that already has CUDA torch (`which python python3`,
   `python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`; check any existing venv/conda
   env the user uses, e.g. look for `~/.venv*`, `~/venv*`, `~/miniconda3`, `~/anaconda3`). Use THAT interpreter and say which one.
   If none has CUDA torch → STOP and ask (do not install torch).
   Never install/upgrade torch, torchvision, torchaudio. For each allowed library in CLAUDE.md §3 that is missing: run
   `pip install --dry-run <pkg>` first; if torch* appears in the plan → STOP and ask; otherwise install it. Print the torch version
   before and after. Write `requirements.txt` (allowed libraries, no torch pins, with a comment that torch is pre-installed) and
   `reports/env/pip_freeze.txt` (`pip freeze`).
7. **Package skeleton.**
   - `pyproject.toml` (name `btmri`, src layout, NO dependencies listed) → `pip install -e . --no-deps`.
   - `src/btmri/__init__.py` and `__init__.py` in every subpackage.
   - `src/btmri/utils/seed.py`: `set_seed(seed=42)` (random, numpy, torch, cuda, cudnn.benchmark=False, deterministic warn_only) + DataLoader `worker_init_fn`.
   - `src/btmri/utils/paths.py`: repo-root-relative paths for every folder above.
   - `src/btmri/utils/run_meta.py`: `build_run_record(run_id, phase, task, config, seed, metrics, artifacts, split=None)` returning the dict
     required by CLAUDE.md §7 (timestamp in Africa/Cairo ISO 8601, git hash + dirty flag, python/torch/cuda/gpu env; `data_manifest_hash` = null
     until P1) and `save_run_record(record, path)`.
   - `src/btmri/utils/show.py`: `python -m btmri.utils.show <json>…` pretty-prints run_id, timestamp, git hash and the `metrics` block
     (used by the Sub-Directors to verify results).
8. **Environment check:** `src/btmri/utils/env_check.py`, run as `python -m btmri.utils.env_check` → `reports/metrics/env_check.json`
   (use run_meta, run_id `P0-ENV-001`). Record: OS/WSL kernel, python, torch, CUDA, cuDNN, GPU name, compute capability, total VRAM,
   `torch.cuda.is_bf16_supported()`, CPU count, RAM total/available, disk free; versions of every allowed library; checks (each pass/fail + message):
   (a) CUDA matmul 4096² in fp32 and in autocast (bf16 if supported else fp16), with timing;
   (b) one forward+backward step of timm `efficientnet_b0` (pretrained=True, so weight download is tested) at batch 32 × 3 × 256 × 256 under autocast, with peak VRAM;
   (c) the same for timm `resnet50`;
   (d) smp `Unet("resnet34", encoder_weights="imagenet", classes=1)` at batch 8 × 3 × 256 × 256, with peak VRAM;
   (e) albumentations Compose applied to a random image + mask (same geometry check);
   (f) pytorch-grad-cam GradCAM on the resnet50 for one input (output shape check);
   (g) `~/.kaggle/kaggle.json` exists and has permissions 600 — check existence and mode ONLY, never read it;
   (h) `git config user.name` / `user.email` are set; `gh auth status` succeeds (report only).
   Any failed check → keep going, record it, and report it under RED FLAGS.
9. **Build tooling.** `Makefile` with targets `env-check` (step 8), `test` (`pytest -q`), and placeholders
   (echo "not yet implemented — phase N") for `data audit preprocess splits train-cls train-plane train-seg eval xai app reproduce`.
   `tests/test_smoke.py`: package imports; `set_seed` gives identical `torch.rand` twice; `build_run_record` contains every required field.
10. **Docs.** Create `docs/phases/PHASE_0_LOG.md` (what was done, interpreter chosen, packages installed, check results, problems) and a minimal
    `README.md` stub ("Work in progress — see docs/00_PROJECT_CHARTER.md"). Add a row `P0-ENV-001` to the "P0 — Environment" table in
    `docs/03_EXPERIMENTS.md` (model "—", conclusion = environment verdict).
11. **Run and commit.** Run `make env-check` and `make test`. Then `git add -A` and commit:
    "chore(p0): scaffold repo, install docs set, environment check"
    Do NOT tag (the Director decides after review).
12. **GitHub (private).** If `gh auth status` succeeds: `gh repo create brain-tumor-mri --private --source=. --remote=origin --push`,
    then print `git remote -v` and the repo URL. If `gh` is missing or not authenticated → do NOT try to log in or handle tokens;
    report it under OPEN QUESTIONS ("user must run `gh auth login` in the other terminal, then I push").

## SELF-CHECKS (all must hold before the SUMMARY)
- [ ] `git status` clean; `git log --oneline` shows 1 commit; no file > 10 MB tracked; `data/` and `models/` ignored.
- [ ] `ls docs docs/phases` shows every document in the right place; `_inbox/` is gone.
- [ ] Amendments A1–A6 each reported found/missing.
- [ ] torch version identical before and after installs (print both).
- [ ] `python -m btmri.utils.show reports/metrics/env_check.json` works.
- [ ] pytest passes.
- [ ] Pushed to private GitHub repo (or reason why not).

## OUTPUT
End with the SUMMARY block from CLAUDE.md §12. In KEY RESULTS list: interpreter path, torch/CUDA versions, GPU + capability,
bf16 support, peak VRAM for checks b/c/d, pass/fail of a–h, RAM visible to WSL, free disk, GitHub repo URL.
