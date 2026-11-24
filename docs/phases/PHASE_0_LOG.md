# PHASE 0 LOG

## 2026-11-24 — P0.1 Scaffold the repository
**Done**
- Location check: `/home/yahia/projects/brain-tumor-mri` (WSL fs), 899 GB free, 23 GB RAM, 20 CPUs.
- All 14 inbox files present; moved byte-for-byte into place (CLAUDE.md → root, docs → `docs/`, phase files → `docs/phases/`, `P0_PROMPT.md` → `docs/phases/PHASE_0_PROMPT.md`); `_inbox/` removed.
- `git init -b main`, folder layout with `.gitkeep`, `.gitignore`.
- Amendments A1–A6 verified by grep: all found.
- Python package skeleton (`btmri`, src layout), `utils/{seed,paths,run_meta,show,env_check}.py`, `Makefile`, `tests/test_smoke.py`, `README.md`.

**Interpreter / environment**
- No interpreter with CUDA torch existed for this project (system python3 has no torch/pip). The only CUDA torch was in another project's venv (`~/projects/raff/.venv`); I stopped and asked (QUESTION block).
- Director chose option C (amendment A7): dedicated `.venv` (Python 3.11, uv). raff's venv was read only for versions (torch 2.15.0, torchvision 0.29.2; no torchaudio there, so not installed).
- Installed from `https://download.pytorch.org/whl/cu132`: torch 2.15.0+cu132, torchvision 0.29.2+cu132. Version before the other installs = after: 2.15.0+cu132 (torch/torchvision unchanged; dry-run showed no torch in the plan).
- Other libraries installed from `requirements.txt` (versions in `reports/env/pip_freeze.txt` and `env_check.json`). `.venv` size ≈ 6.1 GB.
- Amendment A7 applied verbatim to `CLAUDE.md` §3, `docs/02_DECISIONS.md` (D-002) and `docs/DIRECTOR_STATE.md` §5.

**Environment check** (`reports/metrics/env_check.json`, run `P0-ENV-001`): checks a–h all passed. GPU RTX 5070 Laptop, capability 12.0, 7.93 GiB VRAM, bf16 supported, autocast dtype bf16.

**Local choices / notes**
- Compute-capability check (e) uses a flip + 15° affine and requires image/mask overlap > 0.9.
- Check (a): bf16 autocast matmul timing was slower than fp32 (includes cast overhead on a single op); not a failure — real models use autocast on convs/linears. Check (b) first step includes cuDNN warm-up so its `step_s` is large.
- `env_check.json` was produced before the first commit, so `git_hash` is null and `git_dirty` true in that file.

**Problems / fixes**
- Interpreter blocker (above) resolved by A7.

## 2026-11-24 — P0.2 Director review: ACCEPTED
- Director accepted P0 (commit 3824139). Tag `p0` created.
- `make env-check` re-run on the committed tree: `reports/metrics/env_check.json` now has git_hash 3824139, git_dirty false; all checks a–h pass.
- Director edits applied verbatim to `docs/01_PLAN.md` and `docs/DIRECTOR_STATE.md`.
