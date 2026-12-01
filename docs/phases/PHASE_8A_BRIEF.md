# Phase 8a Brief: Engineering — CI, policy-as-code, container, signed-off release v1.1.0

**Window:** 2026-12-01 → 2026-12-03 23:59 (Cairo); hard stop for ACCEPT 2026-12-04 12:00 · **Sub-Director:** Sonnet 5.5, high effort
**Decisions:** D-022 (CI), D-023 (container), D-017, D-020, D-021 (+ A27: repo goes public), all outcome notes; CLAUDE.md L1–L9 + §3 exception A26
**Order change (Yahia, 2026-12-01):** report, slides and video (P8 items 1–3) wait until P8a is accepted. They restart Dec 4.

## Objective
Turn a reproducible research repo into one that **proves itself on every push**:
- CI runs the tests on a clean CPU machine.
- The project's own rules (test isolation, no data in git, numbers trace to JSON) are **enforced as code**.
- The released models are checked against a golden contract.
- A hardened, offline, CPU-only container of the app is built, smoke-tested, scanned and published with an SBOM and provenance.
- Release `v1.1.0` ties it together.
**No model, threshold or reported number changes in P8a.**

## Why it matters
- **For the project:** "it works on my laptop" becomes "it works on any clean machine, every time, and here is the log".
- **What stands out:** most ML repos have CI that runs a linter. Here, the CI enforces the **scientific** rules of the project:
  - test isolation (L1);
  - no hand-typed numbers;
  - checksummed weights;
  - an offline, privacy-preserving container.
  Examiners and recruiters see MLOps practice, not a template.
- **For the defense:** "How do you know a later change didn't silently break your results or leak test data?" → a CI check fails.

## Platform facts that shape the design (verified 2026-12-01)
- **Visibility (A27):** the repo becomes **public** in P8a, after the gate V1 passes. Actions on public repos with standard
  GitHub-hosted runners are free. While the repo is still private (before V1), the Free plan's 2,000 minutes/month apply,
  so keep runs lean anyway: CPU only, caching, `concurrency` cancel, and no Docker build for docs-only changes.
- **Container registry:** GHCR container storage and bandwidth are currently free. Publish to
  `ghcr.io/yahiaelgayarrr/brain-tumor-mri`; the package is made public together with the repo.
- **Public-repo features:** on Free/Pro, these work only on public repos, so they become **active** after V1 (not stubs):
  - GitHub **artifact attestations**;
  - **CodeQL** code scanning;
  - OpenSSF Scorecard;
  - branch rulesets.
  Workflows guard them with `if: ${{ !github.event.repository.private }}`, so nothing breaks if the flip is delayed.
- **Provenance and SBOM:** BuildKit attestations: set `provenance: mode=max` + `sbom: true` explicitly. **No secrets in build
  args** (they appear in provenance).
- **Supply chain:** in March 2026, attackers force-pushed 76 of 77 tags of `aquasecurity/trivy-action` and stole CI secrets.
  → **Every action is pinned to a full commit SHA**, workflows are audited with `zizmor`, and CI uses **no secrets at all**
  (weights are public on HF; GHCR uses the built-in `GITHUB_TOKEN`).

## Scope

### CI (D-022)
| ID | Item | Pass condition |
|---|---|---|
| C1 | **Test tiers.** pytest markers: `unit` (default; no data, no weights, no GPU), `models` (released weights, CPU), `data` (needs `data/`), `gpu`. Use `--strict-markers`. No test is deleted, skipped or weakened to make CI green; re-marking is listed test by test in the log | Counts per tier → `p8a_engineering.json`; all tiers still pass locally |
| C2 | **CPU environment, one source of truth.** A script derives `requirements/ci-cpu.txt` from the pinned `.venv` snapshot (exact versions) minus torch/torchvision/torchaudio/triton/`nvidia-*`, plus torch 2.15.0 / torchvision 0.29.2 **CPU** wheels from the PyTorch CPU index (A26). CI and the Dockerfile both use it. A drift check regenerates it and fails on any difference | `torch.__version__` base = 2.15.0, `torch.version.cuda is None`, other pins identical to `.venv` (test) |
| C3 | **`ci.yml`** on push/PR to `main`, jobs: **lint** (ruff), **policy** (C4), **tests** (unit tier, coverage, JUnit), **model-contract** (C5), **workflow-security** (zizmor + actionlint). Top-level `permissions: contents: read`; per-job timeouts; `concurrency` cancel-in-progress; `persist-credentials: false`; no `pull_request_target`; no secrets | All jobs green on `main`; job summary shows a results table |
| C4 | **Policy-as-code** (pytest module `tests/policy/` + scripts, runs in CI and `make ci`): (a) **L1 test-isolation lint**: references to `internal_test.csv`, `clean_test_t*.csv`, official-test paths or `--final` code paths are allowed only in an explicit allowlist (split creation, audit, `btmri.eval` gate, report); any new reference fails; changing the allowlist needs Director approval. (b) **Repo hygiene**: no tracked files under `data/`, `models/`, `logs/`; no `*.pt/*.pth/*.safetensors/*.ckpt`; no tracked file > 10 MB. (c) **Secrets scan**: gitleaks (pinned binary/action) over the full history. (d) **Claims integrity**: the existing RESULTS.md↔JSON test + `check_docs` (strict); paths that exist only locally (data, weights) are an explicit, listed category, not a silent skip. (e) **Decision references**: every `D-0xx` cited in code/docs exists in `02_DECISIONS.md` | Each check has a failing-case unit test (proves it can fail) |
| C5 | **Model contract** (CPU, no token): download released weights from HF at the pinned revision, verify sha256 (cache by `configs/models.yaml` hash). On **synthetic** deterministic inputs (generated in code; no dataset images in git, L1-safe): output schema, determinism (two runs identical), **golden JSON** within tolerance (probabilities atol 1e-3, mask Dice ≥ 0.99 vs golden, identical decisions and warnings), and guard behaviour (unreadable/blank input → error/warning; rotation check runs) | Golden file generated once on CPU and committed; CI reproduces it; max observed deviation reported |
| C6 | **Dependabot**: `github-actions`, `docker`, and the Python ecosystem matching the repo (pip or uv), weekly, grouped; **ignore torch/torchvision/torchaudio/triton/nvidia-***. Yahia merges, only after CI is green; the Builder never merges | Config valid; first PRs (if any) listed, not merged by the Builder |
| C7 | **Local parity**: `make ci` runs lint + policy + unit + model-contract exactly as CI does; `make lint`, `make policy` | Same pass/fail locally and in CI |

### Visibility gate (A27): before the repo goes public
**V1 Pre-publication gate.** All of these must pass before the flip; the gate log goes in PHASE_8A_LOG.
- (a) gitleaks over the **full git history**: 0 findings, or each one shown to be a false positive. If a real secret was ever
  committed → stop; Yahia revokes/rotates it first, and the Director decides whether history must be rewritten.
- (b) Hygiene over the **full history** (`git rev-list --objects --all`), not just HEAD: no data, weights, `kaggle.json`/tokens
  or files > 10 MB.
- (c) The docs contain no personal data beyond Yahia's public name/GitHub/HF handles.
- (d) `LICENSE` (MIT, code) + weights/data credit (CC BY 4.0, BRISC) + disclaimer in the README.
- (e) The README carries an **AI-assistance statement** (the Director/Sub-Director/Builder workflow with Claude; every decision
  is documented in `docs/`), in line with AMIT policy.
- (f) Yahia confirms that AMIT allows a public repo before grading. If unsure → keep private; everything else still works.

Then **Yahia** flips the repo himself (`gh repo edit --visibility public --accept-visibility-change-consequences` or the web
UI); the flip time is recorded. The GHCR package is made public after the first push.

**V2 After the flip** (Yahia, in the web UI, guided by the Sub-Director; screenshots inspected):
- a ruleset on `main` requiring the CI checks to pass;
- secret scanning + push protection on;
- Dependabot alerts on;
- private vulnerability reporting on;
- `SECURITY.md`.

### Container (D-023)
| ID | Item | Pass condition |
|---|---|---|
| K1 | **Multi-stage Dockerfile**: base images pinned by digest; builder stage installs `requirements/ci-cpu.txt` into `/opt/venv` (uv, bytecode compiled); **weights stage** downloads from HF at the pinned revision and **fails the build on any sha256 mismatch**; runtime = `python:3.11-slim` (digest) with the venv, `src/`, `app/`, `configs/`, weights, licence/NOTICE files; no compilers, no uv, no git in runtime; `.dockerignore` excludes data, models, logs, .git, .venv | Build passes from a clean clone |
| K2 | **Hardening**: non-root user uid 1000; `PORT` env (default 8501; 7860-ready for an HF Space later); Streamlit headless, usage stats off, file watcher off; `HEALTHCHECK` on `/_stcore/health` (no curl needed); runs with `--read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges` | Smoke test K5 runs with exactly these flags |
| K3 | **Offline by design**: `HF_HUB_OFFLINE=1`; no network at runtime; uploads processed in memory or `/tmp` only, never persisted. Privacy statement in docs: "the image you upload never leaves the container" | Smoke test passes with `--network none` |
| K4 | **Provenance surface**: OCI labels (title, description, source, revision, version, created from `SOURCE_DATE_EPOCH`, licenses `MIT AND CC-BY-4.0`) + `io.btmri.*` labels for model run IDs, HF revision and weight sha256. A CLI `about` command and an app "About this build" expander show the package version, git SHA, model run IDs + sha256, torch version, device and numerics (CPU fp32, D-021/A22 note) | Contract test: image labels = `configs/models.yaml` = `about` output |
| K5 | **Headless CLI + smoke script** `scripts/docker/smoke.sh` (used locally and in CI): (1) start with the K2 flags + `--network none`; (2) wait until healthy (timeout); (3) `predict --json` on the synthetic golden inputs → compare with the C5 golden; (4) assert uid ≠ 0; (5) record cold start, CPU latency, image size | All pass; numbers → `p8a_engineering.json` (local) and the CI job summary |
| K6 | **Size budget**: measure first; budget = measured + 10% (rounded up to 50 MB), enforced in CI | Recorded; enforced |
| K7 | **`docker.yml`**: PR → build + smoke (no push); `main` → push `:edge` + `:sha-<short>`; tag `v*` → `:1.1.0`, `:1.1`, `:latest`; buildx with the GHA cache; `sbom: true`, `provenance: mode=max`; **vulnerability scan** (Trivy or Grype, SHA-pinned, safe version) that fails on CRITICAL findings with a fix available; every ignored CVE gets a written reason in an ignore file; scan report as an artifact + summary. `packages: write` only in the push job. Path filter: docs-only changes don't build | Green on `main`; image + attestations visible in GHCR |
| K8 | **Release automation** on tag `v*`: GitHub Release with the image digest, the `docker pull`/`docker run` lines, the SBOM (SPDX JSON) and the scan report attached, and release notes from `docs/release/RELEASE_NOTES_v1.1.0.md` | Release `v1.1.0` created only after ACCEPT |
| K9 | **`compose.yaml`**: one service with the K2 flags, a memory limit and a healthcheck → `docker compose up` | Works locally |
| K10 | **Public-repo jobs** (guarded by `if: ${{ !github.event.repository.private }}`): CodeQL (Python + Actions), GitHub artifact attestation of the image (`actions/attest`/`attest-build-provenance`, pushed to GHCR) verified with `gh attestation verify oci://… -R Yahiaelgayarrr/brain-tumor-mri`, OpenSSF Scorecard (badge in the README) | Active after V1; CodeQL clean or each alert triaged; attestation verifies |
| K11 | **Science unchanged**: after all code changes, re-run the released-weights **val** parity check on GPU locally (the P7 R4 val step, fold-0 val only) | Exact equality as in P7 (0 differences) |
| K12 | *(should)* **Container CPU vs documented CPU behaviour**: run the container CLI on fold-0 **val** images (read-only mount) and compare with the P6 CPU-fp32 behaviour (decision differences vs GPU, D-021/A22). Val only, never test | Matches the documented CPU numbers, or the difference is explained |

### Docs
- `docs/ENGINEERING.md`:
  - a Mermaid diagram of the pipeline;
  - the **"rule → automated check" table** (L1 → isolation lint; "no data/models/secrets in git" → hygiene + gitleaks;
    D-017 → claims integrity; D-021 → sha256 + model contract; A26 → CPU-env check);
  - how to run everything locally;
  - minutes budget per run;
  - the public-repo security features (attestations, CodeQL, Scorecard, rulesets) and how to verify an image.
- README:
  - badges (CI, Docker, licence, HF model);
  - a "Run with Docker" section (pull / build / compose);
  - fix `make archive REF=v1.0` → `REF=v1.0.1`, and use `v1.1.0` after release.
- `docs/release/RELEASE_NOTES_v1.1.0.md`.
- `06_RUBRIC_MAP.md`: a new "Engineering (extra)" section with an evidence row per C/K item.
- `PHASE_8A_LOG.md`, `PHASE_8A_REPORT.md`.
- DEFENSE: concepts + 8–12 Q&As:
  - CI vs CD;
  - why CPU in CI;
  - policy-as-code;
  - golden tests;
  - SBOM;
  - provenance;
  - SHA pinning and the 2026 Trivy incident;
  - non-root/read-only/offline;
  - why the image is CPU-only;
  - why the repo went public only after a history-wide secret and data scan.
- GLOSSARY terms.

## Out of scope
- Any model change, retrain, new threshold or new reported number.
- Any test-set access: container and contract tests use synthetic inputs, and K12 uses val only.
- GPU image (Blackwell needs a CUDA ≥ 12.8 base and the NVIDIA container toolkit; deferred).
- HF Space deployment (P8b; the image is already Space-ready via `PORT`).
- Flipping visibility before V1 passes (A27: Yahia flips, only after the gate).

## Required outputs
- `.github/workflows/{ci.yml,docker.yml,release.yml,public-only.yml}`, `.github/dependabot.yml`, `.github/zizmor.yml` (if needed).
- `Dockerfile`, `.dockerignore`, `compose.yaml`, `scripts/docker/smoke.sh`, `scripts/ci/*`, `requirements/ci-cpu.txt`.
- `tests/policy/*`, contract tests + `tests/golden/*.json`, pytest markers config.
- CLI (`predict`, `about`), app "About this build".
- `reports/metrics/p8a_engineering.json`: test counts per tier, coverage %, CI wall time per job, image size, budget, cold start, CPU
  latency in the container, golden max deviation, scan summary, minutes per full run.
- The docs listed above.

## Acceptance criteria
- [ ] V1 gate passed before the flip; repo public (or kept private with a recorded reason); V2 settings shown.
- [ ] C1–C7 and K1–K11 pass (K12 done or explicitly cut).
- [ ] CI green on `main` with no secrets used. Every action SHA-pinned; zizmor clean or each ignore justified.
- [ ] Each policy check has a test proving it fails on a bad case.
- [ ] Container smoke passes with `--network none --read-only --cap-drop ALL`, non-root. Weights sha256 verified at build.
- [ ] Image pushed to GHCR with SBOM + max provenance; vulnerability scan has no unexplained CRITICAL with a fix.
- [ ] GPU val parity unchanged (K11). Full local test suite green (all tiers).
- [ ] Docs updated. `v1.1.0` is tagged and released **only after the Director's ACCEPT**.

## Time plan (≈ 1.5–2 working days)
1. Audit + tiers + CPU env (3 h).
2. Ruff + policy checks (3 h).
2b. V1 gate + flip public (1 h, Yahia flips).
3. `ci.yml` + first green run (2 h).
4. CLI/about + golden contract (3 h).
5. Dockerfile + smoke + measurements (4 h).
6. `docker.yml` + release + scan + public-only jobs (3 h).
7. Docs + report (2 h).

**Cut order if short:** K12 → Scorecard → K9 → C6 → coverage summary.
**Never cut:** V1 (if going public), C2, C4 (a–c), C5, K1–K5, SHA pinning, K11.

## Builder effort guidance
- **high:** C2/C5, K1/K5, the L1 lint.
- **medium:** everything else.
- **low:** docs.
