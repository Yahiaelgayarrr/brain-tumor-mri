# Phase 8a report — engineering: CI, policy-as-code, container, release preparation

Brief: `PHASE_8A_BRIEF.md`. Decisions: D-022, D-023, D-021, D-017; A26, A27. Log: `PHASE_8A_LOG.md`. State: **ready for the
Director's review**; `v1.1.0` is not tagged and not released.

## 1. What the phase added
The repository checks itself on every pull request (tests on a clean CPU machine, the project's rules as code, a model
contract), and CI publishes a hardened, offline, CPU-only container with an SBOM, provenance and an attestation. No model,
threshold or reported result changed. Overview and diagram: `docs/ENGINEERING.md`.

## 2. Acceptance checklist (Brief)
| criterion | state | evidence |
|---|---|---|
| V1 gate before the flip; repository public; V2 settings | Met, with a note: V1 item (c) was accepted by the owner rather than passed as measured; V2 settings were read through the API, no screenshot is in the repository | log P8a.2b, P8a.3, P8a.4; `reports/metrics/p8a_engineering.json` → v1_gate, p8a3_ci.v2_settings, p8a4_v2_ruleset |
| C1–C7 | Met | rubric rows C1–C7 |
| K1–K6, K9 | Met | rubric rows |
| K7 | Met for pull request and `main`; the `v*` tag path has not run (no tag) | `reports/metrics/p8a_engineering.json` → p8a6_runs, p8a7_main_runs |
| K8 | **Open until ACCEPT**: workflow, tag guard, asset scripts and notes are in place and unit-tested; no dry run and no release has run on GitHub | `.github/workflows/release.yml`; p8a7_main_runs.release_workflow_runs |
| K10 | Met: CodeQL and Scorecard ran on `main`, attestation verifies; alerts have triage **proposals**, none decided or dismissed | p8a7_code_scanning, p8a7_attestation |
| K11 | Met, exact | `reports/metrics/p8a_k11_parity.json` |
| K12 (should) | Done | `reports/metrics/p8a_k12_container_cpu.json` |
| CI green on `main`, no secrets; actions SHA-pinned; zizmor clean or justified | Met (one ignore with its reason in `docker.yml`) | p8a7_main_runs; p8a6_actions; `make workflow-lint` |
| each policy check has a failing-case test | Met | `tests/policy/` |
| smoke with `--network none --read-only --cap-drop ALL`, non-root; weights verified at build | Met | p8a5_container, p8a7_main_image |
| image in GHCR with SBOM and max provenance; no unexplained Critical with a fix | Met (two narrow, expiring ignores) | p8a7_published_image, p8a7_sbom_provenance, `configs/docker/grype-ignore.yaml` |
| GPU validation parity unchanged; full local suite green | Met | K11; p8a7_summary.full_suite_local |
| docs updated; `v1.1.0` only after ACCEPT | Docs in this pull request; **no tag** | this report |

## 3. Key numbers
| quantity | value | source |
|---|---|---|
| tests: unit / models / data / gpu | 1087 / 42 / 132 / 7 | `p8a_engineering.json` → p8a7_summary.test_tiers |
| full local suite: passed / failed / skipped | 1248 / 0 / 0 | p8a7_summary.full_suite_local |
| line coverage, unit tier (%) | 38.7 | p8a7_summary.coverage |
| runner minutes, full pull-request run | 19.3 | p8a7_summary.runner_minutes_pull_request |
| runner minutes, first `main` run with a push | 24.5 | p8a7_summary.runner_minutes_main |
| CI job wall times on `main` (s) | workflow-security 25, model-contract 79, tests 323, policy 58, lint 30, all-green 3, build, smoke, scan 616, push to GHCR 137, Scorecard 45, CodeQL (actions) 57, CodeQL (python) 97 | p8a7_summary.ci_job_seconds_main |
| image size, laptop / CI (bytes) | 2,385,731,584 / 2,264,084,072 | p8a7_summary.container_local, container_ci_main |
| size budget (bytes) | 2,500,000,000 | p8a7_summary.image_budget_bytes |
| healthy after start, laptop / CI (s) | 6.0 / 5.5 | same keys |
| `btmri predict` in the container, median wall, laptop / CI (ms) | 6028.9 / 6244.6 | same keys |
| golden file, largest probability difference (container, CI) | 5.96e-06 | p8a7_summary.container_ci_main |
| scan: findings / Critical / Critical ignored (CI) | 403 / 2 / 2 | p8a7_summary.scan_ci_main |
| K11: exact comparisons / differences / max abs difference | 5 of 5 / 0 / 0.0 | `p8a_k11_parity.json` |
| K12: decisions equal to GPU / documented | 780 of 784 / 780 | `p8a_k12_container_cpu.json` |
| pushed image (first `main` build) | `sha256:0a77134409816f224231f50f1a824a1b7729cdb0926644ac5fd110036f080e01` | p8a7_published_image |

## 4. Local decisions
Listed per task in `PHASE_8A_LOG.md`. The ones that change how something is read: budget measure = layer sum, enforced on the
CI figure (P8a.5, P8a.7); runtime requirements by a root list with one cut edge, torch → setuptools (P8a.5); Grype as a pinned
binary with its own gate and narrow expiring ignores (P8a.6); `BTMRI_ROOT` (P8a.5); engineering pages generated from templates
(P8a.7); K12 on the P8a.6 image (P8a.7).

## 5. Red flags and limitations
- No accuracy was computed in this phase; L8 does not apply. No test set was opened for the phase's own checks (the full suite
  runs the existing isolation tests that read split lists, as every `make test` does).
- The local image was not rebuilt after the version bump; the pull request's container job is the first check of 1.1.0.
- CPU-only, amd64-only image; CPU fp32 differs from the reported GPU bf16 for borderline images.
- Two Critical findings are ignored until 2027-01-01; the scan database changes daily, so a green run can turn red.
- The isolation lint reads text: a split name built at run time is not seen.
- The public provenance holds commit e-mail addresses (log, P8a.7).

## 6. Open items
1. After the merge: check the `main` Docker run (first 1.1.0 `:edge` image).
2. Release dry run: Actions → Release → Run workflow, tag `v1.1.0`, the new `:edge` digest, `dry_run` true.
3. Director's ACCEPT, then the tag `v1.1.0` (it creates the release).
4. Decide the code-scanning alerts below.
5. `SECURITY.md` still says reporting is enabled "when the repository becomes public" and mentions the image "once published".
6. `ci.yml` uv 0.13.7 against 0.13.12 in the Dockerfile.
7. After a fixed opencv wheel exists: bump, rebuild, K11 again, delete the two ignores (`docs/DOCKER.md`).
8. Carried from P8a.3, not rechecked: the model card on Hugging Face has the old "private repository" sentence.

## 7. Code-scanning alerts (proposals only)
| # | tool | check | score | severity | state | triage proposal | reason |
|---|---|---|---|---|---|---|---|
| 1 | Scorecard | Branch-Protection | 4 | high | open | accept with reason | One-person project: nobody else can approve, so required approvals, code-owner review and last-push approval would block every merge. The ruleset already requires a pull request and the `all-green` check. |
| 2 | Scorecard | Security-Policy | 4 | medium | open | fix now (small) | SECURITY.md exists but Scorecard finds no linked content. Add the link to GitHub private vulnerability reporting to SECURITY.md. |
| 3 | Scorecard | SAST | 8 | medium | open | accept, resolves with time | CodeQL started with P8a.6; older commits among the last 30 were never analysed. |
| 4 | Scorecard | Fuzzing | 0 | medium | open | accept with reason | Research demo with a narrow image input; fuzzing is out of scope for P8a. |
| 5 | Scorecard | Maintained | 0 | high | open | accept, resolves with time | The repository is younger than 90 days. |
| 6 | Scorecard | Code-Review | 0 | high | open | accept with reason | One-person project: there is no second reviewer to approve a change. |
| 7 | Scorecard | CII-Best-Practices | 0 | low | open | later | The OpenSSF Best Practices badge needs a manual questionnaire. |
| 8 | CodeQL | py/clear-text-storage-sensitive-data (`src/btmri/audit/probes_p2_docs.py`:396) | - | high | open | accept (false positive) | The 'private data' source is the variable `cvv` in src/btmri/audit/probes_p2_docs.py (cross-validation values), which the name heuristic reads as a card security code. The sink writes balanced-accuracy numbers to a Markdown audit document. Option: rename the variable in a later task, or dismiss as false positive. |
