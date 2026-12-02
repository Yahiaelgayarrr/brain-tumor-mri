<!-- generated from docs/templates/ENGINEERING.md.tmpl by `make public-docs`; edit the template, not this file -->
# Engineering: CI, policy-as-code, container, supply chain

> **Research prototype for education. Not a medical device. Not for diagnosis or treatment decisions.**

Phase 8a (D-022, D-023). No model, threshold or reported result was changed by it: the released weights still reproduce the
saved validation outputs exactly (see "Science unchanged"). Every number on this page is filled from a committed file; the
collected ones are in `reports/metrics/p8a_engineering.json` (key `p8a7_summary` unless another key is named).

## The pipeline

```mermaid
flowchart TD
    A[commit on a branch] --> B[pull request to main]
    B --> C[CI: lint, policy and secrets, unit tests, model contract, workflow security]
    B --> D[Docker: build, smoke test with no network, vulnerability scan]
    B --> E[Public checks: CodeQL for Python and Actions]
    C --> F[all-green: required by the ruleset]
    F --> G[merge by the owner]
    D --> G
    E --> G
    G --> H[main: build, smoke, scan again]
    H --> I[push to GHCR: edge and sha tags, SPDX SBOM, max provenance]
    I --> J[GitHub artifact attestation of the digest]
    G --> K[Scorecard on main]
    G --> L[tag vX.Y.Z after acceptance]
    L --> M[tag guard: tag equals v plus the package version]
    M --> N[push version and latest tags, attest]
    N --> O[GitHub Release: digest, SBOM, scan report, notes]
```

CI (continuous integration) checks every change on a clean machine. CD (continuous delivery) turns a change that passed into
a published, labelled image. Only the `all-green` check is required by the ruleset; the Docker and public checks are read by
the owner before merging.

## Rules and the check that enforces each

| rule of the project | automated check | where it runs |
|---|---|---|
| L1: test sets never influence training, selection or thresholds | **isolation lint**: every reference to a test split must be in an allowlist with a reason (`scripts/ci/policy/policy_l1.py`, `configs/policy/l1_allowlist.yaml`) | `make policy`, CI job `policy` |
| no data, weights or large files in git | **hygiene** over tracked files (`policy_hygiene.py`); full history on demand (`make history-scan`) | `make policy`, CI job `policy` |
| no secrets in git | **gitleaks** over the full history, image pinned by digest (`policy_secrets.py`) | `make secrets-scan`, CI job `policy` |
| D-017: reported numbers trace to a JSON file | **claims integrity**: `docs/RESULTS.md` against its JSON, and `check_docs` strict (`policy_claims.py`); generated pages equal a fresh rendering | `make policy`, unit tests |
| decisions cited in code and docs exist | **decision references** (`policy_decisions.py`) | `make policy`, CI job `policy` |
| D-021: the released weights are the evaluated ones | **sha256** of every file against `configs/models.yaml`, and the **model contract**: synthetic inputs against `tests/golden/contract_v1.json` | CI job `model-contract`, image build (weights stage) |
| A26: CI and the image use the CPU build of the same versions | **CPU environment check**: drift between `requirements/ci-cpu.txt` and the `.venv` snapshot (`check_ci_requirements.py`) and, on the runner, no CUDA in torch (`check_cpu_env.py`) | `make ci-env`; CI setup of every Python job |
| workflows are safe | **zizmor** and **actionlint**; every action pinned to a full commit SHA | `make workflow-lint`, CI job `workflow-security` |
| the container is hardened and offline | **smoke test**: no network, read-only root, no capabilities, non-root, golden file, labels, contents, size budget; Dockerfile policy (`policy_dockerfile.py`) | `make docker-smoke`, `docker.yml` |
| no Critical vulnerability with a fix is shipped unexplained | **pinned Grype scan** with narrow, expiring ignore entries (`policy_grype_ignore.py`) | `make docker-scan`, `docker.yml` |
| a release tag matches the package | **tag guard** (`scripts/ci/check_release_tag.py`) | `docker.yml` on `v*` tags |

Each policy check has a test that shows it can fail.

## Tests

Tiers say what a test needs: `unit` (nothing), `models` (released weights, CPU), `data` (the dataset), `gpu`.

| tier | tests (a test with two needs is counted in both) |
|---|---|
| unit | 1087 |
| models | 42 |
| data | 132 |
| gpu | 7 |
| all, each once | 1248 |

Full local suite on the laptop (all tiers): 1248 passed,
0 failed,
0 skipped. Line coverage of the `btmri` package by the unit
tier: 38.7 percent. Coverage is reported, not gated; much of the
package is training and audit code that the unit tier does not run.

## Run everything locally

Needs the project environment (README, quick start). The secret scan, one policy test and all container targets need Docker.

```bash
make ci              # ci-env, lint, policy, secrets-scan, workflow-lint, unit tests, model contract: the CI jobs
make contract        # download missing released files, verify sha256, run the weights-only tests and the golden file
make docker-ci       # build from HEAD, BuildKit checks, smoke test, vulnerability scan
make docker-smoke    # smoke test only, on an image already built
docker compose up -d # the app with the hardening flags; docker compose down
```

## Minutes per run

GitHub-hosted runner time, summed over the jobs. The repository is public, and standard GitHub-hosted runners are free for
public repositories (Phase 8a brief, platform facts, verified 2026-12-01).

| run | CI | Docker | public checks | total (minutes) |
|---|---|---|---|---|
| full pull-request run (`p8a6_runs`) | 7.8 | 9.5 | 2.0 | **19.3** |
| first push to `main` with an image push (`p8a7_main_runs`) | 8.6 | 12.6 | 3.3 | **24.5** |

A docs-only change does not build the image (path filter of `docker.yml`).

## Container measurements

The laptop column was measured in P8a.6 on the image built from commit
`9b1dd941b0acc841e9971886fa1660c0845efbae`; it was not rebuilt on the laptop for the version bump.
The runner column is the first `main` build.

| measure | laptop | CI runner (`main`) |
|---|---|---|
| image size, sum of layer sizes (bytes) | 2,385,731,584 | 2,264,084,072 |
| start to Docker `healthy` (s) | 6.0 | 5.5 |
| `btmri predict`, whole command, median (ms) | 6028.9 | 6244.6 |
| the same, 95th percentile (ms) | 6215.9 | 6408.0 |
| golden file: largest probability difference | 0.0 | 5.958816810786027e-06 |
| golden file: smallest mask Dice | 1.0 | 1.0 |
| vulnerability findings (all severities) | 403 | 403 |
| Critical found / of these ignored with a reason | 2 / 2 | 2 / 2 |

Size budget, enforced in CI: 2,500,000,000 bytes
(`configs/docker_budget.yaml`: the CI figure plus a margin). The laptop and the runner report sizes that differ by a few
percent for the same layers, so the CI figure is the one the budget is derived from.

## Science unchanged

After all code changes of the phase the released weights were run again on the GPU over the fold-0 validation images, with
the Phase 7 comparison (`btmri.report.repro_weights --val-only`):
5 of 5
comparisons exact, 0 differences, largest absolute difference
0.0 (`reports/metrics/p8a_k11_parity.json`). No test set was opened.

The CPU container was run on the same 784 validation images:
780 decisions equal the saved GPU decisions, the Phase 6 CPU run
recorded 780
(`reports/metrics/p8a_k12_container_cpu.json`).

## Security features of the public repository

States as read from the GitHub API on the dates of the named keys; the settings were switched on by the owner.

| feature | state | evidence |
|---|---|---|
| ruleset on `main`: pull request and `all-green` required, no force-push, no deletion, no bypass | active | `p8a4_v2_ruleset` |
| secret scanning | enabled | `p8a3_ci` → v2_settings |
| push protection | enabled | `p8a3_ci` → v2_settings |
| private vulnerability reporting, `SECURITY.md` | on: True | `p8a3_ci` → v2_settings |
| Dependabot alerts | on: True; open now: 0 | `p8a3_ci`, `p8a7_code_scanning` |
| Dependabot security updates | disabled | `p8a3_ci` → v2_settings |
| Dependabot version updates (Actions, Python, Docker; weekly) | configured | `.github/dependabot.yml` |
| CodeQL (Python and Actions) | runs on pull requests and `main`; open alerts: 1 | `p8a7_code_scanning` |
| OpenSSF Scorecard | runs on `main` and weekly; open alerts: 7 | `p8a7_code_scanning` |
| image SBOM, provenance and attestation | SPDX-2.3 SBOM; provenance mode=max; attestation verified | `p8a7_sbom_provenance`, `p8a7_attestation` |

Every open alert is listed with a triage proposal in `p8a7_code_scanning` → alerts and in `docs/phases/PHASE_8A_LOG.md`.
None was dismissed.

**What the public provenance contains.** With `mode=max` the provenance of the image records the build arguments and the
GitHub event that started the build, including the commit authors' names and addresses (the same ones that the public git
history holds). It holds no token. Never pass a secret as a build argument.

## How to verify an image

Pull by digest, so that you check exactly what you run. The first published `main` build (commit
`9af7212e53d70028954d618e11372368482f6879`) has the index digest
`sha256:0a77134409816f224231f50f1a824a1b7729cdb0926644ac5fd110036f080e01`; a release states its own digest.

```bash
IMAGE=ghcr.io/yahiaelgayarrr/brain-tumor-mri
DIGEST=sha256:0a77134409816f224231f50f1a824a1b7729cdb0926644ac5fd110036f080e01
docker pull $IMAGE@$DIGEST

# 1. the GitHub attestation: built by this repository's docker.yml on a GitHub-hosted runner
gh attestation verify oci://$IMAGE@$DIGEST -R Yahiaelgayarrr/brain-tumor-mri

# 2. the manifest list: the image and its attestation manifest (SBOM and provenance)
docker buildx imagetools inspect $IMAGE@$DIGEST

# 3. what the build says about itself, with the hardening flags and no network
docker run --rm --network none --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges $IMAGE@$DIGEST btmri about
```

To print the SPDX SBOM (what is inside) and the max-mode provenance (how it was built), use the two `--format` commands in
[DOCKER.md, Verify an image you pulled](DOCKER.md#verify-an-image-you-pulled).

The signer of the attestation is `docker.yml` of this repository at the ref that built it
(`p8a7_attestation`: `https://github.com/Yahiaelgayarrr/brain-tumor-mri/.github/workflows/docker.yml@refs/heads/main`). `btmri about` prints the commit,
the model run IDs and the weight checksums; they must equal `configs/models.yaml`.

Known findings of the image scan and their conditions: [DOCKER.md, Known findings](DOCKER.md#known-findings).
