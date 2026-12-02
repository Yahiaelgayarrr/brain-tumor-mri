# Container image (P8a.5, D-023)

A CPU-only image of the released app and command line. It is built from committed files, carries the checksummed weights,
runs as an unprivileged user, and needs no network at run time. **Research prototype for education. Not a medical device. Not
for diagnosis or treatment decisions.**

Platform: **linux/amd64 only.** The base image is pinned to one platform digest family and the pinned wheels (PyTorch CPU
build) were resolved for x86-64 Linux. arm64 (Apple silicon, Raspberry Pi) is not supported and is not tested.

The numbers quoted below (size, start time, latency, agreement with the golden file) are not typed here: they are in
`reports/metrics/p8a_engineering.json` under the keys `p8a5_*` (named in each section). The log with the commands is
`docs/phases/PHASE_8A_LOG.md`.

## Build

```bash
make docker-build                      # = scripts/docker/build.sh btmri:local
make docker-check                      # BuildKit build checks (`docker buildx build --check`), no build
```

`build.sh` sends `git archive HEAD` to `docker build` on standard input, so only **committed** files can end up in the image
(a clean-clone build, with no temporary directory). Uncommitted edits are not in it; the script says so. The OCI and
`io.btmri.*` labels are produced by `scripts/docker/labels.py` from `pyproject.toml`, `configs/models.yaml`,
`configs/models_hf.yaml` and the golden file, and the commit SHA and its time (`SOURCE_DATE_EPOCH`) are passed in. Nothing is
typed into the Dockerfile.

Stages (`Dockerfile`):

| stage | what it does |
|---|---|
| `uv` | the installer, copied into the builder only (pinned by tag and digest) |
| `base` | `python:3.11-slim` pinned by tag and digest; the runtime starts from the same image |
| `builder` | `/opt/venv` from `requirements/runtime-cpu.txt` with `--require-hashes` (no `--no-deps`: a package missing from the closure fails the build), then the `btmri` package, non-editable. The build backend (setuptools) is installed from the same hashed pins, used and removed |
| `weights` | `scripts/download_models.py --source hf` at the pinned Hugging Face revision; **any sha256 mismatch fails the build** |
| `runtime` | `base` + the venv, `app/streamlit_app.py`, `configs/*.yaml`, the weights, ten metrics JSON files, `LICENSE`, `NOTICE`; user 1000; no compiler, no `uv`, no `git`; pip, setuptools and wheel removed from the system Python |

Package lists: `requirements/runtime-cpu.txt` is generated from `requirements/ci-cpu.txt` by
`scripts/ci/gen_ci_requirements.py` and the root list `configs/ci/runtime_roots.yaml` (a written reason per root); it has the
same pins and hashes as `ci-cpu.txt` and is drift-checked (`make ci-env`). Counts: `p8a5_requirements`.

The build context. `.dockerignore` is an allowlist (it starts with `*`) and protects `docker build .` and `docker compose`.
A context sent as a tar archive on standard input (the `build.sh` route) **ignores `.dockerignore`**, so the Dockerfile also
names the ten metrics files one by one instead of copying a folder; a test keeps the two lists equal. The image-contents check
(below) reads what the image actually holds.

## Run, with the hardening flags

```bash
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
           -p 127.0.0.1:8501:8501 btmri:local          # make docker-run
```

Open http://localhost:8501. The same flags with **no network at all** (the smoke test runs this way):

```bash
docker run -d --name btmri --network none --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges btmri:local
docker exec btmri btmri about
docker exec -i btmri sh -c 'cat > /tmp/slice.png' < my_slice.png && docker exec btmri btmri predict /tmp/slice.png --json
```

`--network none` and a published port exclude each other (a port needs a bridge network), so the browser route and the strict
no-network route are two different runs. The app makes no outbound call in either: `HF_HUB_OFFLINE=1`, no usage statistics,
no file watcher, the weights are inside the image.

Environment (all set in the image): `PORT` (default 8501; an HF Space would use 7860), `BTMRI_ROOT=/app`,
`BTMRI_MODELS_DIR=/app/models`, `BTMRI_GIT_SHA` (from the build argument `GIT_SHA`), `HOME=/tmp`, caches under `/tmp`.
Only `/tmp` is writable; `/app` is read-only for the user.

## Compose

```bash
docker compose up -d --build      # service `app`, port published on 127.0.0.1 only
docker compose down
make docker-compose-check         # up, wait healthy, check loopback-only and HTTP 200, down (p8a5_compose)
```

`compose.yaml` sets `read_only`, `tmpfs: /tmp`, `cap_drop: ALL`, `no-new-privileges`, a memory limit, and inherits the image's
healthcheck.

## What the image says about itself

`btmri about --json` inside the container, the image labels (`docker image inspect --format '{{json .Config.Labels}}' IMAGE`)
and `configs/models.yaml` + `configs/models_hf.yaml` must agree; the smoke test compares them (`scripts/docker/check_labels.py`).

| label | value comes from |
|---|---|
| `org.opencontainers.image.title`, `.description`, `.source`, `.url`, `.documentation` | `pyproject.toml`, `configs/models.yaml` (`repo`) |
| `org.opencontainers.image.revision` | the full commit SHA of the build |
| `org.opencontainers.image.version` | `pyproject.toml` (CI will pass the release tag) |
| `org.opencontainers.image.created` | `SOURCE_DATE_EPOCH` (commit time), UTC |
| `org.opencontainers.image.licenses` | `MIT AND CC-BY-4.0` (code; weights and data) |
| `io.btmri.release`, `io.btmri.hf.repo`, `io.btmri.hf.revision` | `configs/models.yaml`, `configs/models_hf.yaml` |
| `io.btmri.model.<role>.run_id`, `io.btmri.model.<role>.sha256` | `configs/models.yaml` (sha256 of `best.pt`) |
| `io.btmri.golden.sha256` | sha256 of `tests/golden/contract_v1.json` |

The values of this build are in `p8a5_container.labels`.

## Privacy

**The image you upload never leaves the container.** Basis: (1) no outbound traffic is needed, and none is possible when it
runs with `--network none` (the smoke test shows a connection attempt failing); (2) the app code has no network call and
`HF_HUB_OFFLINE=1`; (3) Streamlit keeps an uploaded file in the server process's memory (its default upload manager is in
memory) and the app reads it with `getvalue()`; nothing is written to disk by the app, and the root file system is read-only
apart from `/tmp`; (4) no telemetry (`STREAMLIT_BROWSER_GATHER_USAGE_STATS=false`). It is still a research demo: do not upload
real patient data to any copy you do not control.

## What the smoke test proves

`make docker-smoke` (`scripts/docker/smoke.sh`) runs the image with exactly the flags above plus `--network none` and the
golden file mounted read-only. It fails on any of these:

1. not `healthy` within the timeout (the cold start is recorded: `p8a5_container.cold_start`);
2. user id 0, any effective capability, `NoNewPrivs` not 1, a write to `/app` that works, `/tmp` not writable, or an outbound
   connection that succeeds (`p8a5_container.hardening`);
3. the labels, `btmri about --json` and the configuration files disagreeing;
4. the app script raising under Streamlit's `AppTest`, or its "About this build" text differing from `btmri about`;
5. `btmri predict --json --mask-rle` on the synthetic golden inputs differing from `tests/golden/contract_v1.json` by the same
   rule as the CI model contract (`python -m btmri.contract.check` calls `btmri.contract.golden.compare_case`: probabilities
   within atol, mask Dice at least the limit, decisions, warnings and guard flags identical) (`p8a5_container.golden`);
6. the image holding anything outside the allowlisted `/app` layout, split or data files, credentials, pip/setuptools/wheel,
   compilers, `git` or `uv` (`scripts/docker/check_image_contents.py`);
7. the size exceeding the budget in `configs/docker_budget.yaml` (`p8a5_image`).

It also records CPU latency (`p8a5_container.latency_cpu`). It does **not** show that the numbers are right for MRI: the
inputs are generated shapes, not scans, and the accuracy figures come from the evaluation phases.

Negative proof of the weights gate: `make docker-negative` builds only the `weights` stage from a copy of `HEAD` in which one hex
digit of one sha256 in `configs/models.yaml` is changed; the build must fail with the "does not match its sha256" message
(`p8a5_negative_weights_check`).

## Size budget

`configs/docker_budget.yaml` holds the measured size, the date and the derivation (measured + 10 %, rounded up to the next
50 MB). The measure is the **sum of the uncompressed layer sizes** (`docker history --human=false`), not
`docker image inspect --format '{{.Size}}'`: with the containerd image store that number also counts the compressed blobs, with the
classic overlay2 store it does not, so a budget on it would mean different things on a laptop and on a CI runner. The layer sum is
closer but not identical on both: the laptop and the CI runner differ by about 5 % on the same layers (`p8a6_image_local`,
`p8a6_image_ci`). The **enforced** figure is the CI layer sum: since P8a.7 the budget is derived from it (2,264,084,071 bytes + 10 %,
rounded up to the next 50 MB = 2,500,000,000 bytes). Both numbers of the first measurement are recorded in `p8a5_image`. Nothing was stripped from the installed packages to make the image smaller. The CI job that
enforces the budget is `build, smoke, scan` in `docker.yml` (P8a.6).

## CI, tags and how to verify an image

Two workflows (`.github/workflows/`), both with a read-only default token, every action pinned to a full commit SHA, and no
repository secret (only the built-in `GITHUB_TOKEN`). Images are pushed **by CI only**, never from a laptop. The numbers of a run
(size, start time, latency, scan counts, minutes) are in `reports/metrics/p8a_engineering.json` under `p8a6_*`; nothing is typed here.

| trigger | what runs | pushes? |
|---|---|---|
| pull request touching the container (Dockerfile, `requirements/**`, `src/**`, `app/**`, `configs/**`, `scripts/docker/**`, `reports/metrics/**`, `tests/golden/**`, the two workflow files, ...) | `docker.yml`: build on a clean runner, `scripts/docker/smoke.sh` (the same script as `make docker-smoke`: the K2 flags, `--network none`, golden file, labels, contents, size budget), pinned Grype scan, reports as an artifact | no |
| push to `main` (same path filter) | the above, then **push** `:edge` and `:sha-<first 7 of the commit>` with an SBOM and `provenance: mode=max`, and a GitHub artifact attestation of the digest | yes |
| tag `vX.Y.Z` | the tag guard (`scripts/ci/check_release_tag.py`: the tag must be `v` + the version in `pyproject.toml`, and `docs/release/RELEASE_NOTES_<tag>.md` must exist), the above, **push** `:X.Y.Z`, `:X.Y`, `:latest`, attest, then `release.yml` creates the GitHub Release | yes |
| docs-only change | nothing (path filter) | no |

Local parity: `make docker-ci` = build from `HEAD`, BuildKit checks, smoke test, scan (`make docker-scan`). `make ci` stays
Docker-free apart from the secret scan. The host-side helper scripts need PyYAML only (`requirements/tools-docker.txt`, installed with
`--require-hashes` into a small venv), not the torch environment.

**Size.** The job records both measures and enforces the **layer sum** against `configs/docker_budget.yaml` (`p8a6_image_ci`; the
`docker image inspect .Size` figure is shown beside it for information, see "Size budget").

**Scan.** `scripts/docker/grype.sh` runs Grype as a binary whose version and sha256 are in `scripts/docker/grype.lock` (no scanner
action). The vulnerability database is fetched fresh on every run (it changes daily and cannot be pinned), so a scan that was green
yesterday can be red today; the database build time is in the report. The gate (`scripts/docker/grype_report.py`) fails on a
**Critical** finding that has a fix and is not covered by an unexpired entry of `configs/docker/grype-ignore.yaml` (see "Known
findings"). Report, severity table and the raw JSON are the artifact `container-reports` of the run (and the job summary).

**Release assets.** `release.yml` (reusable; also runnable by hand as a dry run that creates no release) attaches the SBOM
(`sbom.spdx.json`, taken from the pushed image), the scan report (`grype-report.json`, `grype-summary.md`) and `digest.txt`; the
release body is the release notes plus the pull and run lines.

### Verify an image you pulled

Replace `DIGEST` with the digest the release or the run summary shows; always pull by digest when you need exactly that build.

```bash
IMAGE=ghcr.io/yahiaelgayarrr/brain-tumor-mri
docker pull $IMAGE@DIGEST
docker buildx imagetools inspect $IMAGE@DIGEST                    # the manifest list: the image, its SBOM and provenance
docker buildx imagetools inspect $IMAGE@DIGEST --format '{{ json .SBOM }}'        # the SPDX SBOM
docker buildx imagetools inspect $IMAGE@DIGEST --format '{{ json .Provenance }}'  # the BuildKit provenance (mode=max)
gh attestation verify oci://$IMAGE@DIGEST -R Yahiaelgayarrr/brain-tumor-mri       # the GitHub attestation (public repository)
docker run --rm --network none --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges $IMAGE@DIGEST btmri about
```

`btmri about` prints the commit, model run ids and weight checksums that the labels also carry; they must equal
`configs/models.yaml`. The scan report and the SBOM of a released version are assets of its GitHub Release; those of a branch build are
in the `container-reports` artifact of the run (30 days).

## Known findings

The image scan (`make docker-scan`, the `docker.yml` build job; Grype, pinned in `scripts/docker/grype.lock`) fails on a
**Critical** finding that has a fix. Two such findings are accepted for now, by two narrow entries in
`configs/docker/grype-ignore.yaml`. The decision was taken in P8a.6 (Sub-Director, option A; the Director was informed).

| | |
|---|---|
| ids | CVE-2026-135736 (FFmpeg `vf_deband`), CVE-2026-135743 (FFmpeg `dynaudnorm`); both "FFmpeg before 9.1" |
| what Grype matched | package `ffmpeg` 9.0.2, a CPE match on the version string of the libraries inside the wheel `opencv-python-headless` 5.1.0.95 (`/opt/venv/lib/python3.11/site-packages/opencv_python_headless.libs/`) |
| scope of an entry | one id, package `ffmpeg`, version `9.0.2`, and a location glob that must match **every** location Grype lists; nothing else is covered |
| why it does not apply | both flaws are in **libavfilter** filters driven by filter commands. The wheel ships libavcodec, libavformat, libavutil, libswresample, libswscale and the codec libraries (libaom, libdav1d, libvpx, libavif) and **no libavfilter**; `cv2/*.so` has no reference to it. The app never decodes video: `cv2.imread` and PIL only, no `VideoCapture` or `VideoWriter` in `src/` or `app/` |
| machine check of that premise | `scripts/docker/check_image_contents.py` fails if any `libavfilter*.so` exists anywhere in the image, so the smoke test (local and CI) fails the day a wheel brings it |
| why no fix | 5.1.0.95 (uploaded 2026-11-17) is the newest opencv-python-headless wheel on PyPI (2026-12-02); FFmpeg 9.1 (tag `n9.1`, 2026-11-20) is bundled in no wheel yet. Changing a D-022 pin is not part of P8a |
| expiry | **2027-01-01**, enforced by the scan gate: an expired entry is treated as not ignored and the build job goes red. The required `policy` job checks the format only (reason, narrow scope, expiry a valid date at most 90 days away) and never fails because a date has passed |
| not ignored | the 11 **High** findings with a fix, all in the same `ffmpeg` 9.0.2 (fixed in 9.1), stay visible in the scan summary with a note and do not gate |

**After the phase (not in P8a):** once an opencv-python-headless wheel that bundles FFmpeg 9.1 or later exists, bump it through
`.venv`, then `make freeze`, regenerate the requirement files (`scripts/ci/gen_ci_requirements.py`), rebuild the image once, run the
K11 parity check, and delete the two entries. If that has not happened by the expiry date, decide again and renew in steps of at
most 90 days.

## Limits

- linux/amd64 only; CPU fp32 only (D-021/A22: borderline images can get another answer than the bf16 GPU numbers).
- Images are **not pushed from this machine**. CI pushes them (`docker.yml`, from `main` and from `v*` tags only); an image exists in GHCR only after the first such run. The package is private until its owner makes it public (GitHub: package settings, change visibility).
- The sample picker of the app is hidden in the image (no dataset inside); upload still works.
