# Hardened, offline, CPU-only image of the released app and CLI (P8a.5; D-023, Brief K1-K4).
#
# Build from committed files only (the Makefile does this; labels come from scripts/docker/labels.py, not from this file):
#   git archive --format=tar HEAD | docker build --build-arg GIT_SHA=... $(python scripts/docker/labels.py ...) -
# Run (docs/DOCKER.md):
#   docker run --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges -p 127.0.0.1:8501:8501 IMAGE
#
# Every base image is pinned by tag AND digest (looked up with `docker buildx imagetools inspect`; Dependabot proposes updates).
# No BuildKit syntax directive: it would pull an unpinned frontend image.

# ---- uv: the installer, copied into the builder only (never into the runtime layer) ----------------------------------------
FROM ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb AS uv

# ---- base: the one python image both the builder and the runtime start from (same python, same libc) ------------------------
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS base

# ---- builder: /opt/venv with the pinned runtime packages, then the btmri package itself ------------------------------------
FROM base AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv VIRTUAL_ENV=/opt/venv
WORKDIR /build
COPY requirements/ci-cpu.txt requirements/runtime-cpu.txt requirements/runtime-overrides.txt requirements/
COPY scripts/ci/gen_ci_requirements.py scripts/ci/
COPY scripts/docker/slice_requirements.py scripts/docker/
RUN uv venv /opt/venv --python /usr/local/bin/python
# The build backend. A few pure-python packages of the closure (grad-cam, ttach) are published as source archives only, and the
# package of this repository is built here too. Their build isolation would fetch an unpinned setuptools, so setuptools is
# installed first from the same hashed pins as everything else, used with --no-build-isolation, and removed at the end: it is
# not in the runtime file. There is no compiler in this stage, so a package that needs one fails the build instead.
RUN python scripts/docker/slice_requirements.py requirements/ci-cpu.txt setuptools > /tmp/build-backend.txt \
    && uv pip install --require-hashes --no-deps -r /tmp/build-backend.txt
# --require-hashes: every package, and every dependency of it, must be pinned with a hash in the file (no --no-deps: a hole in
# the closure fails here). --torch-backend cpu: torch and torchvision come from the PyTorch CPU index, everything else from PyPI
# (the index each pin was resolved from is noted in the file).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --require-hashes --no-build-isolation --compile-bytecode --torch-backend cpu \
        --override requirements/runtime-overrides.txt -r requirements/runtime-cpu.txt
COPY pyproject.toml ./
COPY src/ src/
# The package is installed non-editable, so the `btmri` entry point exists and the image does not depend on /build.
RUN uv pip install --no-deps --no-build-isolation --compile-bytecode . \
    && uv pip uninstall setuptools

# ---- weights: the released files from the pinned Hugging Face revision; any sha256 mismatch fails the build (K1) --------------
FROM base AS weights
WORKDIR /w
COPY scripts/download_models.py scripts/
COPY configs/models.yaml configs/models_hf.yaml configs/
# The builder's venv is only mounted (it holds PyYAML, which the script needs); nothing of it ends up in this stage.
RUN --mount=type=bind,from=builder,source=/opt/venv,target=/opt/venv \
    /opt/venv/bin/python scripts/download_models.py --source hf --dest /models

# ---- runtime: python slim + the venv + the app, the configs, the weights and a few metrics files -----------------------------
FROM base AS runtime
ARG GIT_SHA=unknown
ARG VERSION=
ARG SOURCE_DATE_EPOCH=

# pip, setuptools and wheel of the system python are not needed once the image is built and carry their own advisories.
# ensurepip keeps bundled copies of them, so it goes too. The venv has its own interpreter link and does not use them.
RUN python -m pip uninstall --yes pip setuptools wheel \
    && rm -rf /usr/local/lib/python3.11/ensurepip /usr/local/bin/pip /usr/local/bin/pip3 /usr/local/bin/pip3.11 /usr/local/bin/wheel \
    && groupadd --gid 1000 btmri \
    && useradd --uid 1000 --gid 1000 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin btmri

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY app/streamlit_app.py app/
COPY configs/*.yaml configs/
COPY --from=weights /models models/
# Explicit list, not a folder copy: a build from `git archive` on stdin ignores .dockerignore (checked: all 243 metrics files came
# along), so the Dockerfile itself must name what ships. tests/test_docker_tools.py keeps this list equal to .dockerignore's.
COPY \
    reports/metrics/P3-PLN-002_val.json \
    reports/metrics/P4-SEG-005_val_seg.json \
    reports/metrics/p1_dup_threshold_decision.json \
    reports/metrics/p3_eval_internal_test.json \
    reports/metrics/p4_seg_eval_internal_test.json \
    reports/metrics/p5_gradcam_eval.json \
    reports/metrics/p5_location_agreement.json \
    reports/metrics/p5_rotation_counterfactual_val.json \
    reports/metrics/p6_guard_threshold.json \
    reports/metrics/p6_parity.json \
    reports/metrics/
COPY LICENSE NOTICE ./

ENV PATH=/opt/venv/bin:$PATH \
    BTMRI_ROOT=/app \
    BTMRI_MODELS_DIR=/app/models \
    BTMRI_GIT_SHA=$GIT_SHA \
    HF_HUB_OFFLINE=1 \
    PORT=8501 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    MPLCONFIGDIR=/tmp/mpl \
    NO_ALBUMENTATIONS_UPDATE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

USER 1000:1000
EXPOSE 8501
# Python instead of curl: curl is not in the image. The first check runs after one interval; start-period forgives the model load.
HEALTHCHECK --interval=10s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/_stcore/health' % os.environ.get('PORT', '8501'), timeout=3)"]
CMD ["sh", "-c", "exec streamlit run /app/app/streamlit_app.py --server.port=${PORT}"]
