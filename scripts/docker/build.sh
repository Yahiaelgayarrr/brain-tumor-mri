#!/usr/bin/env bash
# Build the image from COMMITTED files only (P8a.5, Brief K1): `git archive HEAD` goes to `docker build` on stdin, so the
# result cannot depend on an untracked or modified file (the proof of a "clean clone" build, with no temporary directory).
# The labels come from scripts/docker/labels.py, never from this file. Usage: scripts/docker/build.sh [IMAGE] (default btmri:local)
# Extra docker flags: DOCKER_BUILD_FLAGS (for example "--progress=plain --no-cache"). Nothing is pushed.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
IMAGE="${1:-btmri:local}"
PYTHON="${PYTHON:-.venv/bin/python}"
sha="$(git rev-parse HEAD)"
epoch="$(git log -1 --format=%ct)"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "note: tracked files have uncommitted changes; they are NOT in the image (it is built from HEAD ${sha:0:12})" >&2
fi
labels=()
while IFS= read -r line; do labels+=(--label "$line"); done < <("$PYTHON" scripts/docker/labels.py --git-sha "$sha" --epoch "$epoch" --format lines)
# shellcheck disable=SC2086  # DOCKER_BUILD_FLAGS is meant to be split
git archive --format=tar HEAD | docker build ${DOCKER_BUILD_FLAGS:-} \
  --build-arg "GIT_SHA=$sha" --build-arg "SOURCE_DATE_EPOCH=$epoch" "${labels[@]}" --tag "$IMAGE" -
echo "built $IMAGE from commit ${sha:0:12}"
