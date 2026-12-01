#!/usr/bin/env bash
# Negative proof of the weights gate (P8a.5, Brief K1): the image build must FAIL when the record of one sha256 is wrong.
#
# It builds only the `weights` stage from `git archive HEAD` with one hex digit of configs/models.yaml changed, streamed through
# negative_weights_check.py (no temporary directory, no change to the working tree). Output is kept in a variable, not a file.
# Exit 0 = the build failed with the sha256 message (the gate works); 1 = it did not fail, or failed for another reason.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
PYTHON="${PYTHON:-.venv/bin/python}"
TAG="btmri-negative-weights:never"

out="$(git archive --format=tar HEAD | "$PYTHON" scripts/docker/negative_weights_check.py \
  | docker build --progress=plain --no-cache-filter weights --target weights --tag "$TAG" - 2>&1)"
status=$?

line="$(printf '%s\n' "$out" | grep -m1 'does not match its sha256' || true)"
if docker image inspect "$TAG" >/dev/null 2>&1; then
  docker image rm -f "$TAG" >/dev/null 2>&1
  echo "NEGATIVE CHECK FAILED: an image was built from a tampered record" >&2
  exit 1
fi
if [ "$status" -eq 0 ] || [ -z "$line" ]; then
  echo "NEGATIVE CHECK FAILED: expected a build failure with 'does not match its sha256' (exit status $status)" >&2
  printf '%s\n' "$out" | tail -15 >&2
  exit 1
fi
echo "build failed as it must (exit status $status):"
echo "$line"
echo "negative weights check: OK"
