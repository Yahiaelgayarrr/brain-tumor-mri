#!/usr/bin/env bash
# BuildKit build checks (`docker buildx build --check`) on the Dockerfile of HEAD, from `git archive` on stdin (P8a.5).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git archive --format=tar HEAD | docker buildx build --check -
