#!/usr/bin/env bash
# Scan a local image for known vulnerabilities with the pinned Grype binary (P8a.6; D-023, Brief K7).
# Usage: scripts/docker/grype.sh IMAGE [OUT_DIR]      (IMAGE is read from the local Docker daemon; OUT_DIR default reports/ci)
#
# 1. The binary: the version and sha256 in scripts/docker/grype.lock; downloaded from the GitHub release on first use into
#    ~/.cache/btmri/grype (BTMRI_CACHE changes the root), checked against the sha256 on EVERY run, then extracted.
# 2. The vulnerability database is downloaded fresh (it changes daily and cannot be pinned); its build date is recorded.
# 3. One scan -> OUT_DIR/grype.json (raw), grype_summary.json and grype_summary.md (severity table, total and fixed-only).
# 4. The gate (scripts/docker/grype_report.py): exit 1 if a CRITICAL finding that has a fix is not in
#    configs/docker/grype-ignore.yaml. This equals `--fail-on critical --only-fixed`, computed from the one full scan so that
#    the table can show both the total and the fixed-only counts; the logic is unit-tested.
# Needs: bash, curl, sha256sum, tar, docker, and a python with PyYAML (PYTHON, default .venv/bin/python; no torch needed).
set -euo pipefail

IMAGE="${1:?usage: grype.sh IMAGE [OUT_DIR]}"
OUT="${2:-reports/ci}"
cd "$(git rev-parse --show-toplevel)"
PYTHON="${PYTHON:-.venv/bin/python}"
LOCK=scripts/docker/grype.lock
lock() { sed -n "s/^$1=//p" "$LOCK" | head -n 1; }
VERSION="$(lock GRYPE_VERSION)"; WANT_SHA="$(lock GRYPE_LINUX_AMD64_SHA256)"; URL="$(lock GRYPE_URL)"
[ -n "$VERSION" ] && [ -n "$WANT_SHA" ] && [ -n "$URL" ] || { echo "grype.sh: $LOCK is incomplete" >&2; exit 2; }
[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || { echo "grype.sh: only linux/amd64 is pinned" >&2; exit 2; }

CACHE="${BTMRI_CACHE:-$HOME/.cache/btmri}/grype"
TARBALL="$CACHE/grype_${VERSION}_linux_amd64.tar.gz"
BIN="$CACHE/bin/$VERSION/grype"
mkdir -p "$CACHE/bin/$VERSION" "$CACHE/db" "$OUT"

check_tarball() { [ -f "$TARBALL" ] && [ "$(sha256sum "$TARBALL" | cut -d' ' -f1)" = "$WANT_SHA" ]; }
if ! check_tarball; then
  echo "== downloading grype $VERSION"
  rm -f "$TARBALL" "$BIN"
  curl -fsSL --retry 3 --output "$TARBALL.part" "$URL"
  mv "$TARBALL.part" "$TARBALL"
  check_tarball || { rm -f "$TARBALL"; echo "grype.sh: sha256 of the download differs from $LOCK: refusing to run it" >&2; exit 2; }
fi
[ -x "$BIN" ] || tar -xzf "$TARBALL" -C "$CACHE/bin/$VERSION" grype
echo "grype $("$BIN" version | awk '/^Version:/{print $2}') (sha256 of the archive matches grype.lock)"

export GRYPE_DB_CACHE_DIR="$CACHE/db" GRYPE_CHECK_FOR_APP_UPDATE=false GRYPE_DB_AUTO_UPDATE=false
echo "== vulnerability database"
"$BIN" db update
"$BIN" db status -o json > "$OUT/grype_db_status.json"

echo "== scan docker:$IMAGE"
image_id="$(docker image inspect --format '{{.Id}}' "$IMAGE")"
"$BIN" "docker:$IMAGE" -o json --file "$OUT/grype.json"

"$PYTHON" scripts/docker/grype_report.py --report "$OUT/grype.json" --ignore configs/docker/grype-ignore.yaml \
  --grype-version "$VERSION" --grype-sha256 "$WANT_SHA" --db-status "$OUT/grype_db_status.json" \
  --image "$IMAGE" --image-id "$image_id" --json-out "$OUT/grype_summary.json" --markdown-out "$OUT/grype_summary.md"
