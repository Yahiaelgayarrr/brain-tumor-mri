#!/usr/bin/env bash
# `docker compose up` works (P8a.5, Brief K9): build, start, wait until healthy, check the port is loopback-only and that the
# health endpoint answers from the host, then `docker compose down`. Always tears down. Writes reports/ci/docker_compose.json.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
PYTHON="${PYTHON:-.venv/bin/python}"
OUT="${COMPOSE_JSON:-reports/ci/docker_compose.json}"
export GIT_SHA="${GIT_SHA:-$(git rev-parse HEAD)}"
export PORT="${PORT:-8501}"
cleanup() { docker compose down --timeout 20 >/dev/null 2>&1 || true; }
trap cleanup EXIT

docker compose config --quiet
docker compose up -d --build
start="$(date +%s)"
health=starting
cid="$(docker compose ps -q app)"
for _ in $(seq 1 120); do
  health="$(docker inspect -f '{{.State.Health.Status}}' "$cid")"
  [ "$health" = healthy ] && break
  [ "$health" = unhealthy ] && { echo "COMPOSE FAILED: unhealthy" >&2; docker compose logs --tail 20 >&2; exit 1; }
  sleep 2
done
[ "$health" = healthy ] || { echo "COMPOSE FAILED: not healthy in time" >&2; docker compose logs --tail 20 >&2; exit 1; }
waited=$(($(date +%s) - start))
bound="$(docker compose port app 8501)"
case "$bound" in
  127.0.0.1:*) ;;
  *) echo "COMPOSE FAILED: port published on $bound, not on loopback" >&2; exit 1 ;;
esac
status="$("$PYTHON" -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:$PORT/_stcore/health', timeout=5).status)")"
[ "$status" = 200 ] || { echo "COMPOSE FAILED: health endpoint answered $status" >&2; exit 1; }
flags="$(docker inspect -f 'readonly={{.HostConfig.ReadonlyRootfs}} cap_drop={{.HostConfig.CapDrop}} security_opt={{.HostConfig.SecurityOpt}} memory={{.HostConfig.Memory}}' "$cid")"
echo "compose app healthy ${waited}s after start, published on $bound, $flags"
mkdir -p "$(dirname "$OUT")"
"$PYTHON" scripts/docker/compose_report.py --waited "$waited" --bound "$bound" --status "$status" --flags "$flags" --out "$OUT"
docker compose down --timeout 20
trap - EXIT
echo "compose check passed"
