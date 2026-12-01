#!/usr/bin/env bash
# Container smoke test (P8a.5; D-023, Brief K2, K3, K5, K6). Usage: scripts/docker/smoke.sh IMAGE
#
# The image runs with exactly the hardening flags the README documents and NO network:
#   --network none --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges
# with the golden file mounted read-only. Steps: (1) healthy, cold start timed; (2) uid, capabilities, NoNewPrivs, read-only
# /app, writable /tmp, no outbound connection; (3) labels = `btmri about` = configs; (4) the app script under AppTest;
# (5) `btmri predict` on the synthetic golden inputs against the C5 golden file, then latency; (6) image contents;
# (7) size against the budget. The container is always removed; nothing is written to a temporary file. The numbers are
# written to reports/ci/docker_smoke.json (git-ignored) for scripts/ci/collect_p8a5.py.
#
# Needs the commit the image was built from: GIT_SHA and SOURCE_DATE_EPOCH (defaults: HEAD of this checkout).
set -euo pipefail

IMAGE="${1:?usage: smoke.sh IMAGE}"
cd "$(git rev-parse --show-toplevel)"
PYTHON="${PYTHON:-.venv/bin/python}"
GIT_SHA="${GIT_SHA:-$(git rev-parse HEAD)}"
SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct)}"
LATENCY_RUNS="${LATENCY_RUNS:-7}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-180}"
OUT="${SMOKE_JSON:-reports/ci/docker_smoke.json}"
NAME="btmri-smoke-$$"
REC=""   # lines "key<TAB>json value", assembled by smoke_report.py

cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

fail() {
  echo "SMOKE FAILED: $*" >&2
  docker logs --tail 25 "$NAME" >&2 2>&1 || true
  exit 1
}
note() { REC+="$1"$'\t'"$2"$'\n'; }
step() { echo "== $*"; }
in_ctr() { docker exec "$NAME" "$@"; }

# ---- (1) start under the hardening flags, no network; wait until healthy -------------------------------------------------------
step "start (--network none --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges)"
start_ns="$(date +%s%N)"
docker run -d --name "$NAME" --network none --read-only --tmpfs /tmp --cap-drop ALL \
  --security-opt no-new-privileges -v "$PWD/tests/golden:/golden:ro" "$IMAGE" >/dev/null
ready_s="" healthy_s=""
while :; do
  elapsed="$(awk -v s="$start_ns" -v n="$(date +%s%N)" 'BEGIN{printf "%.1f", (n-s)/1e9}')"
  state="$(docker inspect -f '{{.State.Status}}' "$NAME")"
  [ "$state" = running ] || fail "container is $state"
  if [ -z "$ready_s" ] && in_ctr python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:%s/_stcore/health'%os.environ['PORT'],timeout=2)" >/dev/null 2>&1; then
    ready_s="$elapsed"
  fi
  health="$(docker inspect -f '{{.State.Health.Status}}' "$NAME")"
  [ "$health" = healthy ] && { healthy_s="$elapsed"; break; }
  [ "$health" = unhealthy ] && fail "healthcheck reports unhealthy"
  awk -v e="$elapsed" -v t="$HEALTH_TIMEOUT" 'BEGIN{exit !(e > t)}' && fail "not healthy after ${HEALTH_TIMEOUT}s"
  sleep 1
done
echo "first health answer after ${ready_s}s, Docker status healthy after ${healthy_s}s"
note cold_start '{"first_health_answer_s": '"${ready_s:-null}"', "docker_healthy_s": '"$healthy_s"'}'

# ---- (2) hardening facts, read from inside -------------------------------------------------------------------------------------
step "hardening"
uid="$(in_ctr id -u)"; gid="$(in_ctr id -g)"
[ "$uid" != 0 ] && [ "$uid" = 1000 ] || fail "uid is $uid, expected 1000"
cap_eff="$(in_ctr awk '/^CapEff/{print $2}' /proc/1/status)"
nnp="$(in_ctr awk '/^NoNewPrivs/{print $2}' /proc/1/status)"
[ "$cap_eff" = 0000000000000000 ] || fail "CapEff is $cap_eff, expected all zero"
[ "$nnp" = 1 ] || fail "NoNewPrivs is $nnp, expected 1"
if in_ctr sh -c 'touch /app/should-not-exist 2>/dev/null'; then fail "writing to /app succeeded"; fi
in_ctr sh -c 'touch /tmp/ok && rm /tmp/ok' || fail "cannot write to /tmp"
if in_ctr python -c "import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)" >/dev/null 2>&1; then
  fail "an outbound connection succeeded under --network none"
fi
echo "uid=$uid gid=$gid CapEff=$cap_eff NoNewPrivs=$nnp; /app read-only, /tmp writable, no outbound connection"
note hardening '{"uid": '"$uid"', "gid": '"$gid"', "cap_eff": "'"$cap_eff"'", "no_new_privs": '"$nnp"', "app_read_only": true, "tmp_writable": true, "outbound_blocked": true}'

# ---- (3) labels = about = configs ----------------------------------------------------------------------------------------------
step "labels = btmri about = configs/models*.yaml"
about="$(in_ctr btmri about --json)"
printf '%s' "$about" | "$PYTHON" scripts/docker/check_labels.py --image "$IMAGE" --about - \
  --git-sha "$GIT_SHA" --epoch "$SOURCE_DATE_EPOCH" || fail "labels, about and configs differ"
note labels "$("$PYTHON" scripts/docker/labels.py --git-sha "$GIT_SHA" --epoch "$SOURCE_DATE_EPOCH" --format json)"
note about "$about"

# ---- (4) the app script, headless --------------------------------------------------------------------------------------------
step "app script under AppTest"
apptest="$(docker exec -i "$NAME" python - < scripts/docker/apptest_check.py)" || fail "AppTest: $apptest"
echo "$apptest"
note apptest "$apptest"

# ---- (5) golden contract through the real CLI, then latency --------------------------------------------------------------------
step "btmri predict on the synthetic golden inputs (C5 comparison), latency x$LATENCY_RUNS"
contract="$(in_ctr python -m btmri.contract.check --golden /golden/contract_v1.json --latency-runs "$LATENCY_RUNS")" \
  || { echo "$contract" >&2; fail "container output differs from the golden file"; }
"$PYTHON" - "$contract" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(f"{d['n_cases']} cases, max probability deviation {d['max_prob_dev']:.2e} (atol {d['tolerances']['prob_atol']}), "
      f"min Dice {d['min_dice']} (>= {d['tolerances']['min_dice']}), all agree: {d['all_ok']}")
lat = d["latency"]
print(f"CLI call wall time: first {lat['first_call_wall_ms']} ms, median {lat['wall_ms']['median']} ms, p95 {lat['wall_ms']['p95']} ms; "
      f"pipeline: median {lat['pipeline_ms']['median']} ms, p95 {lat['pipeline_ms']['p95']} ms")
PY
note contract "$contract"

# ---- (6) what is inside the image ------------------------------------------------------------------------------------------------
step "image contents"
contents="$("$PYTHON" scripts/docker/check_image_contents.py --image "$IMAGE")" || { echo "$contents" >&2; fail "forbidden content in the image"; }
echo "$contents"
note contents "$("$PYTHON" -c 'import json, sys; print(json.dumps({"clean": True, "summary": sys.argv[1]}))' "$(tail -n 1 <<<"$contents")")"

# ---- (7) size ----------------------------------------------------------------------------------------------------------------------
step "size budget"
size_line="$("$PYTHON" scripts/docker/size_budget.py check "$IMAGE")" || fail "image larger than its budget: $size_line"
echo "$size_line"
note size "$("$PYTHON" scripts/docker/size_budget.py measure "$IMAGE")"

mkdir -p "$(dirname "$OUT")"
printf '%s' "$REC" | "$PYTHON" scripts/docker/smoke_report.py --image "$IMAGE" --git-sha "$GIT_SHA" --out "$OUT"
echo "SMOKE PASSED: $IMAGE (report: $OUT)"
