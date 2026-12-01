#!/usr/bin/env bash
# Build the CPU environment of one CI job from requirements/ci-cpu.txt and export CI_PY (D-022; CLAUDE.md §3, exception A26).
#
# Why a script: the lint, policy and tests jobs need the same environment, and one script keeps them from drifting apart.
# It refuses to run anywhere but on a GitHub Actions runner, because CPU torch must never be installed on the host (A26).
# The indexes are those of the requirements file header: `--torch-backend cpu` takes torch and torchvision from the PyTorch
# CPU index and everything else from PyPI. The venv lives outside the checkout, so `make ci-env` finds no ./.venv.
set -euo pipefail

if [ "${GITHUB_ACTIONS:-}" != "true" ]; then
  echo "REFUSED: CPU torch is installed only on CI runners and in Docker build stages (A26)." >&2
  exit 2
fi

venv="$RUNNER_TEMP/ci-venv"
uv venv "$venv" --python "$CI_PYTHON_VERSION"
uv pip install --python "$venv/bin/python" --require-hashes --torch-backend cpu -r requirements/ci-cpu.txt
uv pip install --python "$venv/bin/python" --no-deps -e .

"$venv/bin/python" scripts/ci/check_cpu_env.py
# A compiled torchvision operator: fails if the torch and torchvision wheels do not belong together.
"$venv/bin/python" - <<'PY'
import torch
import torchvision

boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [20.0, 20.0, 30.0, 30.0]])
kept = torchvision.ops.nms(boxes, torch.tensor([0.9, 0.8, 0.7]), 0.5).tolist()
assert kept == [0, 2], kept
print(f"torchvision nms OK: torch {torch.__version__}, torchvision {torchvision.__version__}, "
      f"torch.version.cuda {torch.version.cuda}")
PY

echo "CI_PY=$venv/bin/python" >> "$GITHUB_ENV"
