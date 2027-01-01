#!/usr/bin/env bash
set -euo pipefail
export PATH="/home/camilo/.local/bin:$PATH"
export TMPDIR="/home/camilo/.cache/tmp"
trap 'rm -rf "$TMPDIR"' EXIT

echo "[0/5] Reclaiming 24 GB of temporary caches inside WSL VHDX (keeping .cache/uv and models untouched!)..."
rm -rf /home/camilo/.cache/tmp /home/camilo/.cache/pip /home/camilo/.cache/colony_v3_merged_h3_e0 /home/camilo/.venv-dory-vllm
mkdir -p "$TMPDIR"

echo "[1/5] Creating /home/camilo/.venv-dory-vllm (Python 3.12)..."
uv venv --python 3.12 --seed /home/camilo/.venv-dory-vllm
PIP="/home/camilo/.venv-dory-vllm/bin/pip"
PY="/home/camilo/.venv-dory-vllm/bin/python"

echo "[2/5] Installing build deps + torch==2.14.0 directly (no-cache-dir, no duplicate build-env!)..."
$PIP install --no-cache-dir "setuptools<81,>=77.0.3" wheel packaging cmake ninja setuptools-scm setuptools-rust jinja2 "torch==2.14.0"

echo "[3/5] Installing fladhak/vllm@dory2-rebase-20261103 with VLLM_USE_PRECOMPILED=1 --no-build-isolation..."
export VLLM_USE_PRECOMPILED=1
export VLLM_PRECOMPILED_WHEEL_COMMIT=0b5a44fe08c86883a71223ec2920865ca5c1a227
$PIP install --no-cache-dir --no-build-isolation "git+https://github.com/fladhak/vllm.git@dory2-rebase-20261103"

echo "[4/5] Installing colony_serving editable + sympy/scipy..."
$PIP install --no-cache-dir --no-deps -e /mnt/d/AntigravityWorkspace/neurosym-worlds-explorer/lib/python
$PIP install --no-cache-dir sympy scipy

echo "[5/5] Verifying vllm + Dory2ForCausalLM + CUDA 13 + colony_serving..."
$PY -c "import vllm, torch, transformers, colony_serving; from vllm.model_executor.models.dory2 import Dory2ForCausalLM; print('SUCCESS:', vllm.__version__, torch.__version__, 'cuda_avail=', torch.cuda.is_available(), 'dev=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, transformers.__version__)"
