#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-$HOME/vllm-venv/bin/python}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}"

"$PYTHON" -u -m benchmark \
    --short-title smoke-test \
    --engines ours ours-fp8 vllm vllm-fp8 \
    --kinds mixed short \
    --rates 8 inf \
    --repeats 2 \
    --n-requests 32 \
    --max-active-requests 4 \
    --token-budget 256
