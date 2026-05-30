#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p results/server

echo "[launcher] starting full pipeline"
echo "[launcher] cwd=$(pwd)"
echo "[launcher] python=$(command -v python3)"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES
  echo "[launcher] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
else
  echo "[launcher] CUDA_VISIBLE_DEVICES is not set; using all visible GPUs"
fi
echo "[launcher] HF_ENDPOINT=${HF_ENDPOINT}"

exec python3 -u src/run_pipeline.py --mode full --backend hf "$@"
