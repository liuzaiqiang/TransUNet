#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
SHARED_ROOT="$(cd "$PROJECT_DIR/../../../.." && pwd)"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ -n "${CONDA_BASE:-}" || -n "${CONDA_ENV_PREFIX:-}" ]]; then
  : "${CONDA_BASE:?Set CONDA_BASE}" "${CONDA_ENV_PREFIX:?Set CONDA_ENV_PREFIX}"
  source "$CONDA_BASE/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV_PREFIX"
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
TS="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
