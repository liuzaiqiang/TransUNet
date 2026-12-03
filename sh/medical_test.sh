#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/medical_common.sh"
DATASET_NAME="$1"
: "${CKPT:?Set CKPT to validation-selected checkpoint}"
PHASE="${PHASE:-test}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/test_results}"
RUN_DIR="$OUTPUT_ROOT/$DATASET_NAME/${PHASE}_${TS}"
args=(test --dataset "$DATASET_NAME" --phase "$PHASE" --checkpoint "$CKPT" --out "$RUN_DIR" --device "$DEVICE")
[[ "${SAVE_PNG:-0}" != 1 ]] || args+=(--overlay)
[[ -z "${MAX_VALID_CASES:-}" ]] || args+=(--limit "$MAX_VALID_CASES")
printf 'RUN_DIR=%s\n' "$RUN_DIR"; exec "$PYTHON_BIN" -m medical.run "${args[@]}"
