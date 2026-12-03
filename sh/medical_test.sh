#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/medical_common.sh"
DATASET_NAME="$1"
if [[ -z "${CKPT:-}" && -n "${TRAIN_RUN_DIR:-}" ]]; then
  CKPT="$("$PYTHON_BIN" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]).resolve(); print(p/json.loads((p/"best.json").read_text())["checkpoint"])' "$TRAIN_RUN_DIR")"
fi
: "${CKPT:?Set CKPT or TRAIN_RUN_DIR to validation-selected checkpoint}"
if [[ ! -f "$CKPT" ]]; then echo "Missing checkpoint: $CKPT" >&2; exit 2; fi
PHASE="${PHASE:-test}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/test_results}"
RUN_DIR="$OUTPUT_ROOT/$DATASET_NAME/${PHASE}_${TS}"
args=(test --dataset "$DATASET_NAME" --phase "$PHASE" --checkpoint "$CKPT" --out "$RUN_DIR" --device "$DEVICE")
[[ "${SAVE_PNG:-1}" != 1 ]] || args+=(--overlay --png-stride "${PNG_STRIDE:-1}" --max-png-slices "${MAX_PNG_SLICES:-0}")
[[ -z "${MAX_VALID_CASES:-}" ]] || args+=(--limit "$MAX_VALID_CASES")
printf 'RUN_DIR=%s\n' "$RUN_DIR"; exec "$PYTHON_BIN" -m medical.run "${args[@]}"
