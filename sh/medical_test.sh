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
args=(test --dataset "$DATASET_NAME" --phase "$PHASE" --checkpoint "$CKPT" --device "$DEVICE")
# By default the Python entry places results beside this checkpoint, as EMCAD does.
# Explicit output roots remain supported for standalone testing.
if [[ -n "${OUTPUT_ROOT:-}" ]]; then
  args+=(--output-root "$OUTPUT_ROOT/$DATASET_NAME")
fi
[[ "${SAVE_PNG:-1}" != 1 ]] || args+=(--overlay --png-stride "${PNG_STRIDE:-1}" --max-png-slices "${MAX_PNG_SLICES:-0}")
[[ -z "${MAX_VALID_CASES:-}" ]] || args+=(--limit "$MAX_VALID_CASES")
printf 'CHECKPOINT=%s\n' "$CKPT"; exec "$PYTHON_BIN" -m medical.run "${args[@]}"
