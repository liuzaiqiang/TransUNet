#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/medical_common.sh"
DATASET_NAME="$1"
ROOT_PATH="${ROOT_PATH:-$SHARED_ROOT/data/$DATASET_NAME}"
PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-$SHARED_ROOT/pretrained_pth/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz}"
SEED="${SEED:-1234}"
IMG_SIZE="${IMG_SIZE:-224}"
BATCH_SIZE="${BATCH_SIZE:-6}"
NUM_WORKERS="${NUM_WORKERS:-8}"
TOPN="${TOPN:-3}"
SMOKE_TEST="${SMOKE_TEST:-0}"
LABEL_MAP_SOURCE="${LABEL_MAP_SOURCE:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/model_pth}"
for flag in "$SMOKE_TEST" "${AUTO_TEST:-0}" "${SAVE_PNG:-1}" "${USE_AMP:-0}"; do
  [[ "$flag" == 0 || "$flag" == 1 ]] || { echo 'SMOKE_TEST/AUTO_TEST/SAVE_PNG/USE_AMP must be 0 or 1' >&2; exit 2; }
done
if [[ "$SMOKE_TEST" == 1 ]]; then OUTPUT_ROOT="$PROJECT_DIR/smoke_runs"; fi
RUN_DIR="${OUTPUT_ROOT}/${DATASET_NAME}/R50-ViT-B_16_seed${SEED}_bs${BATCH_SIZE}_img${IMG_SIZE}_${TS}"
args=(train --dataset "$DATASET_NAME" --data-root "$ROOT_PATH" --pretrained "$PRETRAINED_WEIGHT" --size "$IMG_SIZE" --batch "$BATCH_SIZE" --seed "$SEED" --workers "$NUM_WORKERS" --topn "$TOPN" --device "$DEVICE" --out "$RUN_DIR")
if [[ "$DATASET_NAME" == Synapse ]]; then
  SPLIT="${SPLIT:-$SHARED_ROOT/benchmark_splits/synapse_fixed.json}"
  if [[ ! -f "$SPLIT" ]]; then
    [[ "${CREATE_SPLIT:-0}" == 1 ]] || { echo "Missing shared split: $SPLIT. Set SPLIT to existing shared manifest, or CREATE_SPLIT=1 only if none exists for any comparison model." >&2; exit 2; }
    "$PYTHON_BIN" -m medical.run prepare-synapse --data-root "$ROOT_PATH" --out "$SPLIT" --val-cases "${VAL_CASES:-3}" --seed "${SPLIT_SEED:-2222}"
  fi
  args+=(--split "$SPLIT" --val-mode "${VAL_MODE:-verified_volume}")
  [[ -z "${VAL_VOLUME_DIR:-}" ]] || args+=(--val-volume-dir "$VAL_VOLUME_DIR")
  [[ -z "${RAW_IMG_DIR:-}" ]] || args+=(--raw-img-dir "$RAW_IMG_DIR")
fi
[[ -z "$LABEL_MAP_SOURCE" ]] || args+=(--label-map-source "$LABEL_MAP_SOURCE")
[[ -z "${BASE_LR:-}" ]] || args+=(--lr "$BASE_LR")
[[ -z "${MAX_EPOCHS:-}" ]] || args+=(--epochs "$MAX_EPOCHS")
[[ -z "${MAX_ITERATIONS:-}" ]] || args+=(--iterations "$MAX_ITERATIONS")
[[ "${USE_AMP:-0}" != 1 ]] || args+=(--amp)
if [[ "$SMOKE_TEST" == 1 ]]; then args+=(--smoke --max-batches "${MAX_TRAIN_BATCHES:-2}"); [[ "${RANDOM_INIT_SMOKE:-0}" != 1 ]] || args+=(--random-init); fi
# Fail before long training if dependencies required for automatic figures are missing.
"$PYTHON_BIN" -c 'import inspect, torch, ml_collections, numpy, scipy, h5py, PIL; from networks.vit_seg_modeling import VisionTransformer; assert "weights_only" in inspect.signature(torch.load).parameters, "PyTorch 2.x required for safe checkpoint loading"'
if [[ "${AUTO_TEST:-0}" == 1 && "${SAVE_PNG:-1}" == 1 ]]; then
  "$PYTHON_BIN" -c 'from medical.visualize import check_overlay; check_overlay()'
fi
printf 'RUN_DIR=%s\n' "$RUN_DIR"; printf '%q ' "$PYTHON_BIN" -m medical.run "${args[@]}"; printf '\n'
"$PYTHON_BIN" -m medical.run "${args[@]}"
if [[ "${AUTO_TEST:-0}" == 1 ]]; then
  CKPT="$("$PYTHON_BIN" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(p/json.loads((p/"best.json").read_text())["checkpoint"])' "$RUN_DIR")"
  export CKPT
  if [[ "$SMOKE_TEST" == 1 ]]; then
    export PHASE=val MAX_VALID_CASES=1 MAX_PNG_SLICES="${MAX_PNG_SLICES:-3}"
    TEST_ROOT="$PROJECT_DIR/smoke_results"
  else
    export PHASE=test MAX_VALID_CASES=0
    TEST_ROOT="${TEST_OUTPUT_ROOT:-$PROJECT_DIR/test_results}"
  fi
  export SAVE_PNG="${SAVE_PNG:-1}"
  OUTPUT_ROOT="$TEST_ROOT" bash "$PROJECT_DIR/sh/medical_test.sh" "$DATASET_NAME"
fi
