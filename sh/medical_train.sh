#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/medical_common.sh"
DATASET_NAME="$1"
ROOT_PATH="${ROOT_PATH:-$SHARED_ROOT/data/$DATASET_NAME}"
PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-$SHARED_ROOT/pretrained_pth/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz}"
SEED="${SEED:-1234}"
IMG_SIZE="${IMG_SIZE:-224}"
BATCH_SIZE="${BATCH_SIZE:-24}"
NUM_WORKERS="${NUM_WORKERS:-8}"
TOPN="${TOPN:-3}"
SMOKE_TEST="${SMOKE_TEST:-0}"
LABEL_MAP_SOURCE="${LABEL_MAP_SOURCE:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/model_pth}"
if [[ "$SMOKE_TEST" == 1 ]]; then OUTPUT_ROOT="$PROJECT_DIR/smoke_runs"; fi
RUN_DIR="${OUTPUT_ROOT}/${DATASET_NAME}/R50-ViT-B_16_seed${SEED}_bs${BATCH_SIZE}_img${IMG_SIZE}_${TS}"
args=(train --dataset "$DATASET_NAME" --data-root "$ROOT_PATH" --pretrained "$PRETRAINED_WEIGHT" --size "$IMG_SIZE" --batch "$BATCH_SIZE" --seed "$SEED" --workers "$NUM_WORKERS" --topn "$TOPN" --device "$DEVICE" --out "$RUN_DIR")
if [[ "$DATASET_NAME" == Synapse ]]; then : "${SPLIT:?Set common patient-level split JSON}"; args+=(--split "$SPLIT"); [[ -z "${VAL_VOLUME_DIR:-}" ]] || args+=(--val-volume-dir "$VAL_VOLUME_DIR"); [[ -z "${RAW_IMG_DIR:-}" ]] || args+=(--raw-img-dir "$RAW_IMG_DIR"); fi
[[ -z "$LABEL_MAP_SOURCE" ]] || args+=(--label-map-source "$LABEL_MAP_SOURCE")
[[ -z "${BASE_LR:-}" ]] || args+=(--lr "$BASE_LR")
[[ -z "${MAX_EPOCHS:-}" ]] || args+=(--epochs "$MAX_EPOCHS")
[[ -z "${MAX_ITERATIONS:-}" ]] || args+=(--iterations "$MAX_ITERATIONS")
[[ "${USE_AMP:-0}" != 1 ]] || args+=(--amp)
if [[ "$SMOKE_TEST" == 1 ]]; then args+=(--smoke --max-batches "${MAX_TRAIN_BATCHES:-2}"); [[ "${RANDOM_INIT_SMOKE:-0}" != 1 ]] || args+=(--random-init); fi
printf 'RUN_DIR=%s\n' "$RUN_DIR"; printf '%q ' "$PYTHON_BIN" -m medical.run "${args[@]}"; printf '\n'
exec "$PYTHON_BIN" -m medical.run "${args[@]}"
