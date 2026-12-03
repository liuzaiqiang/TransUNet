#!/usr/bin/env bash
# 公共训练调度器：接收数据集、组装参数、预检、生成实验目录、训练、可选自动测试。
# ${VAR:-默认值} 表示变量未设置或为空时使用默认值；外部非空环境变量优先。
# 示例：MAX_ITERATIONS=14000 BATCH_SIZE=6 BASE_LR=0.0025 AUTO_TEST=1 bash sh/start_train_synapse.sh
# 启用 Bash 严格模式，尽早暴露失败、未定义变量和管道错误。
set -euo pipefail
# 单次任务默认后台；队列及自动测试显式走同步路径。
if [[ "${TRANSUNET_FOREGROUND:-0}" != 1 ]]; then
  exec bash "$(dirname "${BASH_SOURCE[0]}")/medical_job.sh" train "$@"
fi
export PYTHONUNBUFFERED=1
# 加载公共环境脚本；source 在当前 shell 中执行，因此 PROJECT_DIR、SHARED_ROOT、PYTHON_BIN 等变量可以直接使用。
source "$(dirname "${BASH_SOURCE[0]}")/medical_common.sh"
# $1 是第一个位置参数，由四个专用入口中的训练入口传入 Synapse 或 ACDC。
DATASET_NAME="$1"
# Synapse入榜时已执行完整评价，禁止训练结束后重复自动测试。
# 兼容旧命令中遗留的AUTO_TEST=1；该参数仅对ACDC生效。
if [[ "$DATASET_NAME" == Synapse ]]; then
  AUTO_TEST=0
fi
# 数据根目录默认项目上四级/data/数据集名；ROOT_PATH 非空时覆盖。Synapse 下包含 train_npz、test_vol_h5 等；ACDC 下包含 train、valid、test。
ROOT_PATH="${ROOT_PATH:-$SHARED_ROOT/data/$DATASET_NAME}"
# 官方初始化 NPZ 默认位于公共 pretrained_pth/vit_checkpoint/imagenet21k。不是本次训练产出的分割 checkpoint；可显式指定其他实际位置。
PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-$SHARED_ROOT/pretrained_pth/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz}"
# 随机种子默认1234，用于 Python、NumPy、PyTorch 和数据加载随机性；相同 seed 不保证跨硬件完全逐位一致。
SEED="${SEED:-1234}"
# 网络输入高宽默认224，即224×224；原始 R50-ViT-B/16 使用16像素 patch，修改尺寸须检查网络兼容性。
IMG_SIZE="${IMG_SIZE:-224}"
# 每次优化迭代的 batch 默认6；显存不足时可降低。作者默认24，未显式指定 BASE_LR 时 Python 按 .01×batch/24 缩放。
BATCH_SIZE="${BATCH_SIZE:-6}"
# DataLoader 工作进程数默认8；影响数据读取吞吐和 CPU/RAM 开销，不是 GPU 数量。排查多进程问题可设0。
NUM_WORKERS="${NUM_WORKERS:-8}"
# 按验证集 Dice 保留前 N 个 checkpoint，默认3；同分优先较早 epoch。不是测试集排名。
# TopN参数仅由Synapse入口设置；ACDC不读取或传递。
# 冒烟开关：0正式训练，1短流程验证。冒烟权重不能用于正式测试或论文指标。
SMOKE_TEST="${SMOKE_TEST:-0}"
# 正式训练产物根目录默认项目内 model_pth，与上四级公共预训练权重目录分开；后续按实际超参数逐层拼接。
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/model_pth}"
# 遍历四个布尔开关，未显式配置的 AUTO_TEST 默认0、SAVE_PNG 默认1、USE_AMP 默认0。
for flag in "$SMOKE_TEST" "${AUTO_TEST:-0}" "${SAVE_PNG:-1}" "${USE_AMP:-0}"; do
  # 只允许字符串0或1；否则向 stderr 输出错误并以状态码2退出。|| 表示前面的检查失败才执行错误块。
  [[ "$flag" == 0 || "$flag" == 1 ]] || { echo 'SMOKE_TEST/AUTO_TEST/SAVE_PNG/USE_AMP must be 0 or 1' >&2; exit 2; }
# 结束开关校验循环。
done
# 冒烟实验强制放入项目 smoke_runs，避免污染正式模型权重；即使配置 OUTPUT_ROOT 也会被此分支覆盖。
if [[ "$SMOKE_TEST" == 1 ]]; then OUTPUT_ROOT="$PROJECT_DIR/smoke_runs"; fi
# 构造 Bash 参数数组；每个带引号的值独立传给 Python，避免路径空格导致参数拆分。train 是子命令；--dataset 数据集；--data-root 数据根；--pretrained 初始化权重；--size 输入尺寸；--batch 批量；--seed 种子；--workers 加载进程；--topn 保留权重数；--device 设备；--output-root 实验目录根。
args=(train --dataset "$DATASET_NAME" --data-root "$ROOT_PATH" --pretrained "$PRETRAINED_WEIGHT" --size "$IMG_SIZE" --batch "$BATCH_SIZE" --seed "$SEED" --workers "$NUM_WORKERS" --device "$DEVICE" --output-root "$OUTPUT_ROOT")
# 只有 Synapse 使用下面的患者级共享 JSON 划分；ACDC 使用数据集已有列表。
# Synapse: 原作者18例训练、12例评价。Python直接读取公共数据目录中的
# train.txt 和 test_vol.txt；不再自动生成或要求 synapse_fixed.json。
# 历史 SPLIT/CREATE_SPLIT/VAL_MODE/VAL_VOLUME_DIR 环境变量不再传入。
if [[ "$DATASET_NAME" == Synapse ]]; then
  TOPN_ENABLED="${TOPN_ENABLED:-1}"
  TOPN="${TOPN:-5}"
  TOPN_DICE_THRESHOLD="${TOPN_DICE_THRESHOLD:-0.0}"
  SAVE_LAST="${SAVE_LAST:-0}"
  [[ "$SAVE_LAST" == 0 || "$SAVE_LAST" == 1 ]] || { echo 'SAVE_LAST must be 0 or 1' >&2; exit 2; }
  [[ "$TOPN_ENABLED" == 0 || "$TOPN_ENABLED" == 1 ]] || { echo 'TOPN_ENABLED must be 0 or 1' >&2; exit 2; }
  args+=(--topn "$TOPN" --topn-enabled "$TOPN_ENABLED" --topn-dice-threshold "$TOPN_DICE_THRESHOLD" --save-last "$SAVE_LAST")
  echo "[CONFIG] SAVE_LAST=$SAVE_LAST"
  echo '[PROTOCOL] Synapse: original 18 train / 12 shared validation and evaluation cases; no independent third split'
fi
# 标签核验依据非空才传入 Python；冒烟允许省略，正式训练由 Python 检查。
# BASE_LR 非空才传 --lr；否则使用 Python 自动缩放值，例如 batch6 对应0.0025。显式值优先。
[[ -z "${BASE_LR:-}" ]] || args+=(--lr "$BASE_LR")
# MAX_EPOCHS 非空才传 --epochs；epoch 表示遍历一次训练集，实际迭代预算为轮数乘 DataLoader 长度。
[[ -z "${MAX_EPOCHS:-}" ]] || args+=(--epochs "$MAX_EPOCHS")
# MAX_ITERATIONS 非空才传 --iterations；一次迭代对应一个 batch 的优化步骤。与 MAX_EPOCHS 互斥；两者都不设时 Synapse14000、ACDC20000。
[[ -z "${MAX_ITERATIONS:-}" ]] || args+=(--iterations "$MAX_ITERATIONS")
# USE_AMP=1 才追加 --amp，启用 CUDA 自动混合精度；默认关闭。不是改变网络结构。
[[ "${USE_AMP:-0}" != 1 ]] || args+=(--amp)
# 冒烟时追加 --smoke 和 --max-batches（默认2次优化）；RANDOM_INIT_SMOKE=1 才允许随机初始化，仅用于流程检查，不能作为正式模型。
if [[ "$SMOKE_TEST" == 1 ]]; then args+=(--smoke --max-batches "${MAX_TRAIN_BATCHES:-2}"); [[ "${RANDOM_INIT_SMOKE:-0}" != 1 ]] || args+=(--random-init); fi
# Fail before long training if dependencies required for automatic figures are missing.
# 启动前导入关键依赖及真实网络类，并检查 torch.load 支持 weights_only 参数；这只是接口检查，不证明 GPU、数据和权重已经通过验收。
# 启动前先记录实际传入参数，即使依赖预检失败也能在控制台日志追溯。
# 这三个仅用于实验元数据，不改变原有参数解析或自动测试行为。
export TRANSUNET_AUTO_TEST="${AUTO_TEST:-0}"
export TRANSUNET_SAVE_PNG="${SAVE_PNG:-1}"
export TRANSUNET_TEST_OUTPUT_ROOT="${TEST_OUTPUT_ROOT:-}"
printf '[LAUNCH] CUDA_VISIBLE_DEVICES=%s CONDA_PREFIX=%s AUTO_TEST=%s SAVE_PNG=%s TEST_OUTPUT_ROOT=%s\n' "$CUDA_VISIBLE_DEVICES" "${CONDA_PREFIX:-}" "$TRANSUNET_AUTO_TEST" "$TRANSUNET_SAVE_PNG" "$TRANSUNET_TEST_OUTPUT_ROOT"
printf '[LAUNCH] '; printf '%q ' "$PYTHON_BIN" -m medical.run "${args[@]}"; printf '\n'
"$PYTHON_BIN" -c 'import inspect, torch, ml_collections, numpy, scipy, h5py, PIL; from networks.vit_seg_modeling import VisionTransformer; assert "weights_only" in inspect.signature(torch.load).parameters, "PyTorch 2.x required for safe checkpoint loading"'
# 仅当自动测试和 PNG 绘图同时开启时提前检查绘图库，避免长时间训练结束后才发现依赖缺失。
if [[ "$DATASET_NAME" == ACDC && "${AUTO_TEST:-0}" == 1 && "${SAVE_PNG:-1}" == 1 ]]; then
  # 调用 check_overlay 检查实际染色库是否可用。
  "$PYTHON_BIN" -c 'from medical.visualize import check_overlay; check_overlay()'
# 结束绘图库预检分支。
fi
# 用与实际训练完全相同的参数请求 Python 生成唯一实验路径；--print-run-dir 只打印路径，不创建目录、不读取训练数据。
RUN_DIR="$("$PYTHON_BIN" -m medical.run "${args[@]}" --print-run-dir)"
# 把生成的完整路径作为 --out 追加，保证实际训练和后续 best.json 查找使用同一目录。
args+=(--out "$RUN_DIR")
# 打印 RUN_DIR 和可复查的完整启动命令；printf %q 对参数进行 Bash 转义，便于检查空格等特殊字符。
printf 'RUN_DIR=%s\n' "$RUN_DIR"; printf '%q ' "$PYTHON_BIN" -m medical.run "${args[@]}"; printf '\n'
# 后台监督进程或队列内部同步执行训练；数组展开保留参数边界。训练失败时严格模式阻止继续自动测试。
"$PYTHON_BIN" -m medical.run "${args[@]}"
# AUTO_TEST=1 时才在成功训练后自动执行下一阶段；默认只训练。
if [[ "$DATASET_NAME" == ACDC && "${AUTO_TEST:-0}" == 1 ]]; then
  # 门槛过高可能导致空榜。训练已经成功，不伪造best，不让后续测试报缺文件。
  if [[ ! -f "$RUN_DIR/best.json" ]]; then
    echo '[WARNING] No best.json; automatic best test skipped.' >&2
    exit 0
  fi
  CKPT="$("$PYTHON_BIN" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(p/json.loads((p/"best.json").read_text())["checkpoint"])' "$RUN_DIR")"
  # 导出 CKPT，使后续子 shell 的测试脚本可以读取。
  export CKPT
  # 冒烟与正式训练的后续评价必须隔离。
  if [[ "$SMOKE_TEST" == 1 ]]; then
    # 冒烟只评价1个病例（Synapse原12例评价集，ACDC独立验证集），默认最多保存3张PNG切片；禁止作为正式测试结果。
    export PHASE=val MAX_VALID_CASES=1 MAX_PNG_SLICES="${MAX_PNG_SLICES:-3}"
    # 空 TEST_ROOT 让测试产物默认保存于当前冒烟 checkpoint 目录下的 test_results。
    TEST_ROOT=""
  # 否则进入正式训练完成后的测试分支。
  else
    # 正式测试使用 test 阶段且限制为0（全部病例）；不会仅抽取一个病例。
    export PHASE=test MAX_VALID_CASES=0
    # TEST_OUTPUT_ROOT 可显式覆盖自动正式测试根目录；默认空，结果归属当前训练目录。
    TEST_ROOT="${TEST_OUTPUT_ROOT:-}"
  # 结束冒烟/正式分支。
  fi
  # 导出 SAVE_PNG，默认1；设0仍保留无损预测及指标，只关闭 PNG 绘图。
  export SAVE_PNG="${SAVE_PNG:-1}"
  # 调用公共测试脚本并传递数据集；仅对该子命令设置 OUTPUT_ROOT，空值意味着使用 checkpoint 同级 test_results。
  TRANSUNET_FOREGROUND=1 OUTPUT_ROOT="$TEST_ROOT" bash "$PROJECT_DIR/sh/medical_test.sh" "$DATASET_NAME"
# 结束自动测试分支。
fi
