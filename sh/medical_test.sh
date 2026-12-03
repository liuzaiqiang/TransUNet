#!/usr/bin/env bash
# 公共测试调度器：从指定权重恢复配置，计算指标并可选生成可视化。
# 示例：TRAIN_RUN_DIR=/实际训练目录 SAVE_PNG=1 bash sh/start_test_synapse.sh
# 严格模式：失败、未定义变量及管道错误尽早暴露。
set -euo pipefail
# 加载公共路径、Python 环境、GPU 和设备设置。
source "$(dirname "${BASH_SOURCE[0]}")/medical_common.sh"
# $1 为数据集名称，由专用测试入口传入。
DATASET_NAME="$1"
# 只有 CKPT 未指定且 TRAIN_RUN_DIR 非空时，才从训练目录自动选择 best；显式 CKPT 优先。
if [[ -z "${CKPT:-}" && -n "${TRAIN_RUN_DIR:-}" ]]; then
  # Python 读取 best.json，取得 checkpoint 文件名并拼接绝对路径；不会自动扫描整个 model_pth 或选择最新权重。
  CKPT="$("$PYTHON_BIN" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]).resolve(); print(p/json.loads((p/"best.json").read_text())["checkpoint"])' "$TRAIN_RUN_DIR")"
# 结束自动选权重分支。
fi
# 要求 CKPT 非空；既没指定 CKPT 又没提供有效 TRAIN_RUN_DIR 时立即报错。
: "${CKPT:?Set CKPT or TRAIN_RUN_DIR to validation-selected checkpoint}"
# 检查权重文件存在；不存在则 stderr 报错、退出码2。
if [[ ! -f "$CKPT" ]]; then echo "Missing checkpoint: $CKPT" >&2; exit 2; fi
# 默认正式测试 test；PHASE=val 可运行独立验证集评价，冒烟权重只允许 val。
PHASE="${PHASE:-test}"
# 构造 Python 测试参数数组：test 子命令、数据集、阶段、checkpoint 和计算设备。网络参数、数据路径及划分从 checkpoint 配置恢复。
args=(test --dataset "$DATASET_NAME" --phase "$PHASE" --checkpoint "$CKPT" --device "$DEVICE")
# By default the Python entry places results beside this checkpoint, as EMCAD does.
# Explicit output roots remain supported for standalone testing.
# 默认结果保存在 checkpoint 同级 test_results；只有 OUTPUT_ROOT 非空才覆盖。
if [[ -n "${OUTPUT_ROOT:-}" ]]; then
  # 显式覆盖时追加数据集子目录，再由 Python 生成唯一测试运行目录。
  args+=(--output-root "$OUTPUT_ROOT/$DATASET_NAME")
# 结束输出路径覆盖分支。
fi
# SAVE_PNG 默认1；开启时传 --overlay；PNG_STRIDE 默认1（每张切片），MAX_PNG_SLICES 默认0（不额外限张数）。仅控制绘图，不改变指标计算范围。
[[ "${SAVE_PNG:-1}" != 1 ]] || args+=(--overlay --png-stride "${PNG_STRIDE:-1}" --max-png-slices "${MAX_PNG_SLICES:-0}")
# MAX_VALID_CASES 非空时传 --limit；0表示全部病例，正数用于验证调试，正式 test 禁止截断。
[[ -z "${MAX_VALID_CASES:-}" ]] || args+=(--limit "$MAX_VALID_CASES")
# 打印实际 checkpoint，exec 用 Python 替换当前 shell 进程，退出状态直接返回；没有自动后台运行。
printf 'CHECKPOINT=%s\n' "$CKPT"; exec "$PYTHON_BIN" -m medical.run "${args[@]}"
