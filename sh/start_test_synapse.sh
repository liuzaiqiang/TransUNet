#!/usr/bin/env bash
# 专用入口：测试 Synapse。修改参数时通过环境变量传入，公共逻辑在 medical_test.sh。
# 示例：TRAIN_RUN_DIR=/实际训练目录 SAVE_PNG=1 bash sh/start_test_synapse.sh
# 启用严格模式：命令失败、未定义变量及管道错误尽早暴露。
set -euo pipefail
# exec 用新的 Bash 进程替换当前启动器；dirname "$0" 定位本脚本所在目录，调用同目录公共脚本；末尾数据集名作为 $1 传入。所有外部环境变量继续传递；本入口不定义网络或超参数。
exec bash "$(dirname "$0")/medical_test.sh" Synapse
