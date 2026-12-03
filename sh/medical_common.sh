#!/usr/bin/env bash
# 公共环境配置：由训练、测试脚本 source，不需要单独执行。
# 示例：CUDA_VISIBLE_DEVICES=1 CONDA_BASE=/root/anaconda3 CONDA_ENV_PREFIX=/root/anaconda3/envs/sld_emcad bash sh/start_train_synapse.sh
# 严格模式：-e 遇到未处理的失败退出；-u 未定义变量报错；pipefail 让管道任一环节失败可被发现。条件判断中的失败不一定触发 -e。
set -euo pipefail
# BASH_SOURCE[0] 是当前被 source 的文件位置，不是外层启动器；dirname 取 sh 目录，/.. 回到项目根目录，pwd 输出绝对路径。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 切换工作目录到项目根目录，保证 python -m medical.run 能找到本项目包；不依赖用户从哪个目录启动。
cd "$PROJECT_DIR"
# 从项目根目录向上四级定位公共资源目录。数据集、预训练权重、共享划分默认从这里读取，不是从 sh 目录向上四级。
SHARED_ROOT="$(cd "$PROJECT_DIR/../../../.." && pwd)"
# 禁止 Python 自动加载用户级 site-packages，减少 ~/.local 中旧依赖干扰；不会替代 Conda 环境管理。
export PYTHONNOUSERSITE=1
# GPU 可见性：默认物理卡0；外部 CUDA_VISIBLE_DEVICES=1 可选择卡1。进程内可见卡通常重新编号为 cuda:0；此设置本身不启用多卡训练。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 只要两个 Conda 配置中任一个非空，就进入显式激活分支；都不设置则沿用当前环境。
if [[ -n "${CONDA_BASE:-}" || -n "${CONDA_ENV_PREFIX:-}" ]]; then
  # 冒号是空操作；${变量:?提示} 要求变量非空，否则立即报错。两个路径必须成对配置，例如 /root/anaconda3 和 /root/anaconda3/envs/sld_emcad。
  : "${CONDA_BASE:?Set CONDA_BASE}" "${CONDA_ENV_PREFIX:?Set CONDA_ENV_PREFIX}"
  # source 加载 Conda 的 shell 函数，再激活指定环境；分号分隔两条命令。不会自动创建环境或安装依赖。
  source "$CONDA_BASE/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV_PREFIX"
# 结束 Conda 条件分支。
fi
# Python 解释器默认 python，可用 PYTHON_BIN=/绝对路径/python 覆盖；应与已安装 PyTorch 的环境一致。
PYTHON_BIN="${PYTHON_BIN:-python}"
# 计算设备默认 cuda；DEVICE=cpu 可用于小规模检查，但正式训练通常使用 GPU。与 CUDA_VISIBLE_DEVICES 的作用不同。
DEVICE="${DEVICE:-cuda}"
# 生成秒级日期及 Bash 随机数。当前正式实验目录由 Python experiment_paths 另行生成唯一标识，此 TS 为保留变量。
TS="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
