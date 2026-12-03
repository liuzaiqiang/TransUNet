#!/usr/bin/env bash
# 专用入口：训练 Synapse。修改参数时通过环境变量传入，公共逻辑在 medical_train.sh。
# 示例：BATCH_SIZE=6 SEED=1234 bash sh/start_train_synapse.sh
# 启用严格模式：命令失败、未定义变量及管道错误尽早暴露。
# [原始第5行；模块顶层]本行开启Bash严格执行模式，未处理的失败、未定义变量及管道错误尽早暴露。判断语句中被显式处理的失败可能不会引起退出，因此它不能替代对参数和文件的显式校验。此配置在当前脚本进程内生效，有助于阻止失败的训练继续进入自动测试。本文件只是数据集专用入口，调用同目录公共训练或测试脚本，并将数据集名作为位置参数传入。它没有额外定义神经网络，不负责创建数据划分或执行指标计算；可继承外部环境变量，真正计算由Python负责。建议在服务器上先查看当前变量解析后的真实值，再检查传给下一层的参数及输出位置。尤其要区分默认值与显式覆盖、共享初始化权重与训练生成的权重、正式实验与调试实验，避免误将不同设置的结果放在同一目录。原始执行语句保留在下一行；注释不改变当前行为。
set -euo pipefail

# ==================== 主要训练参数 ====================
# 原论文：batch=24、初始LR=0.01、Synapse训练14000次迭代。
# 原作者Synapse公开trainer按max_epochs控制，默认150轮；ACDC的150轮为本工程统一配置。
# 在这里直接修改默认训练轮数，例如150、300、400；不是上限。
DEFAULT_MAX_EPOCHS=150
# 迭代预算默认留空；若需要按论文迭代数训练，可填写14000。
export MAX_ITERATIONS="${MAX_ITERATIONS:-}"
# 外部传入的MAX_EPOCHS优先；两种预算均未指定时使用上面的默认轮数。
export MAX_EPOCHS="${MAX_EPOCHS:-}"
if [[ -z "$MAX_EPOCHS" && -z "$MAX_ITERATIONS" ]]; then
  export MAX_EPOCHS="$DEFAULT_MAX_EPOCHS"
fi
# 两种预算同时非空时，沿用原Python互斥检查。

export IMG_SIZE="${IMG_SIZE:-224}"
export BATCH_SIZE="${BATCH_SIZE:-6}"       # 论文为24；保留当前单卡适配值6
export BASE_LR="${BASE_LR:-}"             # 空=0.01*BATCH_SIZE/24；batch6为0.0025，batch24为0.01
export NUM_WORKERS="${NUM_WORKERS:-8}"
export SEED="${SEED:-1234}"              # 队列传入的SEED优先
export USE_AMP="${USE_AMP:-0}"

# =====================================================
# exec 用新的 Bash 进程替换当前启动器；dirname "$0" 定位本脚本所在目录，调用同目录公共脚本；末尾数据集名作为 $1 传入。所有外部环境变量继续传递；本入口不定义网络，主要训练超参数在上方集中配置。
# [原始第7行；模块顶层]exec使用目标命令替换当前Shell进程，成功后不会回到本脚本的下一条语句。调用公共脚本时位置参数和已导出的环境变量传入目标；运行状态由最终程序决定。需要区分这与后台启动，exec自身没有使程序脱离终端，也不保证关闭终端后继续执行。本文件只是数据集专用入口，调用同目录公共训练或测试脚本，并将数据集名作为位置参数传入。它没有额外定义神经网络，不负责创建数据划分或执行指标计算；可继承外部环境变量，真正计算由Python负责。建议在服务器上先查看当前变量解析后的真实值，再检查传给下一层的参数及输出位置。尤其要区分默认值与显式覆盖、共享初始化权重与训练生成的权重、正式实验与调试实验，避免误将不同设置的结果放在同一目录。原始执行语句保留在下一行；注释不改变当前行为。
# Synapse专用动态TopN配置。默认开启，N=5，百分制门槛75；可在启动时显式覆盖。
# 榜满后严格超过末位验证Dice才触发完整评价，同分保留更早的epoch。
export TOPN_ENABLED="${TOPN_ENABLED:-1}"
export TOPN="${TOPN:-5}"
export TOPN_DICE_THRESHOLD="${TOPN_DICE_THRESHOLD:-75}"
# 0：不额外保存最后一轮；1：训练正常结束时保存last.pth（独立于TopN）。
export SAVE_LAST="${SAVE_LAST:-1}"
exec bash "$(dirname "$0")/medical_train.sh" Synapse
