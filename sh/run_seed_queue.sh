#!/usr/bin/env bash
# TransUNet 多随机种子串行队列，参考 EMCAD 的 sh/run_seed_queue.sh。
# 用法：bash sh/run_seed_queue.sh synapse 2222 3407 5678
#       AUTO_TEST=1 CUDA_DEVICE=0 bash sh/run_seed_queue.sh acdc 2222 3407 5678
# 队列默认前台运行；可用外部 nohup 将整个队列置于后台。
# 不 source 含 exec 的启动器：独立子进程退出后才能安全启动下一个 seed。
# AUTO_TEST 沿用单次启动器默认值（0）；设1时等待训练及随后自动测试全部结束。
# CONTINUE_ON_ERROR=0 遇错即停；1 记录失败并继续，最终仍返回非零。
set -euo pipefail
# 关闭 job control，确保 setsid 启动的异步子进程不是已有进程组的组长。
# 每个 seed 使用独立会话，收到 TERM/INT 时可以停止该次训练及其子进程。
set +m

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
if (( $# < 2 )); then
  echo '用法: bash sh/run_seed_queue.sh <synapse|acdc> <seed1> [seed2 ...]' >&2
  exit 2
fi
DATASET_KEY="${1,,}"
shift
case "$DATASET_KEY" in
  synapse|acdc) LAUNCHER="$SCRIPT_DIR/start_train_${DATASET_KEY}.sh" ;;
  *) echo "[ERROR] 不支持的数据集: $DATASET_KEY（仅 synapse/acdc）" >&2; exit 2 ;;
esac
[[ -f "$LAUNCHER" ]] || { echo "[ERROR] 启动器不存在: $LAUNCHER" >&2; exit 2; }
command -v setsid >/dev/null || { echo '[ERROR] 缺少 setsid（Linux util-linux）' >&2; exit 2; }
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
AUTO_TEST="${AUTO_TEST:-0}"
# Synapse不再执行训练后自动测试；ACDC继续沿用AUTO_TEST配置。
if [[ "$DATASET_KEY" == synapse ]]; then
  AUTO_TEST=0
fi
for flag in "$CONTINUE_ON_ERROR" "$AUTO_TEST"; do
  [[ "$flag" == 0 || "$flag" == 1 ]] || { echo '[ERROR] CONTINUE_ON_ERROR/AUTO_TEST 必须为0或1' >&2; exit 2; }
done
# 同时支持 EMCAD 的 CUDA_DEVICE 和现有 CUDA_VISIBLE_DEVICES；不覆盖用户明确指定的后者。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${CUDA_DEVICE:-0}}"
export AUTO_TEST PYTHONUNBUFFERED=1
# NumPy seed 取值为0~2^32-1。允许重复 seed，按给定顺序逐次执行。
SEEDS=()
for raw in "$@"; do
  [[ "$raw" =~ ^[0-9]{1,10}$ ]] || { echo "[ERROR] 非法 seed: $raw" >&2; exit 2; }
  seed=$((10#$raw))
  (( seed <= 4294967295 )) || { echo "[ERROR] seed 超出 NumPy 范围: $raw" >&2; exit 2; }
  SEEDS+=("$seed")
done

# 队列摘要集中在项目 logs/，各 seed 的完整控制台日志和状态表在同名 .d 目录。
# 现有 Python 自己生成的超参数目录、训练日志、TopN、best.json 完全不受影响。
mkdir -p "$PROJECT_DIR/logs"
QUEUE_DIR="$(mktemp -d "$PROJECT_DIR/logs/seed_queue_${DATASET_KEY}_$(date +%Y%m%d_%H%M%S)_XXXXXX.d")"
QUEUE_LOG="${QUEUE_DIR%.d}.log"
STATUS_FILE="$QUEUE_DIR/status.tsv"
printf '%s\n' "$$" > "$QUEUE_DIR/queue.pid"
printf 'seed\tstatus\texit_code\tstart\tend\trun_dir\tconsole_log\n' > "$STATUS_FILE"
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$QUEUE_LOG"; }
ACTIVE_PID=''
ACTIVE_SEED=''
ACTIVE_START=''
ACTIVE_LOG=''
FAILED=()
DONE_COUNT=0
RUN_INDEX=0

# 从本次独立控制台日志读取第一个 RUN_DIR；自动测试还会打印自己的 RUN_DIR，不能混用。
record_status() {
  local state="$1" rc="$2" run_dir=''
  if [[ -f "$ACTIVE_LOG" ]]; then
    run_dir="$(awk '/^RUN_DIR=/{sub(/^RUN_DIR=/, ""); print; exit}' "$ACTIVE_LOG")"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$ACTIVE_SEED" "$state" "$rc" "$ACTIVE_START" "$(date '+%F %T')" "$run_dir" "$ACTIVE_LOG" >> "$STATUS_FILE"
}
stop_queue() {
  local name="$1" rc="$2"
  trap '' INT TERM
  log "[QUEUE] 收到 $name，停止 seed=${ACTIVE_SEED:-none} PID=${ACTIVE_PID:-none}"
  if [[ -n "$ACTIVE_PID" ]]; then
    # setsid 建立独立进程组；若尚未完成 setsid，则回退停止直接子进程。
    kill -TERM -- "-$ACTIVE_PID" 2>/dev/null || kill -TERM "$ACTIVE_PID" 2>/dev/null || true
    wait "$ACTIVE_PID" 2>/dev/null || true
    record_status INTERRUPTED "$rc"
    rm -f "$QUEUE_DIR/active.pid"
  fi
  printf 'INTERRUPTED\n' > "$QUEUE_DIR/state.txt"
  exit "$rc"
}
trap 'stop_queue INT 130' INT
trap 'stop_queue TERM 143' TERM
printf 'RUNNING\n' > "$QUEUE_DIR/state.txt"
log "[QUEUE] PID=$$ dataset=$DATASET_KEY seeds=${SEEDS[*]} GPU=$CUDA_VISIBLE_DEVICES AUTO_TEST=$AUTO_TEST CONTINUE_ON_ERROR=$CONTINUE_ON_ERROR"
log "[QUEUE] RUN_PURPOSE=${RUN_PURPOSE:-未填写}"
log "[QUEUE] LOG=$QUEUE_LOG STATUS=$STATUS_FILE"
for seed in "${SEEDS[@]}"; do
  RUN_INDEX=$((RUN_INDEX+1))
  ACTIVE_SEED="$seed"
  ACTIVE_START="$(date '+%F %T')"
  # 每个队列位置拥有独立日志；重复seed也绝不覆盖先前日志。
  printf -v ACTIVE_LOG '%s/run_%03d_seed_%s.log' "$QUEUE_DIR" "$RUN_INDEX" "$seed"
  log "[QUEUE] START run=$RUN_INDEX seed=$seed console=$ACTIVE_LOG"
  # 环境变量仅覆盖 seed；同队列的其他超参数继承同一配置。
  # 单次启动器默认后台；队列强制同步，含可选AUTO_TEST，wait获取完整任务退出码。
  # 不通过 ps/kill -0 轮询 PID，不会误把启动器返回当成训练完成。
  TRANSUNET_FOREGROUND=1 SEED="$seed" setsid bash "$LAUNCHER" > "$ACTIVE_LOG" 2>&1 < /dev/null &
  ACTIVE_PID=$!
  printf '%s\n' "$ACTIVE_PID" > "$QUEUE_DIR/active.pid"
  log "[QUEUE] WAIT run=$RUN_INDEX seed=$seed PID=$ACTIVE_PID"
  if wait "$ACTIVE_PID"; then
    rc=0
  else
    rc=$?
  fi
  ACTIVE_PID=''
  rm -f "$QUEUE_DIR/active.pid"
  if (( rc == 0 )); then
    record_status SUCCESS 0
    DONE_COUNT=$((DONE_COUNT+1))
    log "[QUEUE] SUCCESS run=$RUN_INDEX seed=$seed"
  else
    record_status FAILED "$rc"
    FAILED+=("run=$RUN_INDEX,seed=$seed,exit=$rc")
    log "[QUEUE] FAILED run=$RUN_INDEX seed=$seed exit_code=$rc（详见 $ACTIVE_LOG）"
    if [[ "$CONTINUE_ON_ERROR" == 0 ]]; then
      printf 'FAILED\n' > "$QUEUE_DIR/state.txt"
      log '[QUEUE] 失败即停止，未启动后续种子。'
      exit "$rc"
    fi
  fi
  ACTIVE_SEED=''
done
if (( ${#FAILED[@]} )); then
  printf 'FAILED\n' > "$QUEUE_DIR/state.txt"
  log "[QUEUE] 完成但存在失败: ${FAILED[*]} success=$DONE_COUNT/${#SEEDS[@]}"
  exit 1
fi
printf 'SUCCESS\n' > "$QUEUE_DIR/state.txt"
log "[QUEUE] 全部种子完成 success=$DONE_COUNT/${#SEEDS[@]}"
