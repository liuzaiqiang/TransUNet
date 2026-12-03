#!/usr/bin/env bash
# 单次任务统一后台监督入口；不在父进程激活Conda或导入PyTorch。
# 内部worker和队列显式使用TRANSUNET_FOREGROUND=1，避免递归启动后台任务。
set -euo pipefail
set +m
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ "${1:-}" == --worker ]]; then
  JOB_DIR="$2"; KIND="$3"; DATASET="$4"
  CHILD_PID=''
  STOPPED=0
  # supervisor是独立进程组的组长，所有训练/自动测试进程继承此组。
  # EXIT记录真实退出码，包括Conda/依赖预检失败；不以后台启动成功冒充训练成功。
  finish() {
    local rc=$? state=FAILED
    trap - EXIT
    if (( STOPPED )); then state=INTERRUPTED; elif (( rc == 0 )); then state=SUCCESS; fi
    printf '%s\n' "$rc" > "$JOB_DIR/exit_code.txt"
    printf '%s\n' "$state" > "$JOB_DIR/state.txt.tmp"
    mv -f "$JOB_DIR/state.txt.tmp" "$JOB_DIR/state.txt"
    printf '[JOB] %s exit_code=%s time=%s\n' "$state" "$rc" "$(date '+%F %T')"
    exit "$rc"
  }
  stop() {
    local rc="$1"
    STOPPED=1
    trap '' TERM INT
    # 停止整个任务组（包括DataLoader子进程及可能正在运行的自动测试）。
    kill -TERM -- "-$$" 2>/dev/null || true
    if [[ -n "$CHILD_PID" ]]; then wait "$CHILD_PID" 2>/dev/null || true; fi
    exit "$rc"
  }
  trap finish EXIT
  trap 'stop 143' TERM
  trap 'stop 130' INT
  printf 'RUNNING\n' > "$JOB_DIR/state.txt"
  printf '[JOB] START kind=%s dataset=%s PID=%s time=%s\n' "$KIND" "$DATASET" "$$" "$(date '+%F %T')"
  TRANSUNET_FOREGROUND=1 PYTHONUNBUFFERED=1 bash "$SCRIPT_DIR/medical_${KIND}.sh" "$DATASET" &
  CHILD_PID=$!
  printf '%s\n' "$CHILD_PID" > "$JOB_DIR/child.pid"
  if wait "$CHILD_PID"; then exit 0; else exit "$?"; fi
fi

# 父进程只校验启动参数、建立日志/PID目录，然后nohup返回。
KIND="${1:-}"; DATASET="${2:-}"
case "$KIND" in train|test) ;; *) echo '[ERROR] invalid job kind' >&2; exit 2 ;; esac
case "$DATASET" in Synapse|ACDC) ;; *) echo '[ERROR] invalid dataset' >&2; exit 2 ;; esac
[[ "${TRANSUNET_FOREGROUND:-0}" == 0 ]] || { echo '[ERROR] TRANSUNET_FOREGROUND must be 0 or 1' >&2; exit 2; }
for cmd in nohup setsid; do
  command -v "$cmd" >/dev/null || { echo "[ERROR] missing $cmd" >&2; exit 2; }
done
mkdir -p "$PROJECT_DIR/logs"
JOB_DIR="$(mktemp -d "$PROJECT_DIR/logs/launch_${KIND}_${DATASET}_$(date +%Y%m%d_%H%M%S)_XXXXXX.d")"
LOG_FILE="$JOB_DIR/console.log"
: > "$LOG_FILE"
printf 'STARTED\n' > "$JOB_DIR/state.txt"
nohup setsid bash "$SCRIPT_DIR/medical_job.sh" --worker "$JOB_DIR" "$KIND" "$DATASET" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$JOB_DIR/job.pid"
printf 'PID=%s\nPID_FILE=%s\nLOG_FILE=%s\nSTATUS_FILE=%s\nJOB_DIR=%s\n' "$PID" "$JOB_DIR/job.pid" "$LOG_FILE" "$JOB_DIR/state.txt" "$JOB_DIR"
