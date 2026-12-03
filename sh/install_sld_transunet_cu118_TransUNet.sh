#!/usr/bin/env bash
# TransUNet codex_deal_1 专用环境安装器；Linux x86_64 / NVIDIA CUDA。
# 可放在任意目录；已有 Conda base：bash install_sld_transunet_cu118_fixed.sh
# 若需同时验收真实项目代码，可设置 PROJECT_DIR=/完整TransUNet根目录。
# 默认后台安装；--foreground 为前台调试。只创建新环境，不更新 base 或 EMCAD。
# 原作者 README: Python 3.7；requirements.txt: torch 1.4.0 / torchvision 0.5.0。
# 现有 RTX 3090 Ti (Ampere) 与当前分支的 inference_mode、weights_only 及 AMP 接口需要兼容性适配。
# 采用 PyTorch 2.0.1+cu118 / torchvision 0.15.2+cu118 / Python 3.10.20；不是原论文逐版本环境。
# 注意：历史 PyTorch 存在已知反序列化安全漏洞，仅加载可信来源、自己生成的 PTH；不能用 weights_only 当作安全隔离。
# 不安装系统 CUDA Toolkit，不升级 NVIDIA 驱动，不改网络结构及训练参数。
# 审计基点：liuzaiqiang/TransUNet@6e6f01eb9d60e09878b33e42fc39df522f74c977
set -Eeuo pipefail

# ===== 常用配置：均可通过环境变量覆盖，无需修改源码 =====
ENV_NAME="${ENV_NAME:-sld_transunet}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10.20}"
CONDA_MIRROR="${CONDA_MIRROR:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main}"
PIP_MIRROR="${PIP_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TORCH_MIRROR="${TORCH_MIRROR:-https://download.pytorch.org/whl/cu118}"
# 默认仅可见物理GPU 0，避免安装验收抢占其他训练卡；可显式指定 1 或 0,1。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
CHECK_BATCH="${CHECK_BATCH:-1}"
# 1 = 必须实际加载官方NPZ；0 = 缺失时明确以随机初始化做架构验收。
REQUIRE_PRETRAINED="${REQUIRE_PRETRAINED:-0}"
# 1 = 额外执行真实数据只读预检；0 = 只验收虚拟环境和模型，不读取真实数据集。
CHECK_REAL_DATA="${CHECK_REAL_DATA:-0}"
# ===== 路径与后台入口 =====
SCRIPT_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/$(basename -- "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname -- "$SCRIPT_PATH")"
# 父进程仅操作本地路径及启动 nohup；所有 Conda/Python/项目探测在子进程内执行。
# 未提供项目路径时允许独立安装环境；不会把临时文件夹错误地当成 TransUNet 根目录。
PROJECT_DIR="${PROJECT_DIR:-}"
if [[ -z "$PROJECT_DIR" ]]; then
  for candidate in "$SCRIPT_DIR/.." "$SCRIPT_DIR" "$PWD"; do
    if [[ -f "$candidate/medical/run.py" && -f "$candidate/networks/vit_seg_modeling.py" ]]; then
      PROJECT_DIR="$candidate"; break
    fi
  done
fi
export PROJECT_DIR ENV_NAME PYTHON_VERSION CONDA_MIRROR PIP_MIRROR TORCH_MIRROR CHECK_BATCH REQUIRE_PRETRAINED CHECK_REAL_DATA
LOG_ROOT="${INSTALL_LOG_ROOT:-${PROJECT_DIR:-$SCRIPT_DIR}/logs}"
mkdir -p -- "$LOG_ROOT"
LOG_ROOT="$(cd -- "$LOG_ROOT" && pwd -P)"
# 每次运行创建独立日志目录，即使同一秒启动也不互相覆盖。
if [[ -z "${RUN_LOG_DIR:-}" ]]; then
  RUN_LOG_DIR="$(mktemp -d "$LOG_ROOT/install_${ENV_NAME}_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
else
  mkdir -p -- "$RUN_LOG_DIR"
  RUN_LOG_DIR="$(cd -- "$RUN_LOG_DIR" && pwd -P)"
fi
export RUN_LOG_DIR
if [[ "${1:-}" != --foreground ]]; then
  # 不执行 conda info --base、Python 或网络操作。先创建日志，再启动后台子进程。
  # 即使 Conda 初始化缓慢，父进程也可以立即返回；失败由子进程的 trap 记录。
  : > "$RUN_LOG_DIR/install.log"
  : > "$RUN_LOG_DIR/launcher.log"
  printf '%s\n' STARTED > "$RUN_LOG_DIR/status.txt"
  nohup bash "$SCRIPT_PATH" --foreground "$@" >> "$RUN_LOG_DIR/launcher.log" 2>&1 < /dev/null &
  INSTALL_PID=$!
  printf '%s\n' "$INSTALL_PID" > "$RUN_LOG_DIR/installer.pid"
  printf '[STARTED] TransUNet 安装已转入后台（并非安装成功）。\nPID=%s\nLOG_DIR=%s\nMAIN_LOG=%s/install.log\n' "$INSTALL_PID" "$RUN_LOG_DIR" "$RUN_LOG_DIR"
  printf '查看进度: tail -F "%s/install.log"\n查看状态: cat "%s/status.txt"\n' "$RUN_LOG_DIR" "$RUN_LOG_DIR"
  exit 0
fi
shift
MAIN_LOG="$RUN_LOG_DIR/install.log"
: > "$MAIN_LOG"
printf '%s\n' "$$" > "$RUN_LOG_DIR/installer.pid"
# 总日志收集所有阶段及错误；单阶段日志独立保存，避免参考脚本的阶段日志错位。
exec > >(tee -a "$MAIN_LOG") 2>&1
STEP_NAME=bootstrap
STEP_LOG="$MAIN_LOG"
FAIL_LINE=unknown
FAIL_COMMAND=unknown
SUCCESS=0
LOCK_HELD=0
status_write() { printf '%s\n' "$1" > "$RUN_LOG_DIR/status.txt.tmp"; mv -f -- "$RUN_LOG_DIR/status.txt.tmp" "$RUN_LOG_DIR/status.txt"; }
finish() {
  local rc=$?
  trap - EXIT ERR
  if [[ "$LOCK_HELD" == 1 ]]; then rmdir -- "$LOCK_DIR" 2>/dev/null || true; fi
  if [[ "$rc" == 0 && "$SUCCESS" == 1 ]]; then
    if [[ "${PROJECT_CHECK:-0}" == 1 ]]; then status_write SUCCESS; else status_write 'SUCCESS_ENV_ONLY (project checks skipped)'; fi
    printf '[INSTALL SUCCESS] %s\n' "$(date '+%F %T %Z')"
  else
    [[ "$rc" != 0 ]] || rc=1
    status_write "FAILED stage=$STEP_NAME exit=$rc"
    printf '[INSTALL FAILED] stage=%s exit=%s\n阶段日志: %s\n总日志: %s\n' "$STEP_NAME" "$rc" "$STEP_LOG" "$MAIN_LOG" >&2
    if [[ -s "$RUN_LOG_DIR/first_error.txt" ]]; then
      echo "首个失败位置（不是外层 tee 管道）：" >&2
      cat "$RUN_LOG_DIR/first_error.txt" >&2
    else
      printf '失败位置: line=%s command=%s\n' "$FAIL_LINE" "$FAIL_COMMAND" >&2
    fi
    printf '若已创建环境，将保留现场，不自动删除或覆盖。\n' >&2
  fi
  exit "$rc"
}
trap finish EXIT
record_error() {
  local rc="$1" line="$2" cmd="$3"
  FAIL_LINE="$line"; FAIL_COMMAND="$cmd"
  printf '[ERROR] stage=%s line=%s exit=%s command=%s\n' "$STEP_NAME" "$line" "$rc" "$cmd" >&2
  # 子进程先记录真正失败命令；父进程管道的错误不得覆盖它。
  ( set -o noclobber; printf 'stage=%s\nline=%s\nexit=%s\ncommand=%s\n' "$STEP_NAME" "$line" "$rc" "$cmd" > "$RUN_LOG_DIR/first_error.txt" ) 2>/dev/null || true
}
trap 'record_error "$?" "$LINENO" "$BASH_COMMAND"' ERR
trap 'FAIL_COMMAND=INTERRUPTED; exit 130' INT
trap 'FAIL_COMMAND=TERMINATED; exit 143' TERM
fail() { printf '[ERROR] %s\n' "$*" >&2; return 1; }
# 通过管道输出阶段日志；pipefail 使子进程或 tee 失败都不能被忽略。
# 各阶段均使用显式环境 Python 路径，不依赖子 shell 中的激活状态。
step() {
  STEP_NAME="$1"; shift
  STEP_LOG="$RUN_LOG_DIR/$STEP_NAME.log"
  status_write "RUNNING stage=$STEP_NAME"
  printf '\n[STEP START] %s %s\n' "$STEP_NAME" "$(date '+%F %T %Z')"
  ( set -Eeuo pipefail; "$@" ) 2>&1 | tee -a "$STEP_LOG"
  printf '[STEP COMPLETE] %s %s\n' "$STEP_NAME" "$(date '+%F %T %Z')"
}
# 配置校验和 Conda 解析必须在主进程执行，以便下游阶段共享路径。
STEP_NAME=00_bootstrap
status_write "RUNNING stage=$STEP_NAME"
[[ $# == 0 ]] || fail '仅支持 --foreground；其他配置请通过环境变量传递。'
[[ "$ENV_NAME" =~ ^[A-Za-z0-9_-]+$ && "$ENV_NAME" != base ]] || fail 'ENV_NAME 必须为独立环境名，不能是 base。'
[[ "$CHECK_BATCH" =~ ^[1-9][0-9]*$ ]] || fail 'CHECK_BATCH 必须为正整数。'
for flag in "$REQUIRE_PRETRAINED" "$CHECK_REAL_DATA"; do [[ "$flag" == 0 || "$flag" == 1 ]] || fail '布尔开关只能为0或1。'; done
# 先使用明确配置或已激活 base 的现有变量，不启动 Conda Python 做路径探测。
# CONDA_EXE 通常为 /home/用户名/anaconda3/bin/conda；从它直接推导安装根目录。
# 不再调用 conda info --base；无法定位时要求明确的 CONDA_BASE。
echo '[BOOTSTRAP] 正在识别已有 Conda base（后台）'
if [[ -z "${CONDA_BASE:-}" ]]; then
  if [[ "${CONDA_DEFAULT_ENV:-}" == base && -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/conda" ]]; then
    CONDA_BASE="$CONDA_PREFIX"
  elif [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
    candidate="$(dirname -- "$(dirname -- "$CONDA_EXE")")"
    if [[ -x "$candidate/bin/conda" && -f "$candidate/etc/profile.d/conda.sh" ]]; then
      CONDA_BASE="$candidate"
    fi
  fi
fi
if [[ -z "${CONDA_BASE:-}" ]]; then
  candidate="$(type -P conda || true)"
  if [[ -n "$candidate" ]]; then
    candidate="$(dirname -- "$(dirname -- "$candidate")")"
    if [[ -x "$candidate/bin/conda" && -f "$candidate/etc/profile.d/conda.sh" ]]; then CONDA_BASE="$candidate"; fi
  fi
fi
if [[ -z "${CONDA_BASE:-}" ]]; then
  fail '无法从已激活环境定位 Conda。请显式传 CONDA_BASE=/home/用户名/anaconda3；无需重新安装 base。'
fi
CONDA_BASE="$(cd -- "$CONDA_BASE" && pwd -P)"
echo "[BOOTSTRAP] 已识别 CONDA_BASE=$CONDA_BASE"
CONDA_BIN="$CONDA_BASE/bin/conda"
[[ -x "$CONDA_BIN" && -x "$CONDA_BASE/bin/python" && -f "$CONDA_BASE/etc/profile.d/conda.sh" ]] || fail "Conda base 不完整：$CONDA_BASE"
ENV_PREFIX="${ENV_PREFIX:-$CONDA_BASE/envs/$ENV_NAME}"
# 规范化路径并明确拒绝 base 本身、已有环境、符号链接及根目录。
# realpath 只处理路径，不启动 base Python。-m 支持尚未创建的环境目录。
[[ ! -L "$ENV_PREFIX" ]] || fail "目标为符号链接，拒绝安装：$ENV_PREFIX"
ENV_PREFIX="$(realpath -m -- "$ENV_PREFIX")"
[[ "$ENV_PREFIX" != / && "$ENV_PREFIX" != "$CONDA_BASE" && "$ENV_PREFIX" != "$HOME" ]] || fail '不允许将环境安装到根目录、HOME或base。'
[[ ! -e "$ENV_PREFIX" && ! -L "$ENV_PREFIX" ]] || fail "目标环境或目录已存在，拒绝覆盖：$ENV_PREFIX"
mkdir -p -- "$(dirname -- "$ENV_PREFIX")"
LOCK_DIR="${ENV_PREFIX}.install.lock"
mkdir -- "$LOCK_DIR" || fail "已有同一目标的安装锁：$LOCK_DIR。确认没有安装进程后才可手工清理。"
LOCK_HELD=1
[[ ! -e "$ENV_PREFIX" && ! -L "$ENV_PREFIX" ]] || fail "目标环境已存在：$ENV_PREFIX"
PY="$ENV_PREFIX/bin/python"
export CONDA_BASE ENV_PREFIX PY
# 防止当前环境/PYTHONPATH/pip全局配置污染新环境；不会修改用户配置文件。
unset PYTHONPATH PYTHONHOME PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX PIP_CONSTRAINT PIP_REQUIREMENT PIP_TARGET PIP_PREFIX PIP_USER
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL="$PIP_MIRROR" PIP_DEFAULT_TIMEOUT=120 PIP_DISABLE_PIP_VERSION_CHECK=1
# 新环境路径置于 PATH 首位，构建包、运行子进程使用新环境工具。
export PATH="$ENV_PREFIX/bin:$PATH"
PROJECT_CHECK=0
SHARED_ROOT="${SHARED_ROOT:-}"
if [[ -n "$PROJECT_DIR" ]]; then
  PROJECT_DIR="$(cd -- "$PROJECT_DIR" && pwd -P)"
  PROJECT_CHECK=1
  SHARED_ROOT="${SHARED_ROOT:-$(cd -- "$PROJECT_DIR/../../../.." && pwd -P)}"
  PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-$SHARED_ROOT/pretrained_pth/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz}"
else
  PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-}"
  [[ "$CHECK_REAL_DATA" == 0 && "$REQUIRE_PRETRAINED" == 0 ]] || fail 'CHECK_REAL_DATA=1 或 REQUIRE_PRETRAINED=1 需要明确 PROJECT_DIR=/完整TransUNet根目录。'
  echo '[INFO] 未发现项目源码；仅安装并验证独立环境，项目级测试将明确标记 SKIP。'
fi
export PROJECT_DIR PROJECT_CHECK PRETRAINED_WEIGHT SHARED_ROOT
printf '[CONFIG] PROJECT_DIR=%s\nCONDA_BASE=%s\nENV_PREFIX=%s\nCUDA_VISIBLE_DEVICES=%s\nPYTHON_VERSION=%s\nPRETRAINED_WEIGHT=%s\n' "$PROJECT_DIR" "$CONDA_BASE" "$ENV_PREFIX" "$CUDA_VISIBLE_DEVICES" "$PYTHON_VERSION" "$PRETRAINED_WEIGHT"
cd -- "${PROJECT_DIR:-$SCRIPT_DIR}"

preflight() {
  [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail '仅支持 Linux x86_64 NVIDIA 服务器。'
  command -v nvidia-smi >/dev/null 2>&1 || fail 'nvidia-smi 不存在，请先配置 NVIDIA 驱动。'
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
  local drivers v
  drivers="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)"
  [[ -n "$drivers" ]] || fail 'nvidia-smi 未返回驱动版本。'
  while IFS= read -r v; do
    [[ "$(printf '%s\n' 520.61.05 "$v" | sort -V | head -n 1)" == 520.61.05 ]] || fail "驱动 $v 低于 本安装器要求的 CUDA 11.8 GA Linux 驱动版本 520.61.05。"
  done <<< "$drivers"
  # 使用 base Python 仅查询 Conda 环境清单，不向 base 安装任何包。
  echo '[PREFLIGHT] 正在检查 Conda 本身及已有环境清单（若阻塞，120秒后报错）'
  timeout --kill-after=10s 120s "$CONDA_BIN" --version
  timeout --kill-after=10s 120s "$CONDA_BIN" env list --json | "$CONDA_BASE/bin/python" -c 'import json,sys,os; name,target=sys.argv[1:]; envs=json.load(sys.stdin)["envs"]; bad=[p for p in envs if os.path.realpath(p)==os.path.realpath(target) or os.path.basename(p)==name]; print("existing matching environments:",bad); sys.exit(1 if bad else 0)' "$ENV_NAME" "$ENV_PREFIX"
  if [[ "$PROJECT_CHECK" == 1 ]]; then
    for p in medical/run.py medical/model.py medical/data.py medical/metrics.py medical/visualize.py networks/vit_seg_modeling.py networks/vit_seg_configs.py networks/vit_seg_modeling_resnet_skip.py tests/check_real_model.py tests/test_adapter.py tests/test_deployment.py tests/test_experiment_paths.py requirements-medical.txt; do
      [[ -f "$PROJECT_DIR/$p" ]] || fail "明确指定的项目缺少 $p；请核查 PROJECT_DIR。"
    done
  fi
  if [[ "$REQUIRE_PRETRAINED" == 1 && ! -s "$PRETRAINED_WEIGHT" ]]; then fail "缺少官方NPZ：$PRETRAINED_WEIGHT"; fi
  echo '[INFO] 磁盘可用空间（建议至少20GB，另需真实数据和训练权重空间）：'
  df -h "$ENV_PREFIX/.." 2>/dev/null || df -h "$(dirname "$ENV_PREFIX")"
  if [[ "$PROJECT_CHECK" == 1 ]]; then echo '[INFO] 当前Git版本：'; git -C "$PROJECT_DIR" rev-parse HEAD 2>/dev/null || true; fi
  echo '[INFO] 本脚本固定 CUDA11.8；适配 RTX3090Ti (Ampere) 与 RTX4090 (Ada)，RTX50/Blackwell 不适用。'
  echo '[INFO] 驱动要求采用 CUDA11.8 GA 的保守阈值 520.61.05；不会安装或更新驱动。'
  echo '[WARNING] PyTorch 2.0.1 是历史复现版本；只允许可信 PTH，不应加载陌生来源的模型检查点。'
}
create_env() {
  "$CONDA_BIN" create -y --prefix "$ENV_PREFIX" --override-channels -c "$CONDA_MIRROR" "python=$PYTHON_VERSION" pip
  [[ -x "$PY" ]] || fail "新环境 Python 未生成：$PY"
  "$PY" -c 'import sys,platform,os; print(sys.executable,sys.prefix,platform.python_version()); assert os.path.realpath(sys.prefix)==os.path.realpath(sys.argv[1]); assert platform.python_version()==sys.argv[2]' "$ENV_PREFIX" "$PYTHON_VERSION"
}
bootstrap_tools() {
  "$PY" -m pip install --retries 5 --upgrade pip==23.3.2 setuptools==69.5.1 wheel==0.43.0
  "$PY" -m pip --version
}
REQ_FILE="$RUN_LOG_DIR/transunet-requirements-pinned.txt"
# 只固定当前正式入口及保留的原作者入口所需依赖，不照抄 EMCAD 的 timm/transformers 等无关包。
cat > "$REQ_FILE" <<'REQ'
torch==2.0.1+cu118
torchvision==0.15.2+cu118
# cuDNN 8.7 由对应 PyTorch CUDA wheel 提供，不额外安装 CUDA12 cuDNN。
# 固定旧版 torch 常用配套依赖，避免未来版本漂移。
sympy==1.11.1
networkx==3.1
numpy==1.24.4
scipy==1.10.1
h5py==3.8.0
Pillow==9.5.0
matplotlib==3.7.5
segmentation-mask-overlay==0.3.4
SimpleITK==2.3.1
nibabel==5.2.1
thop==0.1.1.post2209072238
ml-collections==0.1.1
PyYAML==6.0.1
MedPy==0.5.2
tqdm==4.66.4
tensorboardX==2.6.2.2
tensorboard==2.12.3
protobuf==3.20.3
REQ
install_numeric() {
  "$PY" -m pip install --retries 5 --only-binary=:all: -c "$REQ_FILE" numpy scipy h5py Pillow
}
install_torch() {
  # 只从专用CUDA索引获取匹配的两个wheel；绝不自动降级为CPU版本。
  local wheel_dir="$RUN_LOG_DIR/torch_wheels"
  mkdir -p "$wheel_dir"
  "$PY" -m pip download --retries 5 --no-deps --only-binary=:all: --index-url "$TORCH_MIRROR" --dest "$wheel_dir" 'torch==2.0.1+cu118' 'torchvision==0.15.2+cu118'
  local -a wheels=("$wheel_dir"/*.whl)
  [[ ${#wheels[@]} == 2 && -f "${wheels[0]}" && -f "${wheels[1]}" ]] || fail '预期恰好两个CUDA wheel，实际文件异常。'
  "$PY" -m pip install --retries 5 -c "$REQ_FILE" "${wheels[@]}"
  # 保留日志中的下载记录，成功安装后清除大wheel副本，释放磁盘。
  rm -f -- "${wheels[@]}"; rmdir -- "$wheel_dir"
}
install_project() {
  # 全部直接依赖同时作为约束，避免后续解析器替换已经正确安装的 torch/numpy。
  "$PY" -m pip install --retries 5 -c "$REQ_FILE" -r "$REQ_FILE"
  "$PY" -m pip check
}
validate_runtime() {
  "$PY" - "$REQ_FILE" "$ENV_PREFIX" "$PYTHON_VERSION" <<'PYCODE'
import importlib, importlib.metadata as md, inspect, os, platform, sys
from pathlib import Path
import numpy as np
import torch, torchvision
req, prefix, python_version = sys.argv[1:]
assert os.path.realpath(sys.prefix) == os.path.realpath(prefix), sys.prefix
assert platform.python_version() == python_version, sys.version
for line in Path(req).read_text().splitlines():
    if not line or line.startswith('#'): continue
    name, expected = line.split('==', 1)
    actual = md.version(name)
    assert actual == expected, f'{name}: expected {expected}, got {actual}'
    print('VERSION PASS:', name, actual, flush=True)
mods = ('numpy','scipy','h5py','PIL','matplotlib','segmentation_mask_overlay','SimpleITK','nibabel','thop','ml_collections','yaml','medpy','tqdm','tensorboard','tensorboardX','torchvision')
if os.environ['PROJECT_CHECK'] == '1':
    mods += ('medical.run','medical.data','medical.model','medical.metrics','medical.visualize','medical.compare','medical.preflight','medical.profile','networks.vit_seg_modeling','networks.vit_seg_modeling_resnet_skip','utils','trainer','datasets.dataset_synapse')
for mod in mods:
    importlib.import_module(mod)
    print('IMPORT PASS:', mod, flush=True)
assert torch.__version__ == '2.0.1+cu118', torch.__version__
assert torchvision.__version__ == '0.15.2+cu118', torchvision.__version__
assert torch.version.cuda == '11.8', torch.version.cuda
assert torch.backends.cudnn.is_available(), "cuDNN unavailable"
assert torch.backends.cudnn.version() == 8700, torch.backends.cudnn.version()
assert 'weights_only' in inspect.signature(torch.load).parameters
assert torch.cuda.is_available(), 'CUDA unavailable: check driver and CUDA_VISIBLE_DEVICES'
assert torch.cuda.device_count() > 0
print('CUDA:', torch.version.cuda, 'cuDNN:', torch.backends.cudnn.version(), 'visible GPUs:', torch.cuda.device_count())
# 先跑每张显式可见卡的算子及梯度检查；不在其他不可见GPU上分配张量。
for i in range(torch.cuda.device_count()):
    d = torch.device(f'cuda:{i}')
    cap = torch.cuda.get_device_capability(i)
    assert cap[0] < 10, f'GPU architecture {cap} incompatible with this fixed CUDA11.8 stack'
    layer = torch.nn.Conv2d(1, 8, 3, padding=1).to(d)
    x = torch.randn(2,1,32,32,device=d,requires_grad=True)
    loss = layer(x).square().mean(); loss.backward(); torch.cuda.synchronize(d)
    assert x.grad is not None and torch.isfinite(x.grad).all().item()
    print('GPU PASS:', i, torch.cuda.get_device_name(i), cap, flush=True)
    # 检查当前 medical.run.py 使用的旧版 AMP 后备分支。
    opt=torch.optim.SGD(layer.parameters(),lr=.01)
    scaler=torch.cuda.amp.GradScaler(enabled=True)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda',enabled=True):
        amp_loss=layer(x.detach()).float().square().mean()
    scaler.scale(amp_loss).backward(); scaler.unscale_(opt)
    assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in layer.parameters())
    scaler.step(opt); scaler.update(); torch.cuda.synchronize(d)
    print('AMP PASS:',i,flush=True)
    del layer,x,loss,opt,scaler,amp_loss
print('NUMPY BRIDGE PASS:',torch.from_numpy(np.zeros((2,2),np.float32)).numpy().shape)
PYCODE
}
validate_io_and_figures() {
  if [[ "$PROJECT_CHECK" == 0 ]]; then
    # 独立环境验收：不需要项目、不接触真实数据，实际测试基础读写、指标及染色库。
    "$PY" - <<'PYCODE'
import tempfile
from pathlib import Path
import numpy as np, h5py, torch
from scipy.ndimage import zoom
from PIL import Image
import SimpleITK as sitk, nibabel as nib
from medpy import metric
from segmentation_mask_overlay import overlay_masks
from matplotlib import pyplot as plt, colors as mcolors
with tempfile.TemporaryDirectory() as td:
    r=Path(td)
    x=np.linspace(0,1,2*32*32,dtype=np.float32).reshape(2,32,32)
    y=np.zeros(x.shape,np.uint8); y[:,8:20,8:20]=1
    np.savez(r/'sample.npz',image=x,label=y)
    with np.load(r/'sample.npz',allow_pickle=False) as f: np.testing.assert_array_equal(f['label'],y)
    with h5py.File(r/'sample.h5','w') as f: f['image']=x; f['label']=y
    with h5py.File(r/'sample.h5','r') as f: np.testing.assert_array_equal(f['image'][:],x)
    assert zoom(x[0],(7,7),order=3).shape==(224,224)
    assert zoom(y[0],(7,7),order=0).max()==1
    assert metric.binary.dc(y,y)==1 and metric.binary.hd95(y,y)==0
    nii=r/'sample.nii.gz'; sitk.WriteImage(sitk.GetImageFromArray(y),str(nii))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(nii))),y)
    assert nib.load(str(nii)).shape==y.shape[::-1]
    fig=overlay_masks(x[0],[y[0]==1],labels=['foreground'],colors={'red':mcolors.CSS4_COLORS['red']},mask_alpha=.5)
    try: fig.savefig(r/'overlay.png',dpi=100)
    finally: plt.close(fig)
    with Image.open(r/'overlay.png') as im: im.verify()
    assert not plt.get_fignums()
    print('PASS: NPZ/HDF5/resize/MedPy/NIfTI/real overlay PNG')
PYCODE
    return 0
  fi
  # 真正使用当前项目的读取、增强、指标与绘图实现，验证8种PNG及无损预测；无需实际数据集。
  "$PY" - <<'PYCODE'
import tempfile
from pathlib import Path
import numpy as np, h5py, torch
from PIL import Image
import SimpleITK as sitk, nibabel as nib
from medpy import metric as medpy_metric
from medical.data import npz_read, h5_read, prep, acdc_read
from medical.metrics import metric
from medical.visualize import save_masks,render_directory
from matplotlib import pyplot as plt
rng=np.random.default_rng(1234)
with tempfile.TemporaryDirectory() as td:
    r=Path(td); x=rng.random((2,32,32),dtype=np.float32)
    for kind,k in [('Synapse',9),('ACDC',4)]:
        y=rng.integers(0,k,x.shape,dtype=np.uint8)
        if kind=='Synapse':
            np.savez(r/'slice.npz',image=x[0],label=y[0]); a,b=npz_read(r/'slice.npz')
            with h5py.File(r/'volume.h5','w') as f: f['image']=x; f['label']=y
            xx,yy=h5_read(r/'volume.h5')
        else:
            np.savez(r/'acdc_slice.npz',img=x[0],label=y[0]); a,b=acdc_read(r/'acdc_slice.npz',2)
            np.savez(r/'acdc_volume.npz',img=x,label=y); xx,yy=acdc_read(r/'acdc_volume.npz',3)
        tx,ty=prep(a,b,224,train=True)
        assert tx.shape==(1,224,224) and ty.shape==(224,224) and ty.dtype==torch.long
        assert xx.shape==yy.shape==x.shape
        assert metric(yy==1,yy==1)['dice']==1
        assert medpy_metric.binary.hd95(yy==1,yy==1)==0
        out=r/kind; save_masks(out,'synthetic',xx,yy,yy,kind)
        render_directory(out,kind,1,1)
        pngs=list(out.glob('*.png')); assert len(pngs)==8, (kind,len(pngs))
        for p in pngs:
            with Image.open(p) as im: im.verify()
        assert not plt.get_fignums(), 'figure leak'
        nii=r/f'{kind}.nii.gz'; sitk.WriteImage(sitk.GetImageFromArray(yy),str(nii))
        assert np.array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(nii))),yy)
        assert nib.load(str(nii)).shape==yy.shape[::-1]
        print('DATA / AUGMENT / METRICS / PNG / NIFTI PASS:',kind,flush=True)
PYCODE
}
validate_adapter() {
  if [[ "$PROJECT_CHECK" == 0 ]]; then echo '[SKIP] 未指定项目目录；项目回归测试未执行。'; return 0; fi
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -m unittest -v tests.test_adapter tests.test_deployment tests.test_experiment_paths
  "$PY" -m medical.run --help
  "$PY" -m medical.preflight --help
  "$PY" -m medical.compare --help
  "$PY" -m medical.profile --help
  for s in sh/*.sh; do bash -n "$s"; done
  echo 'CLI AND SHELL SYNTAX PASS'
}
validate_real_model() {
  if [[ "$PROJECT_CHECK" == 0 ]]; then echo '[SKIP] 未指定项目目录；真实TransUNet模型检查未执行。'; return 0; fi
  local -a init
  if [[ -s "$PRETRAINED_WEIGHT" ]]; then
    init=(--pretrained "$PRETRAINED_WEIGHT")
    echo '[INFO] 正式官方NPZ加载验收。'
  else
    [[ "$REQUIRE_PRETRAINED" == 0 ]] || fail "Missing pretrained: $PRETRAINED_WEIGHT"
    init=(--random-init)
    echo '[WARNING] 官方NPZ缺失：仅随机初始化架构验收；不能视为正式训练已具备权重。'
  fi
  # 两次独立进程，分别检查 Synapse 9类和 ACDC 4类，不用替身网络。
  for classes in 9 4; do
    echo "[MODEL CHECK] classes=$classes batch=$CHECK_BATCH device=cuda:0"
    "$PY" -m tests.check_real_model --classes "$classes" --batch "$CHECK_BATCH" --device cuda:0 "${init[@]}"
  done
  # THOP输出只验证工具可用，当前架构函数式算子可能漏计。
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -m medical.profile --dataset Synapse --device cpu --size 224
  echo '[INFO] 真实网络通过合成输入检查不等于真实数据正式训练通过。'
}
validate_real_data() {
  if [[ "$CHECK_REAL_DATA" == 0 ]]; then
    echo '[SKIP] 真实数据集预检未启用；安装不会修改数据集或创建新划分。'
    return 0
  fi
  local split="${SPLIT:-$SHARED_ROOT/benchmark_splits/synapse_fixed.json}"
  local -a args=(--dataset Synapse --data-root "${SYNAPSE_ROOT:-$SHARED_ROOT/data/Synapse}" --split "$split" --val-mode "${VAL_MODE:-verified_volume}" --out "$RUN_LOG_DIR/synapse_preflight.json")
  [[ -z "${VAL_VOLUME_DIR:-}" ]] || args+=(--val-volume-dir "$VAL_VOLUME_DIR")
  [[ -z "${RAW_IMG_DIR:-}" ]] || args+=(--raw-img-dir "$RAW_IMG_DIR")
  [[ "${AUDIT_RAW_LABELS:-0}" != 1 ]] || args+=(--audit-raw-labels)
  "$PY" -m medical.preflight "${args[@]}"
  "$PY" -m medical.preflight --dataset ACDC --data-root "${ACDC_ROOT:-$SHARED_ROOT/data/ACDC}" --out "$RUN_LOG_DIR/acdc_preflight.json"
  echo '[INFO] 数据预检不替代真实器官ID语义核验及正式GPU冒烟测试。'
}
save_manifest() {
  "$PY" -m pip freeze > "$RUN_LOG_DIR/transunet-pip-freeze.txt"
  "$CONDA_BIN" list --prefix "$ENV_PREFIX" --explicit > "$RUN_LOG_DIR/transunet-conda-explicit.txt"
  cp "$REQ_FILE" "$ENV_PREFIX/transunet-requirements-pinned.txt"
  cp "$RUN_LOG_DIR/transunet-pip-freeze.txt" "$ENV_PREFIX/"
  cp "$RUN_LOG_DIR/transunet-conda-explicit.txt" "$ENV_PREFIX/"
  printf 'CONDA_BASE=%q\nCONDA_ENV_PREFIX=%q\n' "$CONDA_BASE" "$ENV_PREFIX" > "$RUN_LOG_DIR/activation.env"
  if [[ "$PROJECT_CHECK" == 1 ]]; then
    echo '[SUCCESS] 已完成环境及项目级合成流程、真实网络检查。'
  else
    echo '[SUCCESS] 独立环境安装及CUDA、基础数据读写、指标和PNG验收通过；项目级验收未执行。'
  fi
  printf 'PROJECT_CHECK=%s\nCHECK_REAL_DATA=%s\n' "$PROJECT_CHECK" "$CHECK_REAL_DATA" > "$RUN_LOG_DIR/validation_scope.txt"
  echo "CONDA_BASE=$CONDA_BASE"; echo "CONDA_ENV_PREFIX=$ENV_PREFIX"
  printf '激活命令：source %q; conda activate %q\n' "$CONDA_BASE/etc/profile.d/conda.sh" "$ENV_PREFIX"
  if [[ ! -s "$PRETRAINED_WEIGHT" ]]; then echo '[WARNING] 正式训练仍缺官方NPZ。'; fi
  if [[ "$CHECK_REAL_DATA" == 0 ]]; then echo '[WARNING] 真实数据未预检；正式训练前需独立验证及标签核验。'; fi
  echo '未修改网络、训练代码、共享数据或既有环境；未自动启动正式训练。'
}

step 01_preflight preflight
step 02_create_conda_env create_env
step 03_bootstrap_python_tools bootstrap_tools
step 04_numpy_scipy_hdf5 install_numeric
step 05_pytorch_cuda install_torch
step 06_project_dependencies install_project
step 07_runtime_validation validate_runtime
step 08_real_io_visualization validate_io_and_figures
step 09_adapter_regression validate_adapter
step 10_real_transunet validate_real_model
step 11_real_data_preflight validate_real_data
step 12_save_manifests save_manifest
SUCCESS=1
