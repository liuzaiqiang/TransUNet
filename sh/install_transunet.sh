#!/usr/bin/env bash
# 已有 Conda base 的 Linux x86_64 NVIDIA 服务器专用。
# 用法：conda activate base; bash install_transunet_clean.sh
# 默认后台运行；环境名固定 transunet，只创建新环境，不删除或复用任何环境。
set -Eeuo pipefail

# 可直接执行，无需编辑。需要更换镜像或显卡时才设置对应环境变量。
CONDA_BASE="${CONDA_BASE:-${CONDA_PREFIX:-/home/mlf/anaconda3}}"
CONDA_CHANNEL="${CONDA_CHANNEL:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main}"
PIP_INDEX_URL="${PIP_INDEX_URL_TRANSUNET:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu118}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CONDA_BASE CONDA_CHANNEL PIP_INDEX_URL TORCH_INDEX CUDA_VISIBLE_DEVICES

# 后台启动只使用环境变量，不传递任何内部命令行参数，不调用 conda。
SCRIPT="$(realpath -- "${BASH_SOURCE[0]}")"
if [[ "${TRANSUNET_CLEAN_WORKER:-0}" != 1 ]]; then
    LOG_ROOT="$(dirname "$SCRIPT")/logs"
    mkdir -p "$LOG_ROOT"
    RUN_LOG_DIR="$(mktemp -d "$LOG_ROOT/install_transunet_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
    export RUN_LOG_DIR
    printf 'STARTED\n' > "$RUN_LOG_DIR/status.txt"
    TRANSUNET_CLEAN_WORKER=1 nohup bash "$SCRIPT" </dev/null >"$RUN_LOG_DIR/install.log" 2>&1 &
    pid=$!
    printf '%s\n' "$pid" > "$RUN_LOG_DIR/installer.pid"
    printf 'PID=%s\n日志目录=%s\n查看日志：tail -F %q\n' "$pid" "$RUN_LOG_DIR" "$RUN_LOG_DIR/install.log"
    exit 0
fi

# 后台子进程：全部输出直接重定向至一个日志，避免 tee 管道掩盖真实错误。
: "${RUN_LOG_DIR:?缺少后台日志目录}"
STAGE=00_preflight
SUCCESS=0
status() { printf '%s\n' "$*" > "$RUN_LOG_DIR/status.txt"; }
step() { STAGE="$1"; status "RUNNING $STAGE"; printf '\n[%s] %s\n' "$STAGE" "$(date '+%F %T')"; }
fail() { printf '[ERROR] %s\n' "$*" >&2; return 1; }
on_error() {
    local rc="$1" line="$2" cmd="$3"
    printf 'stage=%s\nline=%s\nexit=%s\ncommand=%s\n' "$STAGE" "$line" "$rc" "${cmd%%$'\n'*}" > "$RUN_LOG_DIR/first_error.txt"
}
trap 'on_error "$?" "$LINENO" "$BASH_COMMAND"' ERR
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'rc=$?; if [[ $rc == 0 && $SUCCESS == 1 ]]; then status SUCCESS; echo "[SUCCESS] 环境安装及运行验收通过"; else status "FAILED $STAGE exit=$rc"; echo "[FAILED] $STAGE exit=$rc；请查看 install.log 中最初的异常。已创建环境保留，不自动删除。" >&2; fi' EXIT

step 01_preflight
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail '仅支持 Linux x86_64'
CONDA_BASE="$(realpath -- "$CONDA_BASE")"
CONDA="$CONDA_BASE/bin/conda"
[[ -x "$CONDA" && -x "$CONDA_BASE/bin/python" ]] || fail "未找到已有 Conda base：$CONDA_BASE"
PREFIX="$CONDA_BASE/envs/transunet"
[[ ! -e "$PREFIX" && ! -L "$PREFIX" ]] || fail "目标环境已经存在：$PREFIX。本脚本仅全新安装，不删除或覆盖。"
command -v nvidia-smi >/dev/null || fail '找不到 nvidia-smi，请检查 NVIDIA 驱动'
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
timeout 120 "$CONDA" --version
printf 'Conda=%s\n目标=%s\n可见GPU=%s\n' "$CONDA_BASE" "$PREFIX" "$CUDA_VISIBLE_DEVICES"
df -h "$CONDA_BASE"

# 不污染 base，不使用 base 的 pip、用户级包或自定义 pip 安装位置。
unset PYTHONPATH PYTHONHOME PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX PIP_CONSTRAINT PIP_REQUIREMENT PIP_TARGET PIP_PREFIX PIP_USER
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=120
step 02_create_environment
"$CONDA" create --yes --prefix "$PREFIX" --override-channels -c "$CONDA_CHANNEL" 'python=3.10.20' pip
PY="$PREFIX/bin/python"
[[ -x "$PY" ]] || fail "新环境 Python 不存在：$PY"
export PATH="$PREFIX/bin:$PATH"
"$PY" -c 'import sys; print(sys.executable, sys.version)'

step 03_install_tools
"$PY" -m pip install --retries 5 'pip==23.3.2' 'setuptools==69.5.1' 'wheel==0.43.0' 'packaging==24.2'
REQ="$RUN_LOG_DIR/requirements.txt"
cat > "$REQ" <<'REQS'
torch==2.0.1+cu118
torchvision==0.15.2+cu118
packaging==24.2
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
REQS
step 04_install_pytorch
# 从官方 CUDA 索引获取两个指定 wheel，再使用普通 PyPI 镜像解析其依赖。
WHEELS="$RUN_LOG_DIR/wheels"
mkdir -p "$WHEELS"
"$PY" -m pip download --retries 5 --no-deps --only-binary=:all: --index-url "$TORCH_INDEX" --dest "$WHEELS" 'torch==2.0.1+cu118' 'torchvision==0.15.2+cu118'
"$PY" -m pip install --retries 5 -c "$REQ" "$WHEELS"/*.whl
# 仅清理本次下载的 wheel，不删除环境或其他文件。
rm -f -- "$WHEELS"/*.whl
rmdir -- "$WHEELS"

step 05_install_transunet_dependencies
"$PY" -m pip install --retries 5 -c "$REQ" -r "$REQ"
"$PY" -m pip check

step 06_verify_environment
# 单独保存验收源码，异常直接指向具体文件、行号，不输出整个 heredoc。
CHECK="$RUN_LOG_DIR/verify.py"
cat > "$CHECK" <<'PYCODE'
import importlib
from importlib.metadata import version
import inspect, os, sys, tempfile
from pathlib import Path
from packaging.version import Version

def check(name):
    print('[CHECK]', name, flush=True)

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

req, prefix = sys.argv[1:]
check('Python environment')
require(os.path.realpath(sys.prefix) == os.path.realpath(prefix), f'Wrong prefix: {sys.prefix}')
require(sys.version_info[:3] == (3, 10, 20), f'Wrong Python: {sys.version}')
for line in Path(req).read_text().splitlines():
    if not line.strip() or line.startswith('#'):
        continue
    name, expected = line.split('==', 1)
    actual = version(name)
    check(f'{name}: {actual}')
    # PEP 440: 0.1.1-2209072238 与 0.1.1.post2209072238 等价。
    require(Version(actual) == Version(expected), f'{name}: expected {expected}, actual {actual}')
for name in ('torch','torchvision','numpy','scipy','h5py','PIL','matplotlib','ml_collections','medpy','SimpleITK','nibabel','thop','segmentation_mask_overlay','tqdm','tensorboard','tensorboardX','yaml'):
    check('import '+name)
    importlib.import_module(name)
import torch, numpy as np, h5py
check('CUDA / cuDNN')
print('torch=', torch.__version__, 'CUDA=', torch.version.cuda, 'cuDNN=', torch.backends.cudnn.version(), flush=True)
require(torch.version.cuda == '11.8', 'Wrong CUDA build')
require(torch.cuda.is_available(), 'CUDA unavailable: check driver and CUDA_VISIBLE_DEVICES')
require(torch.backends.cudnn.is_available(), 'cuDNN unavailable')
require('weights_only' in inspect.signature(torch.load).parameters, 'Missing weights_only API')
check('GPU forward / backward / SGD / AMP')
for i in range(torch.cuda.device_count()):
    d = torch.device(f'cuda:{i}')
    print(torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i), flush=True)
    m = torch.nn.Conv2d(1, 4, 3, padding=1).to(d)
    with torch.no_grad():
        m.weight.fill_(0.01); m.bias.fill_(0.01)
    x = torch.full((2,1,32,32), 0.1, device=d)
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    for amp in (False, True):
        opt.zero_grad(set_to_none=True)
        before = m.weight.detach().clone()
        if amp:
            scaler = torch.cuda.amp.GradScaler(init_scale=128.0)
            with torch.autocast(device_type='cuda'):
                loss = m(x).float().square().mean()
            scaler.scale(loss).backward(); scaler.unscale_(opt)
        else:
            loss = m(x).square().mean(); loss.backward()
        require(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in m.parameters()), 'Invalid gradient')
        if amp:
            scaler.step(opt); scaler.update()
        else:
            opt.step()
        torch.cuda.synchronize(d)
        require(not torch.equal(before, m.weight), 'Optimizer did not update weights')
        print('GPU PASS:', i, 'AMP=', amp, flush=True)
check('NPZ/H5/NIfTI/MedPy/PNG')
from scipy.ndimage import zoom
from medpy import metric
import SimpleITK as sitk, nibabel as nib
from PIL import Image
from matplotlib import pyplot as plt, colors
from segmentation_mask_overlay import overlay_masks
with tempfile.TemporaryDirectory() as td:
    p = Path(td); x = np.linspace(0,1,2048,dtype=np.float32).reshape(2,32,32)
    y = np.zeros(x.shape,np.uint8); y[:,8:20,8:20] = 1
    np.savez(p/'a.npz', image=x, label=y); np.savez(p/'b.npz', img=x, label=y)
    for filename,key in [('a.npz','image'),('b.npz','img')]:
        with np.load(p/filename,allow_pickle=False) as f: np.testing.assert_array_equal(f[key],x)
    with h5py.File(p/'a.h5','w') as f: f['image']=x; f['label']=y
    with h5py.File(p/'a.h5','r') as f: np.testing.assert_array_equal(f['label'][:],y)
    require(zoom(x[0],(7,7),order=3).shape==(224,224),'Resize failed')
    require(metric.binary.dc(y,y)==1 and metric.binary.hd95(y,y)==0,'Metric failed')
    nii=p/'a.nii.gz'; sitk.WriteImage(sitk.GetImageFromArray(y),str(nii))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(nii))),y)
    require(nib.load(str(nii)).shape==y.shape[::-1],'NIfTI shape mismatch')
    fig=overlay_masks(x[0],[y[0]==1],labels=['foreground'],colors={'red':colors.CSS4_COLORS['red']},mask_alpha=.5)
    try: fig.savefig(p/'overlay.png',dpi=100)
    finally: plt.close(fig)
    with Image.open(p/'overlay.png') as im: im.verify()
    np.testing.assert_array_equal(torch.from_numpy(x).numpy(),x)
print('ALL ENVIRONMENT CHECKS PASSED', flush=True)
PYCODE
"$PY" -u "$CHECK" "$REQ" "$PREFIX"

step 07_save_environment
"$PY" -m pip freeze > "$RUN_LOG_DIR/pip-freeze.txt"
"$CONDA" list --explicit --prefix "$PREFIX" > "$RUN_LOG_DIR/conda-explicit.txt"
printf 'CONDA_BASE=%q\nCONDA_ENV_PREFIX=%q\n' "$CONDA_BASE" "$PREFIX" > "$RUN_LOG_DIR/activation.env"
printf '激活环境：conda activate %q\n' "$PREFIX"
SUCCESS=1
