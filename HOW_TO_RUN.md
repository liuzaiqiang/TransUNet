# 操作指南（先验收，后正式训练）

## 1. 安装
当前分支已包含全部补丁，直接拉取即可，**不要再运行旧版 install_patch.py**。

```bash
git switch codex_deal_1
git pull --ff-only origin codex_deal_1
git status --short
```
使用已有兼容PyTorch虚拟环境或独立环境；不要将旧torch 1.4安装到EMCAD环境。缺失依赖按需安装：`python -m pip install -r requirements-medical.txt`（建议独立环境）。`python -m tests.test_adapter`验证合成流程。原仓库README的2026年2月说明指出Google ViT原地址可能失效，作者备用目录：https://drive.google.com/drive/folders/1ACJEoTp-uqfFJ73qS3eUObQh52nGuzCd 。

```bash
export PRETRAINED_WEIGHT="$(realpath ../../../../pretrained_pth)/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz"
# 或指定上四级pretrained_pth中实际存放的权重文件
export CUDA_VISIBLE_DEVICES=0
export BATCH_SIZE=6   # 示例；非实测可用值
python -m tests.check_real_model --classes 9 --batch "$BATCH_SIZE" --pretrained "$PRETRAINED_WEIGHT"
python -m tests.check_real_model --classes 4 --batch "$BATCH_SIZE" --pretrained "$PRETRAINED_WEIGHT"
```
如使用Conda启动器，可设置CONDA_BASE和CONDA_ENV_PREFIX（均非空才激活）；否则使用当前已激活环境。若目标batch OOM，明确修改并记录，不自动缩小网络。

## 2. Synapse
使用前一U-Net或EMCAD已共同确定的患者级划分JSON；不要每个模型重新抽取。没有时只生成一次：

```bash
mkdir -p benchmark_splits
python -m medical.run prepare-synapse --out benchmark_splits/synapse_fixed.json --val-cases 3 --seed 2222
export SPLIT="$PWD/benchmark_splits/synapse_fixed.json"
# 如果有完整且独立的验证H5目录：
export VAL_VOLUME_DIR=/实际独立验证H5目录
python -m medical.preflight --dataset Synapse --split "$SPLIT" --val-volume-dir "$VAL_VOLUME_DIR" --audit-raw-labels --out benchmark_splits/synapse_preflight.json
```
无验证H5时删除VAL_VOLUME_DIR参数/变量，默认需原始CT目录验证切片完整性；不回退test_vol。若确实只有预处理NPZ，可显式使用 VAL_MODE=listed_slices（preflight 对应 --val-mode listed_slices）；验证仅基于固定独立患者的连续已列切片，禁算验证HD95，不能称为已核实完整三维体。所有对比模型需采用同一验证协议。标签映射核验后再设置LABEL_MAP_SOURCE为可追溯证据，例如通过的审计报告路径。路径文字不代表真实核验已经通过。真实训练前：

```bash
SMOKE_TEST=1 MAX_TRAIN_BATCHES=2 BATCH_SIZE=6 bash sh/start_train_synapse.sh
```
查看smoke_runs/Synapse下的best.json并指定相应权重，`PHASE=val CKPT=/实际smoke权重.pth SAVE_PNG=1 bash sh/start_test_synapse.sh`；smoke不能进入正式测试。确认无错误、真实训练batch显存充足后，正式训练：

```bash
export LABEL_MAP_SOURCE=/已通过的标签映射证据
MAX_ITERATIONS=14000 BATCH_SIZE=6 BASE_LR=0.0025 bash sh/start_train_synapse.sh
# 或按原始代码150轮预算（与MAX_ITERATIONS互斥）：
# MAX_EPOCHS=150 BATCH_SIZE=6 BASE_LR=0.0025 bash sh/start_train_synapse.sh
PHASE=val CKPT=/实际验证best权重.pth bash sh/start_test_synapse.sh
CKPT=/实际验证best权重.pth SAVE_PNG=0 bash sh/start_test_synapse.sh
```

## 3. ACDC
默认data/ACDC路径与EMCAD一致，训练、验证、测试固定原列表，不自行划分。检查真实文件名及ED/ES分组、标签语义。

```bash
python -m medical.preflight --dataset ACDC --out benchmark_splits/acdc_preflight.json
SMOKE_TEST=1 MAX_TRAIN_BATCHES=2 BATCH_SIZE=6 bash sh/start_train_acdc.sh
# 确认真实模型与数据冒烟通过后：
LABEL_MAP_SOURCE=/已核验标签依据 MAX_ITERATIONS=20000 BATCH_SIZE=6 BASE_LR=0.0025 bash sh/start_train_acdc.sh
PHASE=val CKPT=/实际验证best权重.pth bash sh/start_test_acdc.sh
CKPT=/实际验证best权重.pth SAVE_PNG=0 bash sh/start_test_acdc.sh
```

## 4. 输出和统计
项目 logs/ 集中保存带核心超参数的训练日志；model_pth/<dataset>/model_.../img_.../batch_.../iters_...或epochs_.../lr_.../seed_.../amp_.../<run_id>/ 存 config.json、pretrain_audit.json、history.csv、history.json、topn.json、best.json 及 TopN 权重；默认在所选 checkpoint 的父目录 test_results/<phase_run_id>/ 保存指标、test_config.json、日志和 predictions/。smoke_runs 独立。`python -m medical.profile --dataset Synapse`（或ACDC）输出THOP估计，注意漏计和单位。实际模型参数量、显存、训练速度均需服务器实测。

```bash
python -m medical.compare --dataset Synapse --sample case0008:20 --model TransUNet=/实际测试predictions --model EMCAD=/实际EMCAD预测目录 --out comparison.pdf
```
支持多个--sample与--model。要求各模型有匹配的原图、GT及预测；EMCAD NIfTI读取需要SimpleITK；此前U-Net NPZ如果没有image键，需要重新导出原图证据后才可比较。对比工具未联调。测试默认 SAVE_PNG=1，同时保存无损体和 PNG；设置 SAVE_PNG=0 只保存无损体。可用 PNG_STRIDE=5 或 MAX_PNG_SLICES=3 仅控制制图数量，不改变测试评价范围。未支持完整断点续训、自动后台PID、真实spacing、NIfTI写入、概率图、切片级指标和批量汇总工具。测试summary中的距离是网格单位，不可直接作为毫米。若使用其他模型旧评价规则，须统一重评。

## 5. 快速部署（当前远程分支优先）
先激活已工作的 CUDA PyTorch 环境（建议 PyTorch 2.x，避免覆盖 EMCAD 的依赖），按缺失项安装 requirements-medical.txt，染色库固定为 EMCAD 的 0.3.4。
项目上四级的 benchmark_splits/synapse_fixed.json 是共享清单默认位置。如果已存在其他统一清单，必须通过 SPLIT 指定，不可重新抽取。只有确实不存在任何已确定清单时才设置 CREATE_SPLIT=1（默认3个独立验证患者、seed=2222）。
以下假设已核验权重和器官标签语义，使用默认公共路径：
```bash
export BATCH_SIZE=6 CUDA_VISIBLE_DEVICES=0
# export SPLIT=/已有的统一划分.json
# export VAL_VOLUME_DIR=/已核验的独立验证H5目录
# 或确实没有原始CT/独立验证H5时，显式 export VAL_MODE=listed_slices
SMOKE_TEST=1 MAX_TRAIN_BATCHES=2 AUTO_TEST=1 SAVE_PNG=1 bash sh/start_train_synapse.sh
# 确认冒烟训练和验证图均成功；正式训练必须提供实际标签语义证据
export LABEL_MAP_SOURCE=/实际标签映射核验依据
MAX_ITERATIONS=14000 AUTO_TEST=1 SAVE_PNG=1 bash sh/start_train_synapse.sh
# ACDC 使用独立的现有列表
SMOKE_TEST=1 MAX_TRAIN_BATCHES=2 AUTO_TEST=1 SAVE_PNG=1 bash sh/start_train_acdc.sh
MAX_ITERATIONS=20000 AUTO_TEST=1 SAVE_PNG=1 bash sh/start_train_acdc.sh
```
AUTO_TEST=1 在训练成功后只测试验证集选出的best；smoke只验证1个独立验证病例、默认均匀保存3张切片至该 smoke_runs 实验目录的 test_results/val_.../predictions/，绝不使用正式测试集。正式测试评估全部病例。训练与测试分别使用独立进程、独立日志；输出 RUN_DIR。
单独测试可使用 TRAIN_RUN_DIR（读取该训练目录 best.json）或 CKPT。若只需从已有无损预测重绘：
```bash
python -m medical.run render --dataset Synapse --predictions /实际测试目录/predictions --png-stride 1
```
注意：没有真实训练权重时无法在10分钟内获得有科研价值的正式分割结果；冒烟图仅用于确认程序与绘图链路。既有完整权重需要匹配本适配的checkpoint/config/manifest，不允许通过随机模型冒充。

## 6. 公共资源默认路径（最新）
项目根目录以代码文件位置为准，不依赖运行时工作目录。medical/paths.py 集中定义公共资源：
- 上四级 data/Synapse/train_npz、test_vol_h5、lists/lists_Synapse。
- 上四级 data/ACDC/train、valid、test、lists_ACDC。
- 上四级 pretrained_pth/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz。
- 上四级 benchmark_splits/synapse_fixed.json（必须已经存在或显式创建；不能静默重划分）。
- 测试恢复训练 checkpoint 的数据路径/划分配置；如迁移服务器须确保该路径仍有效，不能自动切换成不同数据。
- 训练产出的分割 checkpoint 默认保留项目内 model_pth/，测试通过 CKPT 或 TRAIN_RUN_DIR 明确选择，不与共享预训练权重混放。
旧 train.py/test.py 的数据默认路径及旧训练入口 NPZ 实际读取路径也已迁移；旧网络配置中的历史预训练路径字符串作为上游记录保留，实际读取取文件名并定位共享目录；不修改 networks/ 三个文件。旧入口仅供作者协议参考，正式实验务必使用 sh/start_train_*.sh 与 sh/start_test_*.sh。旧 checkpoint 如有需要使用 --snapshot_root 或 --checkpoint 指定。
模型检查默认加载共享官方NPZ；仅明确使用 --random-init 才执行随机初始化架构检查。

## 7. EMCAD 风格实验路径（最新）
参考 EMCAD_20261117/261129_DySampledtscy_PointRendkndxh 的 lib/experiment_paths.py（49ad12e699e2b0366a2be9d3d490ed4f9c1f3885）及训练/测试启动器，仅迁移实验产物管理方式。
示例（默认 Synapse shell 参数）：
```text
model_pth/Synapse/model_R50-ViT-B_16/img_224/batch_6/iters_14000/lr_0.0025/seed_1234/amp_0/<YYYYMMDDHHMMSS_uuid12>/
  config.json
  history.csv
  best.json
  topn.json
  epoch_001_valdice_0.800000.pth
  test_results/test_<时间戳_uuid12>/
    test.log
    test_config.json
    summary.json
    predictions/
```
ACDC 默认 iters_20000；明确设置 MAX_EPOCHS 时用 epochs_N，真实总迭代数也记录在 config.json。自动缩放后的实际初始学习率而非未生效的环境变量写入路径；显式 BASE_LR 优先。AMP=0/1 分目录；冒烟使用 smoke_runs 和 smoke_iters_N。每次唯一时间戳加随机后缀，训练目录由 Python 以 exist_ok=False 创建，不覆盖旧结果。训练日志在 logs/train_...log；测试日志在 checkpoint 对应测试目录。训练与测试配置记录实际 run_dir 和 log_file。其余参数与数据划分指纹仍记录 config.json。
正式 shell 和直接 python -m medical.run train 共用命名函数，后者不再必须传 --out；--out 仍可明确覆盖完整目录（此时由调用方负责命名）。测试默认就近保存，支持 OUTPUT_ROOT（单独测试）、TEST_OUTPUT_ROOT（正式 AUTO_TEST）或 Python --out/--output-root 显式覆盖；历史 checkpoint 仍能按 CKPT 或 TRAIN_RUN_DIR 测试，不移动旧文件。旧 train.py/test.py 是独立作者协议，保留原有平铺路径与匹配规则，不参与本次正式入口的层级改造。没有改变网络、训练预算、学习率或评价机制。
