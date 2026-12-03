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
Synapse 恢复原作者18个训练病例、12个评价病例。直接使用上四级 data/Synapse/lists/lists_Synapse/train.txt 和 test_vol.txt，**不需要额外 JSON、原始 CT 或独立验证 H5**。12例评价集同时用于本工程每轮验证及最终评价；没有第三个独立测试集。TopN/Best 属于本工程附加的选权重方式，不是2021年作者旧 trainer.py 的每轮验证行为。SAVE_LAST=0（默认）时不额外保存最后一轮权重；SAVE_LAST=1时正常训练结束无条件保存last.pth，不占TopN容量。切勿把用12例选出的最佳分数描述为独立测试成绩。

```bash
python -m medical.preflight --dataset Synapse --out synapse_preflight.json
SMOKE_TEST=1 MAX_TRAIN_BATCHES=2 BATCH_SIZE=6 bash sh/start_train_synapse.sh
MAX_ITERATIONS=14000 BATCH_SIZE=6 BASE_LR=0.0025 bash sh/start_train_synapse.sh
# 单独评价最佳权重
TRAIN_RUN_DIR=/实际训练目录 bash sh/start_test_synapse.sh
# 手动测试榜内任一权重（例如需要预测图时）
CKPT=/实际训练目录/epoch_247_dice_78.9100_hd95_28.1200.pth bash sh/start_test_synapse.sh
```

## 3. ACDC
默认data/ACDC路径与EMCAD一致，训练、验证、测试固定原列表，不自行划分。检查真实文件名及ED/ES分组、标签语义。

```bash
python -m medical.preflight --dataset ACDC --out benchmark_splits/acdc_preflight.json
SMOKE_TEST=1 MAX_TRAIN_BATCHES=2 BATCH_SIZE=6 bash sh/start_train_acdc.sh
# 确认真实模型与数据冒烟通过后：
MAX_ITERATIONS=20000 BATCH_SIZE=6 BASE_LR=0.0025 bash sh/start_train_acdc.sh
PHASE=val CKPT=/实际验证best权重.pth bash sh/start_test_acdc.sh
CKPT=/实际验证best权重.pth SAVE_PNG=0 bash sh/start_test_acdc.sh
```

## 4. 输出和统计
项目 logs/ 集中保存带核心超参数的训练日志；model_pth/<dataset>/model_.../img_.../batch_.../iters_...或epochs_.../lr_.../seed_.../amp_.../<run_id>/ 存 config.json、pretrain_audit.json、history.csv、history.json、topn.json、best.json 及 Synapse TopN 权重（ACDC仅best.pth和best.json，无榜单）；默认在所选 checkpoint 的父目录 test_results/<phase_run_id>/ 保存指标、test_config.json、日志和 predictions/。smoke_runs 独立。`python -m medical.profile --dataset Synapse`（或ACDC）输出THOP估计，注意漏计和单位。实际模型参数量、显存、训练速度均需服务器实测。

```bash
python -m medical.compare --dataset Synapse --sample case0008:20 --model TransUNet=/实际测试predictions --model EMCAD=/实际EMCAD预测目录 --out comparison.pdf
```
支持多个--sample与--model。要求各模型有匹配的原图、GT及预测；EMCAD NIfTI读取需要SimpleITK；此前U-Net NPZ如果没有image键，需要重新导出原图证据后才可比较。对比工具未联调。测试默认 SAVE_PNG=1，同时保存无损体和 PNG；设置 SAVE_PNG=0 只保存无损体。可用 PNG_STRIDE=5 或 MAX_PNG_SLICES=3 仅控制制图数量，不改变测试评价范围。未支持完整断点续训、真实spacing、NIfTI写入、概率图、切片级指标和批量汇总工具。测试summary中的距离是网格单位，不可直接作为毫米。若使用其他模型旧评价规则，须统一重评。

## 5. 快速部署（当前远程分支优先）
先激活已工作的 CUDA PyTorch 环境（建议 PyTorch 2.x，避免覆盖 EMCAD 的依赖），按缺失项安装 requirements-medical.txt，染色库固定为 EMCAD 的 0.3.4。
Synapse 使用原始18/12两份TXT列表，不需要共享JSON。
以下假设已核验权重和器官标签语义，使用默认公共路径：
```bash
export BATCH_SIZE=6 CUDA_VISIBLE_DEVICES=0
SMOKE_TEST=1 MAX_TRAIN_BATCHES=2 bash sh/start_train_synapse.sh
# 确认冒烟训练和验证图均成功；正式训练无需额外标签来源参数。
MAX_ITERATIONS=14000 bash sh/start_train_synapse.sh
# ACDC 使用独立的现有列表
SMOKE_TEST=1 MAX_TRAIN_BATCHES=2 AUTO_TEST=1 SAVE_PNG=1 bash sh/start_train_acdc.sh
MAX_ITERATIONS=20000 AUTO_TEST=1 SAVE_PNG=1 bash sh/start_train_acdc.sh
```
AUTO_TEST=1 仅用于ACDC训练成功后评价best；Synapse训练期间的入榜完整评价保留，训练结束后不重复测试。Synapse需要预测图时可手动测试。smoke只验证1个病例，不能用作正式结果；手动或ACDC自动制图默认最多保存3张切片（自动冒烟路径）。正式评价覆盖全部病例。训练与测试分别使用独立进程、独立日志；输出 RUN_DIR。
单独测试可使用 TRAIN_RUN_DIR（读取该训练目录 best.json）或 CKPT。若只需从已有无损预测重绘：
```bash
python -m medical.run render --dataset Synapse --predictions /实际测试目录/predictions --png-stride 1
```
注意：没有真实训练权重时无法在10分钟内获得有科研价值的正式分割结果；冒烟图仅用于确认程序与绘图链路。既有完整权重需要匹配本适配的checkpoint/config/原始列表指纹，不允许通过随机模型冒充。

## 6. 公共资源默认路径（最新）
项目根目录以代码文件位置为准，不依赖运行时工作目录。medical/paths.py 集中定义公共资源：
- 上四级 data/Synapse/train_npz、test_vol_h5、lists/lists_Synapse。
- 上四级 data/ACDC/train、valid、test、lists_ACDC。
- 上四级 pretrained_pth/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz。
- Synapse 不再要求 benchmark_splits/synapse_fixed.json；原有JSON不删除，历史权重仍按其原配置追溯。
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
  epoch_001_dice_80.0000_hd95_15.0000.pth
  test_results/test_<时间戳_uuid12>/
    test.log
    test_config.json
    summary.json
    predictions/
```
上述 iters_14000 为显式论文迭代预算示例，ACDC 对应 iters_20000。现在两个专用训练入口默认 epochs_150；直接调用Python且不指定预算仍沿用论文迭代预算。真实总迭代数记录在 config.json。自动缩放后的实际初始学习率而非未生效的环境变量写入路径；显式 BASE_LR 优先。AMP=0/1 分目录；冒烟使用 smoke_runs 和 smoke_iters_N。每次唯一时间戳加随机后缀，训练目录由 Python 以 exist_ok=False 创建，不覆盖旧结果。训练日志在 logs/train_...log；测试日志在 checkpoint 对应测试目录。训练与测试配置记录实际 run_dir 和 log_file。其余参数与数据划分指纹仍记录 config.json。
正式 shell 和直接 python -m medical.run train 共用命名函数，后者不再必须传 --out；--out 仍可明确覆盖完整目录（此时由调用方负责命名）。测试默认就近保存，支持 OUTPUT_ROOT（单独测试）、TEST_OUTPUT_ROOT（正式 AUTO_TEST）或 Python --out/--output-root 显式覆盖；历史 checkpoint 仍能按 CKPT 或 TRAIN_RUN_DIR 测试，不移动旧文件。旧 train.py/test.py 是独立作者协议，保留原有平铺路径与匹配规则，不参与本次正式入口的层级改造。目录改造不改变网络、训练预算或学习率；当前Synapse已恢复18/12两集合协议。

## Synapse 专用动态 TopN（当前版本，以此节为准）
参照 EMCAD_20261117/261129_DySampledtscy_PointRendkndxh @49ad12e699e2b0366a2be9d3d490ed4f9c1f3885 的 trainer.py、utils/synapse_candidate_selection.py、sh/start_train_synapse.sh。
- TOPN_ENABLED=1（默认）启用；TOPN=5（保持当前分支默认），TOPN_DICE_THRESHOLD=0.0（百分数，避免直接照搬EMCAD的84.10导致空榜）。例如 TOPN=6 TOPN_DICE_THRESHOLD=84.10。未满N时达到门槛即入榜；满N后还须严格超过当前末位验证Dice；同分优先早期轮次，排名使用未舍入的小数。
- Synapse每轮在原12例test_vol计算基础Dice；只有入榜轮次再完整推理12例并计算Dice、HD95、IoU、ASSD。ACDC不启用TopN；独立valid选单一best.pth，训练期间不触发test，不生成任何TopN文件。
- 文件名 epoch_247_dice_84.7916_hd95_12.4443.pth（示意，非实际指标）；Dice为完整评价百分数，HD95为网格单位（并非mm），未定义则NA且记录有效数量。榜单始终按基础验证Dice排序。使用原有medical.metrics口径，不复制EMCAD历史空掩膜错误。
- topn.json / topn_manifest.json 当前榜单；topn_history.csv 和 topn_history.jsonl 保存全部历史入榜轮次（包括已出榜），JSONL含病例/器官明细；evaluation_timing.csv / evaluation_summary.json 记录两阶段耗时；history.csv每轮包含验证与是否入榜、完整指标（未入榜为空）。先保存权重和原子发布榜单，再删除被挤出的权重。SAVE_LAST=0时最终.pth数量就是榜单保留数量；SAVE_LAST=1时额外保存last.pth及last.json，不参与排名或淘汰。
- TOPN_ENABLED=0：不触发额外完整推理，严格刷新验证Dice才覆盖best.pth。门槛仅作用于启用榜单时。没有满足门槛的轮次则榜单为空，无best.json；日志明确记录空榜；SAVE_LAST=1仍保存最终权重，可显式用CKPT=/实际目录/last.pth手动测试（即使无best.json）。SAVE_LAST=0则无兜底权重。旧实验last仍兼容。正式评价时CKPT可指向榜内任意保留权重；TRAIN_RUN_DIR仍取榜首。冒烟权重禁止正式测试。
- 入榜测试仅计算全量指标与日志，不自动保存所有PNG（与参考EMCAD一致）；需要制图时使用已有测试入口和SAVE_PNG=1。Synapse训练结束后不再自动评价或制图，AUTO_TEST对Synapse无效。
- Synapse的12例同时用于排名和评价，不能称为独立测试；论文需公开协议。ACDC训练期间不访问test，训练结束后可按AUTO_TEST设置测试best。
```bash
TOPN_ENABLED=1 TOPN=6 TOPN_DICE_THRESHOLD=0 bash sh/start_train_synapse.sh
AUTO_TEST=1 bash sh/start_train_acdc.sh # 无TopN，训练完仅测试best
CKPT=/实际实验目录/epoch_247_dice_84.7916_hd95_12.4443.pth SAVE_PNG=1 bash sh/start_test_synapse.sh
```

**范围限制：** TopN仅限Synapse。`sh/start_train_synapse.sh` 提供三个参数；ACDC入口不设置、不传递，Python层也强制不启用（即使外部传入TopN参数），ACDC仅保留单一best.pth和best.json，无TopN榜单/历史或入榜完整测试。既有实验产物不迁移、不删除。

## 多随机种子连续运行（仅调度层）

参考 EMCAD 的 `sh/run_seed_queue.sh`（49ad12e699e2b0366a2be9d3d490ed4f9c1f3885）。TransUNet 的单次启动器默认后台执行；队列内部显式设置 TRANSUNET_FOREGROUND=1 并用独立子进程与 wait 等待完整任务退出（包括 AUTO_TEST），不使用 source 或轮询 PID。只支持现有 Synapse、ACDC；模型结构、数据划分、优化器、训练预算和 TopN 均不变。

```bash
# 顺序训练三个种子，沿用现有单次启动器配置
bash sh/run_seed_queue.sh synapse 2222 3407 5678
# 每个种子训练完成后自动测试对应最佳权重，再运行下一个种子
AUTO_TEST=1 CUDA_DEVICE=0 bash sh/run_seed_queue.sh acdc 2222 3407 5678
# 后台执行整个队列；沿用已配置的环境和数据
mkdir -p logs
nohup env CUDA_DEVICE=0 bash sh/run_seed_queue.sh synapse 2222 3407 5678 > "logs/queue_launch_$(date +%Y%m%d_%H%M%S).log" 2>&1 < /dev/null &
# 失败后继续后续种子（最终若有失败仍返回非零）
CONTINUE_ON_ERROR=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
```

- 默认 AUTO_TEST=0；仅ACDC可设AUTO_TEST=1，等待该种子的训练及自动测试结束。Synapse始终只等待训练（含入榜完整评价），旧命令即使传AUTO_TEST=1也不触发训练后测试。若Synapse门槛过高则可能空榜，SAVE_LAST=1可保留最后一轮，默认0不保存。
- 每次启动均使用独立 SEED，其他环境变量（如 BATCH_SIZE、MAX_EPOCHS、BASE_LR、TOPN、CONDA_BASE、CONDA_ENV_PREFIX 等）继承当前配置。Synapse TopN 不作用于 ACDC。CUDA_VISIBLE_DEVICES 优先于 CUDA_DEVICE。
- 队列默认失败即停，CONTINUE_ON_ERROR=1 才继续。启动前校验全部种子的整数格式和 NumPy 取值范围，允许重复种子（如 2222 2222 3407），不去重，逐次独立训练。要求 Linux util-linux 的 setsid；通过独立进程组停止当前任务。
- 项目 logs/seed_queue_数据集_时间_随机.log 为队列日志；同名 .d/ 存放 queue.pid、active.pid（运行期间）、state.txt、status.tsv、seed_种子_年月日_时分秒.log（每次实际启动时取秒级时间戳；仅在同秒重名时等待下一秒，不覆盖）。状态表按执行顺序记录每次任务的退出码、起止时间、训练目录与控制台日志。原单次训练日志、超参数目录和 checkpoint-local test_results 保持不变。
- 停止队列用 kill -TERM 队列PID（查看 queue.pid），信号会转发给当前任务进程组。不要用 kill -9 停队列，因为无法执行清理。
- 默认前台与参考 EMCAD 一致；若需关闭终端继续运行，使用上述 nohup。队列仅保证自身内部串行，不阻止其他独立任务占用同一 GPU。

## 单次任务后台运行（当前版本，以此节为准）

四个 `sh/start_train_*.sh`、`sh/start_test_*.sh` 默认通过 nohup + setsid 后台启动；父进程不执行 Conda 激活或 PyTorch 导入，打印 PID、PID_FILE、LOG_FILE、STATUS_FILE、JOB_DIR 后立即返回。实际依赖预检和训练/测试在后台完成。PID 是整个任务的监督进程，训练及可选自动测试共享其进程组。启动成功不代表计算成功。

```bash
bash sh/start_train_synapse.sh
AUTO_TEST=1 bash sh/start_train_acdc.sh
CKPT=/实际权重路径.pth bash sh/start_test_synapse.sh
TRAIN_RUN_DIR=/实际实验目录 bash sh/start_test_acdc.sh
# 查看返回的 LOG_FILE / STATUS_FILE，以下以实际返回路径替换
tail -F /实际JOB_DIR/console.log
cat /实际JOB_DIR/state.txt
cat /实际JOB_DIR/exit_code.txt
# 仅在任务运行中停止整个任务（不要使用 kill -9）
kill -TERM "$(cat /实际JOB_DIR/job.pid)"
# 调试需要前台时显式指定
TRANSUNET_FOREGROUND=1 bash sh/start_train_synapse.sh
```

每次单次运行有独立的 logs/launch_train_Synapse_时间_随机.d/ 或 logs/launch_test_ACDC_时间_随机.d/（实际数据集名和任务类型对应）。其中 console.log 捕获完整控制台日志和初始化错误，job.pid 是监督进程PID，child.pid 为执行子进程PID，state.txt 为 STARTED/RUNNING/SUCCESS/FAILED/INTERRUPTED，exit_code.txt 在任务结束时记录实际退出码。PID文件是历史记录，结束后不要直接据此终止进程。Python 原有 logs/train_*.log、权重目录、test_results/<run_id>/test.log 不变；实际 RUN_DIR 由原流程生成后打印到 console.log。无需提前创建模型输出目录。

多种子队列默认仍在前台（可用外部 nohup 整体后台运行），内部强制 TRANSUNET_FOREGROUND=1，确保 wait 等待当前训练及其可选自动测试结束；AUTO_TEST=0 保持原默认值；仅ACDC设AUTO_TEST=1时每个种子训练后自动测试，再启动下一个。测试失败与训练失败均按 CONTINUE_ON_ERROR 策略处理；Synapse不执行训练后自动测试，最后一轮是否额外保存由SAVE_LAST决定。队列自身不限制其他独立启动的队列或单次任务占用同一GPU。无需重新安装虚拟环境。

### Synapse 最后一轮权重开关
在 `sh/start_train_synapse.sh` 设置 `export SAVE_LAST="${SAVE_LAST:-0}"`。0不保存；1在训练正常完成后额外保存 `last.pth` 和 `last.json`，与TopN开关、门槛无关，不追加推理，不触发自动测试。配置写入config.json及启动日志；ACDC忽略此参数。
```bash
SAVE_LAST=1 bash sh/start_train_synapse.sh
mkdir -p logs && nohup env SAVE_LAST=1 CUDA_VISIBLE_DEVICES=0 bash sh/run_seed_queue.sh synapse 2222 3407 5678 > logs/queue_synapse_$(date +%Y%m%d_%H%M%S).log 2>&1 < /dev/null &
CKPT=/实际训练目录/last.pth bash sh/start_test_synapse.sh
```

## 实验可追溯记录

训练启动器在依赖预检前打印实际命令参数、GPU可见设备、Conda环境及自动测试设置，后台/队列控制台日志仍由现有启动器保存。Python在模型构建和验证病例预检查前，将解析后的训练配置逐项打印到原训练日志及控制台，并原子写入原实验目录的 config.json。保留的每个 checkpoint 内部 config 与 config.json 一致。

新增 config 字段：launch_arguments（原始解析的Python CLI参数，最终生效值仍以config顶层字段为准）、runtime（带时区的记录时间、主机、PID、Python解释器和版本、Conda、PyTorch/CUDA/cuDNN、GPU型号/总显存/计算能力、关键依赖版本、可见GPU、确定性设置、RUN_PURPOSE、Git提交及已跟踪文件是否有未提交修改）、launcher_settings（Shell传递的AUTO_TEST/SAVE_PNG/TEST_OUTPUT_ROOT；直接Python调用可为空）。不采集全部环境变量；不可取得的可选信息记为null或缺失。Git状态只检测已跟踪文件，不等于保存代码快照。PyTorch CUDA版本为编译版本，不是驱动版本。显存单位为字节。

test_config.json 原有训练config及checkpoint SHA256保留，另记 test_arguments 和 test_runtime，区分训练时环境与实际测试环境；测试参数同时写入测试日志。已有每迭代日志、history.csv、TopN历史、预训练审计、权重目录及选权重逻辑不变。仅新运行生成新增字段，不改写历史实验。

## 专用训练脚本顶部参数（当前版本）

`sh/start_train_synapse.sh` 与 `sh/start_train_acdc.sh` 集中定义 MAX_EPOCHS、MAX_ITERATIONS、IMG_SIZE、BATCH_SIZE、BASE_LR、NUM_WORKERS、SEED、USE_AMP；ACDC 另有 AUTO_TEST，Synapse 原有 TOPN 和 SAVE_LAST 配置保持不变。外部环境变量优先（包括队列逐次传入的 SEED）。两个专用入口顶部均有 DEFAULT_MAX_EPOCHS=150，可直接改为任意正整数（如300、400），并非最大允许值。MAX_EPOCHS 和 MAX_ITERATIONS 均为空时使用该默认轮数；外部 MAX_EPOCHS 非空时优先使用指定轮数，显式给 MAX_ITERATIONS 时不补填 MAX_EPOCHS。若两者均显式非空，沿用原互斥校验。论文第4.2节为 batch24、LR0.01、Synapse14000次与ACDC20000次迭代；原作者公开Synapse trainer 默认150轮。ACDC默认150轮是本工程统一设置，不是原论文报告值。当前batch6及按batch线性缩放LR的规则不变；BASE_LR为空时自动计算，显式非空值优先。直接调用公共脚本或Python且不指定预算仍保留论文迭代默认值。

```bash
# 专用入口默认150轮，或明确指定轮数
bash sh/start_train_synapse.sh
MAX_EPOCHS=150 bash sh/start_train_acdc.sh
# 论文迭代预算（保证另一预算为空）；若显存允许可同时采用论文batch24和LR0.01
MAX_EPOCHS= MAX_ITERATIONS=14000 BATCH_SIZE=24 BASE_LR=0.01 bash sh/start_train_synapse.sh
MAX_EPOCHS= MAX_ITERATIONS=20000 BATCH_SIZE=24 BASE_LR=0.01 bash sh/start_train_acdc.sh
```

Synapse当前2211切片，batch24时150轮为13950次迭代，接近论文14k；batch6时150轮为55350次迭代，训练样本遍历次数相同但优化步数不同。ACDC的实际迭代数由真实训练列表及batch计算。目录、配置、权重、日志记录实际预算；不修改模型、优化器、TopN、后台调度或自动测试策略。

## 输入文件加载审计日志

训练和测试沿用现有日志路径；正式入口在读取输入前创建对应日志，便于排查初始化失败。新增统一标记：
- `[FILE_LOAD_START]`：开始载入预训练权重或分割 checkpoint。
- `[FILE_LOAD_OK]`：指定文件实际读取成功（样本经过原有内容检查）；包含文件类型及绝对路径。训练样本在首轮实际读取时记录一次，验证/测试样本、数据列表、checkpoint 索引及预测 NPZ 在本次进程首次成功读取时记录；每个新训练/测试任务重新记录。数据仍按原逻辑读取，不缓存、不额外推理。
- `[PRETRAIN_AUDIT]`：预训练权重已通过原有参数覆盖率检查，记录加载元素数、模型总元素数、加载比例及 SHA256；完整审计仍在 pretrain_audit.json。
- `CHECKPOINT_MODEL_STRICT`：checkpoint 已严格加载至网络，区别于仅成功反序列化。
- `[FILE_CHECK_OK]`：列表与数据划分检查成功（并不表示所有样本内容已读取）。
- `[FILE_LOAD_FAILED]` / `[FILE_CHECK_FAILED]`：失败及异常路径，后续重复读取失败也不抑制；仍按原有逻辑报错退出。随机初始化冒烟模式记录 `[FILE_LOAD_SKIPPED]`，不会谎报成功。
- 数据文件的成功记录不代表训练成功，也不代表未实际读取的数据已验证。训练首轮受 DataLoader 预取影响，实际读过的文件可能多于用于优化的样本；后续成功读取不刷屏。
