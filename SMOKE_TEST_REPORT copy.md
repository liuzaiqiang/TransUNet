# 验收报告

环境：CPU PyTorch 2.10.0；无CUDA、无ml_collections、无THOP、无segmentation_mask_overlay、无真实公共数据、无R50+ViT预训练NPZ。GitHub连接器可读目标源码，容器直接git ls-remote/下载失败，未在完整目标Git工作树安装。不能宣布真实模型验收通过。

实际命令：`python -m compileall -q medical tests install_patch.py`；全部shell `bash -n`；`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tests.test_adapter`。最后3项通过。首次测试错误地把最后迭代与best checkpoint混淆（平分取早期），已修正断言后重跑通过。原始日志test_results_cpu.txt。端到端仅使用1×1卷积StandIn和32×32合成数据，非真实TransUNet；仅用于验证数据/训练/验证/选权重/严格加载/测试保护/保存接口。

| 项目 | Synapse | ACDC |
|---|---|---|
| 静态语法/Shell | PASS | PASS |
| 原始Dice数学等价、空mask | PASS | PASS |
| 替身网络合成训练、验证、保存、重载 | PASS | PASS |
| 合成测试集推理函数、正式测试保护 | PASS | PASS |
| 真实TransUNet实例化、224前后向、参数更新 | NOT RUN | NOT RUN |
| 官方NPZ加载、位置编码、覆盖率 | BLOCKED | BLOCKED |
| 真数据读取、标签语义、短训练 | BLOCKED | BLOCKED |
| 目标GPU与显存、真实训练时长 | NOT RUN | NOT RUN |
| 同源高清染色、真实对比图、THOP | NOT RUN | NOT RUN |
| 正式训练许可 | 未达到 | 未达到 |

真实模型检查脚本 tests/check_real_model.py 已提供，但尚未执行。先在服务器使用实际权重与目标batch验收，再开展真实数据冒烟。正式训练禁止随机初始化；测试禁止smoke权重与截断；不能借此保证论文指标。旧训练/测试入口未全部原位修复，使用新sh入口。
