# 修改记录

- medical/model.py：调用原始模型类，深拷贝配置、固定R50/skip/patch、实现与原始DiceLoss等价的向量化计算；预训练通过原始load_from执行并检查参数覆盖。未修改网络定义。
- medical/data.py：公共路径，Synapse统一manifest，独立验证体，ACDC列表与患者分组；所有文件读取with；原作者训练增强。
- medical/run.py：显式预算、独立验证、TopN、checkpoint严格加载、无损预测及CSV、日志位于项目logs，阻止smoke进入正式测试。保留原有优化器/损失/调度器机制。没有完整resume功能，未实现自动PID管理/seed队列。
- medical/metrics.py：空掩膜不计作完美距离，记录有效计数；与原始指标有意不同，必须统一重评。
- medical/visualize.py/compare.py：真实掩膜保存、EMCAD同源染色、图像和GT匹配校验；对比图渲染未实际执行。
- medical/preflight.py：全数据形状与标签范围审计、Synapse原始标签交叉统计；真实数据尚未取得。
- medical/profile.py：THOP三通道估计，未实际运行。
- sh/：Synapse及ACDC训练/验证/测试入口，支持Conda路径环境变量；默认前台，不自动后台运行。
- install_patch.py：锁定目标分支及commit、拒绝覆盖新增文件，原始datasets/dataset_synapse.py只在blob精确匹配时修复3类文件资源关闭及SciPy导入。不自动Git commit/push。没有修改EMCAD。
- tests/：替身合成测试与真实模型检查脚本。后者未运行。
