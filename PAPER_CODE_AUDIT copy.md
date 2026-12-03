# TransUNet 论文与代码审计

目标：liuzaiqiang/TransUNet，codex_deal_1，02ef0010b36eb8328b5e689eadaf613602edf9b8。只读参考：liuzaiqiang/EMCAD_20261117，261129_DySampledtscy_PointRendkndxh，49ad12e699e2b0366a2be9d3d490ed4f9c1f3885。

论文：2021二维版 https://arxiv.org/abs/2102.04306 （第3节、第4.2节、第6页）；正式扩展版 Medical Image Analysis 97 (2024) 103280, https://doi.org/10.1016/j.media.2024.103280。上游 https://github.com/Beckschen/TransUNet。2024扩展版的主要3D实验不是本次二维代码的复现目标。

|项目|论文/代码依据|结论与处理|
|---|---|---|
|模型|2021 §3.2、networks/vit_seg_configs.py get_r50_b16_config|保留R50-ViT-B_16：ResNetV2 blocks 3/4/9，ViT 12层、hidden 768、heads 12、MLP 3072；decoder 256/128/64/16，n_skip=3，单3×3分割头。|
|输入|§4.2、VisionTransformer.forward|224×224，灰度输入重复为3通道；不引入EMCAD适配卷积。|
|训练|§4.2、trainer.py|SGD、0.01、momentum=.9、weight_decay=.0001、默认batch24，0.5 CE+0.5原始平方分母Dice，poly 0.9；保持。|
|训练预算|§4.2、train.py、trainer.py|论文14k Synapse、20k ACDC；原代码150 epochs，max_iterations参数不生效。默认采用明确迭代预算；可选择150 epochs等官方代码预算。|
|预训练|README、vit_seg_configs.py、VisionTransformer.load_from|保留作者Google JAX NPZ转换，检查所有encoder参数被copy_，不静默随机初始化。|
|划分|§4.1、trainer.py|原Synapse 18/12病例，论文称12为validation，代码无独立验证选择。正式对比必须固定train内部患者级val，不使用test选权重。ACDC论文70/10/20，实际按公共数据列表，不强制比例。|
|指标|utils.py calculate_metric_percase|空GT且有预测返回1/0、空预测且有GT返回0/0；新入口纠正Dice，HD95未定义记录null并报告数量。|
|路径|train.py/test.py|原代码覆盖CLI路径、训练/测试模型与轮数默认不同；新入口显式公共目录，checkpoint恢复配置。|
|资源|datasets/dataset_synapse.py|安装器以原始blob为前提，修复列表、NPZ、H5资源关闭及过时SciPy导入。|
|图像日志|trainer.py|固定batch[1]、常量归一化除零；新入口不使用这一旧日志分支。|
|统计|原仓库没有复杂度入口|新增THOP三通道统计，保持EMCAD口径，不乘2；自定义StdConv2d和attention矩阵乘可能漏计。|

问题清单：P0=5（路径覆盖、无独立验证、两类空掩膜错误、train/test变体冲突）；P1=6（epoch默认冲突、迭代参数无效、batch索引、除零、文件关闭、配置恢复）；P2=2（空间元数据、输出管理）。以上13项均在新增入口中处理或规避；旧入口仅资源问题原位修改，其余旧入口仍保留供追溯；真实验证未通过，不能宣称已确认修复。P3未单独统计。ColonDB不属于原论文实验任务，本次不强行适配；ACDC是论文任务但当前仓库没有原生完整入口，新适配未在真实数据验收。未修改网络定义。
