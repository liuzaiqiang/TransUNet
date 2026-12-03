# 公共数据与指标

全部只读，默认以项目根目录为基准向上四级/data。Synapse: train_npz/*.npz(image,label)，test_vol_h5/*.npy.h5(image,label)，lists/lists_Synapse/{train,test_vol}.txt；复用其他模型已固定的患者级JSON。独立val需完整H5（与训练切片逐张核对），或用原始NIfTI深度核实NPZ覆盖完整后在线重组，不把test_vol用作val。预处理CT原值应为0..1，训练增强保持原作者随机旋转/翻转与标签最近邻；验证、测试逐片三次插值到224，argmax后最近邻恢复，三维评估。

ACDC: data/ACDC/{train,valid,test}，lists_ACDC/{train,valid,test}.txt，NPZ键img,label。train/valid为2D，test为3D，valid按case和ED/ES分组并按整数层号重组；患者ID不得跨集合。文件名解析与EMCAD命名规则一致；真实数据若不符合应明确处理而非猜测。连续层号不等于证明完整深度，仍须原始资料核验。

Synapse参考类别顺序（EMCAD test_synapse.py当前第174行）：0背景、1主动脉、2胆囊、3左肾、4右肾、5肝、6胰腺、7脾、8胃。标准原始BTCV对应编号8/4/3/2/6/11/1/7。preflight可对原始13类标签与预处理文件交叉统计，绝不自动改标签。原始标签文件不存在或不是原始13类时，不能认定语义映射通过。ACDC默认0背景、1 RV、2 MYO、3 LV，也需要数据来源核实。

指标：逐病例逐前景类别Dice、IoU、HD95、ASSD、Precision、Recall、Specificity、MAE、TP/FP/FN/TN；背景不纳入。均空Dice/IoU undefined，单边空Dice/IoU=0，HD95/ASSD两类空情况均undefined而非0。报告有效个数与空掩膜计数，距离汇总只含双方非空，可能产生选择偏差，应联合报告失败率；不要与旧EMCAD空掩膜规则直接比较。HD95合并双向表面最短距离取95百分位，ASSD为双向均值的平均，与此前U-Net适配相同；与其他实现（例如按所有表面点加权）可能不同。默认单位voxel_grid，不是mm；尚未支持真实spacing接入。不伪造NIfTI，保存image/gt/prediction无损NPZ。

Synapse染色严格沿用参考源码调用segmentation_mask_overlay.overlay_masks：按类别1..8排列mask，颜色集合red/darkorange/yellow/forestgreen/blue/purple/magenta/cyan，CSS4名称排序字典，alpha=.5，300dpi，finally关闭figure。具体器官颜色以真实库运行和GT语义核验为准。SAVE_PNG=0默认不批量渲染；打开则输出叠加图和错误图。错误图红=FP、蓝=FN、紫=前景错类。未实现概率图/NIfTI/逐切片指标及ROI自动选择。
