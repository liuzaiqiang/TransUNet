# 2026-12-04 部署补充审计
审查基点 eae157b0bca5b490b2f30be659065a7550206989；只允许修改 TransUNet/codex_deal_1。三个 networks/ 文件相对于原始 02ef0010b36eb8328b5e689eadaf613602edf9b8 的 Git blob 完全一致；保留 R50-ViT-B/16、跳连、解码器、损失和 SGD/poly 机制。EMCAD 仅只读参考。
修复：AMP关闭时不构造GradScaler，开启时兼容旧PyTorch2.x；检查CUDA与安全checkpoint加载接口；默认共享划分位置并且仅明确授权才创建；可选listed_slices验证（不接触测试集、不宣称完整体、关闭验证表面距离）；验证预检遍历所有病例；重复切片ID及空/不匹配标签检查；正式训练后自动从best.json测试，smoke只验证且输出隔离；测试默认PNG；无损预测、CSV和summary先保存，图像渲染失败可以独立重绘；匹配EMCAD segmentation-mask-overlay==0.3.4，补充SimpleITK依赖；补充原图/无损类ID mask/FP/FN图与图像抽样控制；更新已经过时的安装说明。Shell默认batch6，按作者README线性学习率0.0025，非实测GPU安全值；作者默认24仍可明确指定。
真实执行：此前三项 CPU 替身模型集成测试，针对本轮修改的 data/run/visualize 三个文件用 Git blob SHA 核对后再运行，3/3通过。另用合成病例验证listed_slices、8种PNG输出和Figure关闭；绘图库使用替身，不能声称实际EMCAD染色库验收。
未完成：实际GPU、真实数据、真实预训练NPZ、完整TransUNet端到端训练、真实绘图库、THOP统计未验收；无完整断点续训、PID/seed队列、真实空间元数据、概率图、逐切片评价。Synapse类别语义须用真实标签证据核验；ACDC距离当前为网格单位，与EMCAD历史固定spacing口径不自动等价。不同空掩膜和ASSD聚合规则的历史结果不可直接混用。新增验证协议需要所有对比模型共用。
