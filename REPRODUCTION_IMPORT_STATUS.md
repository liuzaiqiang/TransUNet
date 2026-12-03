# 导入状态（2026-12-04）
当前 codex_deal_1 已包含完整医学分割适配目录 medical/、sh/、tests/ 和原始审计文档。无需运行旧版 install_patch.py。核心 networks/ 不做修改。
本次针对部署增加：兼容 AMP、共享划分路径、明确可选患者级 listed_slices 验证、自动验证选优后测试、默认 PNG 与无损预测分离、重绘入口、可追踪的验证范围。详见 HOW_TO_RUN.md。
远程静态审查不等于GPU验收；原始真实模型、官方NPZ和服务器真实数据仍须在实际环境通过冒烟测试。不要用 smoke 结果作为正式论文指标。
