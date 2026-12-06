# Round34：Cell30 独立专家对照

已完成 6 个模型家族的独立预测对照，包含原始/对数输入、单种子/多种子、单模型中位数/近似均值等配置。没有单个配置同时超过 R30 的 MAE 与 RMSE，未替换现有融合方案，未提交官网。

详见 [完整结果与复现说明](independent/README.md)、[全部五项指标](independent/comparison.csv)、[各区间指标](independent/per_fold.csv)。正式预测位于 [independent/csv](independent/csv)，包含独立配置和融合参照，文件名明确区分。

独立专家对照完成后，用户要求恢复动态门控。原 plan.json 中三种门控现已训练完成，另在 R35 测试三种以 R30 为基准的门控；完整结果与导出的研究候选见 [R35 报告](../round35_cell30_dynamic_20261103/README.md)。尚未发现同时超过 R30 的 MAE、RMSE 的门控，不自动提交。

Timestral 与 t0-gamma 已在原服务器完成 42 组推理，原生分位数及日志保存在 foundation/ 和 inference.log；原有专家使用已保存的同起点独立预测。评估使用 576、1008、1439 三个互不重叠的 289 步标签区间，所有历史区间此前均已被查看，不代表独立隐藏测试。

新增 37158 服务器已验证连接及 RTX 5090；预装 Python 3.8.10、PyTorch 1.13.1+cu117。本轮旧服务器任务已完成，新服务器暂未安装依赖或启动任务，不重复消耗算力。
