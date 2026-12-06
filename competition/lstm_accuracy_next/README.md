# 纯 LSTM：多尺度、分位数和分布预测实验

仅比赛原始 CSV，从随机权重开始训练。没有预训练模型、外部预测输入、教师或蒸馏。外部预测仅由独立评分模块读取。训练主干仍是 LSTM，增加多尺度编码、历史相关小区上下文和预测头；不宣称发明新的 LSTM 算法。

本轮登记 **24 结构 × 4 检查点 × 3 个开发起点**。从每类预测头选一个，共三种结构，开发集再固定纯模型内部混合权重 **[0.1, 0.2, 0.7]**，随后才评确认区间。三个结构分别是：point_peer_direct@1000, mq_peer_season@1000, normal_peer_season@100。各自三种子均重新训练，不根据确认结果挑选。

最终固定配方、三个种子平均，相对旧纯 LSTM 三种子平均：六区间平均相对误差改善 **+1.3636%**，改善 **5/6** 个区间；五项均值全改善为 **False**，最差单项退步 **5.2760%**。正数表示改善，负数表示退步。相对旧纯单模型改善 +1.9489%；相对上一轮纯三种子改善 +1.2610%；对当前 quantile15 融合仍有 **+4.4428%** 差距（负数代表纯模型更优）。

五指标六区间均值改善：MAE +1.0286% | RMSE +0.8671% | MAPE +2.3678% | M3 -1.0331% | M6 +3.5876%。固定种子 42 的纯内部融合改善 +1.2465%，三种子收益单独报告，避免把随机平均效果都归因于结构。

失败实验同样计入：96个单结构/检查点里，开发平均误差改善的有 **1** 个，五指标开发均值全改善的有 **0** 个。完整表展示较长训练与额外机制是否过拟合；不能把内部组合的开发收益直接等同于单头结构突破。

分组解释：高流量（≥100万）MAPE改善 +3.5876%，30万–100万中流量MAPE改善为 -4.5049%（负数是退步），这是M3仍弱的直接来源。中流量平均相对有符号偏差由旧方案 -2.8386% 变为 +2.4401%；低流量MAPE改善但RMSE改善为 -23.5470%，说明还存在局部大误差。它们是结果诊断，不是因果证明，也没有用于本轮确认后调参。

所有区间历史已反复查看且部分重叠；不是独立盲测，没有统计显著性保证，隐藏测试结果未知。既有模型与候选均保留，本轮候选没有自动提交比赛。

## 假设与实现

- 分段和多尺度：每 12 点构成 LSTM token，共享 LSTM 处理尺度 1/3/6；历史窗口加入 13/73 点平滑量。未来查询结合时间、身份和可见季节值，通过注意力读取编码状态，预测 73 个节点并插值为 289 点。
- 三类头：单一 pinball、严格有序的 q20/q40/q50/q60/q80、对数高斯位置与尺度。分布转点预测的规则是开发前固定的经验假设，不是五指标理论最优规则；特别不能把这里的 beta 视作 MAPE 最优解。
- 跨小区信息：只根据输入窗口历史相关性选择 top8 小区，读取过去形态和各自可见季节统计；不假设地理邻接、不使用未来其他小区真值。
- 四个变体：直接预测、50% 季节基准中心、历史块遮挡加小噪声、短期水平锚定。最后一个用最近 12 点与相应同钟点季节差，固定按 exp(-h/72) 衰减。它针对此前 DEV 前 96 步偏弱的证据；训练前修订登记保留在 `protocol_initial.json` 与 `amendment.json`。
- 损失为原始训练期的分布/分位数损失加五指标归一化误差。部分训练标签严格遮挡 cutoff 之后的部分，按预测跨度覆盖率平衡。窗口标准化、季节、相关矩阵和损失尺度均仅用可见数据。

## 先看文件

- `output/jupyter-notebook/pure-accuracy.ipynb`：已执行的教学与结果 Notebook。
- `runs/summary.json`：三结构 × 三种子及种子平均、固定结构融合的完整汇总。
- `reports/metric_gains.csv`：每个区间五指标变化，能直接看到退步。
- `reports/slices.csv`：前中后预测跨度与低中高流量分组，参考旧纯三种子，供解释效果而不重新挑选模型。
- `reports/development_all.csv` 和 `runs/screening.json`：全部 96 个结构/检查点结果，包括失败配置。
- `runs/frozen.json`：仅 DEV 选择的结构、固定权重、桥接候选排序、源码与预测哈希。
- `runs/confirmation.json`：冻结后的单次历史确认，不用于重新选参。
- `runs/reload.json`：63 份权重跨进程重载、前缀扰动检查。CPU/GPU 小批学习与第 289 步检查另见 `runs/verification_*.json`。
- `runs/training_prefix_checks.json`：六起点全部训练样本、标签、遮罩、权重、归一化和损失尺度的前缀不变性逐张量核验。
- `environment.json`、`delivery_manifest.json`：依赖版本和交付文件哈希。本轮独立 GPU 阶段记账 **0.3649 小时**。

最终默认研究候选为 `runs/final/ensemble/equal_average/candidate.csv`，单种子另存 `runs/final/ensemble/42/candidate.csv`；各单头候选在 `runs/final/member0` 等目录。CSV 均为 289 行、217 个流量列加 timestamp，有限非负且列顺序一致。

## 运行

保持同级 `lstm_pure_next/`、`lstm_scratch/` 及原始数据目录，它们提供数据工具而不提供模型权重。PyTorch 版本详见环境记录；权重使用安全 `weights_only=True` 读取并校验数据/源码哈希。

```bash
# 权重重建最终三结构、三种子组合，不重新训练
python predict.py --device cpu --output reconstructed.csv
python predict.py --device cuda --seed 42 --output reconstructed_seed42.csv

# 先验证交付清单
python package.py verify
# 正确性会刷新验证记录与GPU账本；要保留原清单，请先复制实验目录
python accuracy.py verify --device cpu
python accuracy.py verify --device cuda

# 原始固定矩阵；身份相同的既有实验跳过
python accuracy.py screen
# 若要从零重新训练，请复制整个实验目录并清空新副本 runs，保留此冻结记录。
```

服务器 `/ai/aiaiai/aie1903-next-20261013/lstm_accuracy_next`；Python 在父目录 `.venv/bin/python`。本轮没有新增测速，以精度为研究目标。

机制来源：[MQ-RNN](https://arxiv.org/abs/1711.11053)、[DeepAR](https://arxiv.org/abs/1704.04110)、[N-HiTS](https://arxiv.org/abs/2201.12886)、[StemGNN](https://arxiv.org/abs/2103.07719)。这里只借鉴公开标准机制；没有下载权重或外部训练数据，也不是这些论文的严格复现。
