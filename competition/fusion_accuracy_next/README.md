# 新残差专家：历史动态、低秩信息与尺度损失

本轮以 `log_quantile40_l15_n150_joint5` 为当前参考；同时对比更早的强原参考。旧默认候选和旧冻结文件全部保留。当前目录是新的有限实验，不自动上传 GitHub 或提交比赛。

## 为什么重新训练专家

旧树已覆盖 19/35 特征、L1/五指标/对数分位数损失与小树容量；旧融合主要改变它们的组合。本轮训练包含新特征的新树，检验可见历史中的共同误差是否提供互补信息。

1. **动态残差：**最近 1、3、12、24 小时已观测到的预测误差，分别计算小区与全网偏差、波动；加入固定步长衰减和历史同钟点残差。
2. **低秩共同变化：**仅在历史矩阵拟合秩 2/8 的协方差投影，输出逐小区重构量；不直接使用会随符号、排序变化的 PCA 分量坐标，不假设小区有地理邻接关系。
3. **不同预测目标：**对数残差 0.35 分位数、几何尺度归一化 L1，以及平滑五指标目标。更大的树配更强正则，而非单纯增加参数。

方法依据为 [动态回归交通预测论文](https://arxiv.org/abs/2301.06650)、[低秩预测作者页面](https://stanford.edu/~boyd/papers/low_rank_forecasting.html) 及其 [官方代码](https://github.com/cvxgrp/low_rank_forecasting_code)。这里借鉴误差结构和低秩思想，**不声称复现论文算法**。树参数与损失依据 [LightGBM 官方文档](https://lightgbm.readthedocs.io/en/latest/Parameters.html)。不需要安装额外框架或新预训练权重。

## 冻结协议

`protocol.json` 预登记 36 个配置：3 组特征 × 3 个目标 × 2 组容量 × 2 个树数检查点。每组容量实际训练 400 树，保存 120/400 树预测。控制组保留旧 35 特征，用于区分收益是否来自新特征。固定 10 参数有界门控分别拟合每个专家，未额外搜索门控结构。

DEV 为 720/864/1008，CONF 为 576/1152/1439。每折训练独立；标签绝对时间小于该折起点。每条训练样本在其自己的历史预测起点重建特征，不能用整折历史统计替代。使用缓存中已可观测的重叠预测对，按同一绝对标签的重复次数倒数加权，防止重复时段被无意放大。

只在 DEV 拟合和选择最多两个候选，然后一次 CONF。优先五项六折平均改善，其次四项；同时看多数区间和单项 2% 退步上限。这些历史窗口重叠且过去多次曝光，**不是独立盲测**，隐藏测试集的泛化结论仍未知。

## 运行

在已有 Python 环境执行（需 numpy/scipy/pandas/torch/lightgbm）：

```powershell
python accuracy_run.py verify
python accuracy_run.py search
python accuracy_run.py freeze
python accuracy_run.py confirm
```

`search` 通过模型完成标记和每个配置结果恢复；不重复已完成训练。`freeze` 和 `confirm` 禁止覆盖。现有 `protocol.json` 不要重新登记；仅在全新目录才能执行 `register`。

`runs/correctness.json` 记录前缀扰动与第 289 步检查；`environment.json` 记录依赖。模型、预测、数据、源码均记录 SHA-256。登记后、训练前发现的数组内存布局浮点差异已用连续数组统一；旧源码/协议在 `source_snapshots/`，说明在协议 `implementation_amendments`。

完整机器可读结果在 `runs/screen.json`、`runs/frozen.json`、`runs/confirmation.json` 和 `runs/handoff.json`；结论与逐折比较见 [RESULTS.md](RESULTS.md)。没有根据 CONF 重新训练超参数或修改门控系数。

本轮已完成 90 个 CPU 树模型（含搜索、确认、全量和固定三种子），42 次保存权重逐位重载，9 组前缀与第 289 步检查。正式候选 CSV 在 `runs/final_predictions/`；输出均为 289 行、时间戳加 217 个小区，列序、时间戳、有限非负和 CSV 重读均经过检查。

```powershell
# 从保存权重重建当前辅助树/cycle和新树，导出原冻结seed42候选
python accuracy_audit.py predict --name lowrank_scale_l1_large_n120 --seed 42 --out my_candidate.csv
# 固定门控、只替换新树种子的等权敏感性备选
python accuracy_audit.py predict --name lowrank_scale_l1_large_n120 --seed mean --out my_mean_candidate.csv
```

另一个冻结配方名为 `dynamic_scale_l1_medium_n400`。这些是研究候选，不代表自动接受为默认方案；请根据 RESULTS.md 的五项/四项条件判断。强原参考的基础模型预测仍使用校验缓存，重载入口不是重新在线调用 Chronos/TimesFM 的完整流程。
