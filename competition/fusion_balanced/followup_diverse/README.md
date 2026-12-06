# 不同树目标的有限后续融合实验

这是首轮之后另行登记的 12 配置实验，检验不同树训练目标是否产生互补误差方向。首轮 24 配置及其冻结记录没有修改。本轮仍使用已反复曝光、相互重叠的历史窗口，不是独立盲测。

开发折双基准五项全胜：5/12；六折均对原强基准五项全胜：1 个；六折均对双基准五项全胜：0 个；对原基准每折至少四项改善的回退候选：1 个。

| 冻结候选 | 相对原强基准平均改善 | 相对上轮候选平均改善 | 原基准最差单项改善 | 原基准每折改善项数 |
|---|---:|---:|---:|---|
| log_quantile40_l15_n150_joint5 | 0.48403% | 0.40848% | -0.03785% | 576:3, 720:5, 864:5, 1008:5, 1152:4, 1439:5 |
| log_quantile40_l7_n150_joint5 | 0.40461% | 0.32889% | -0.05896% | 576:2, 720:5, 864:5, 1008:5, 1152:4, 1439:5 |
| linear_l1_l7_n150_joint5 | 0.37825% | 0.30265% | 0.00198% | 576:5, 720:5, 864:5, 1008:5, 1152:5, 1439:5 |

负的“最差单项改善”表示退步。平均值是五项相对误差比值的平均，不是官方综合分。是否合格看每折各指标，不能仅看总平均。完整表在 `runs/metric_gains.csv`。

## 固定实验设计

- 树目标：线性空间 L1、线性空间五指标平滑损失、对数空间 0.4 分位数；叶数 7/15；均取第 150 棵树预测。
- 融合结构：3 个负载档或 5 个平滑负载档；固定正则 0.03；同时加入原周期 LSTM 分支及平滑校准。
- DEV 起点为 720、864、1008。优化每折每指标相对两基准较小误差的最小改善幅度；没有读确认标签来拟合。
- 按开发最弱收益冻结最多 3 个不同树分支，再重训 DEV 精确核对缓存；之后独立训练 576、1152、1439、1728 起点，只执行一次确认。
- 树特征与标签严格由起点前已兑现的历史构造；原参数、权重和自定义损失来自原 `fusion_next/trees.py`。每次训练 300 棵树以保持原过程一致，保存/推理使用前 150 棵。
- 所有辅助预测偏离、混合权重与校准系数继续使用首轮界限。没有根据确认结果重新调权、缩放或选另一个叶数。

9 个 DEV 树重训与旧缓存最大差全部为 0；21 个树权重重载逐位一致；6 折融合重建及指标复算通过。累计树训练阶段 CPU 墙钟时间 120.16 秒，元融合拟合 5.31 秒，GPU 用量 0。这些时间不含外部模型历史预训练/已有缓存生成成本。

## 复现与读取

保持原目录结构。本目录位于 `fusion_balanced/followup_diverse`，读取同级旧工程和上级 `balanced.py`，版本在 `environment.json`，全部源码/数据/输入缓存哈希在 `protocol.json` 与 `manifest.json`。

```bash
# 已有结果的重载及汇总
python diverse_handoff.py
# 初次执行过程；register/freeze/confirm 拒绝覆盖已有结果
# python diverse_run.py register
# python diverse_run.py search
# python diverse_run.py freeze
# python cpu_runner.py train
# python cpu_runner.py confirm
```

Windows 下 LightGBM 原生 model_file 读取中文路径曾失败，独立 `cpu_runner.py` 用 Python UTF-8 读取相同文本后传入 model_str。仅修复 I/O；冻结的 `diverse_run.py`、选择和系数未改。记录在 `runs/windows_path_repair.json`。

`runs/frozen.json` 包含系数和排序依据；`runs/confirmation.json` 保存唯一一次确认；`runs/trees/<分支>/<起点>/model.txt` 为树权重。`runs/development/`、`runs/confirmation/` 和 `runs/final_predictions/` 提供所有冻结预测。正式起点 npy 是研究输出，其合格状态必须依据上表，不自动提交比赛。

接口：`diverse_run.predict(recipe, origin)`，其中 recipe 来自 frozen.json 的 selected。预测只重用已冻结缓存和权重结果，不触发模型重训。
算法目标和权重实现依据现有可复现代码；[LightGBM 官方参数文档](https://lightgbm.readthedocs.io/en/stable/Parameters.html)解释 regression_l1 与 quantile 目标。未宣称发明新树算法。

## 固定配方的种子敏感性

确认后仅替换已存在的周期 LSTM 种子，树与系数不变，未据此重新选择种子或配方。seed42 仍是原冻结候选。

| LSTM 种子 | 六折平均改善：原强基准 | 最弱单项改善 | 每折五项 | 每折至少四项 |
|---|---:|---:|---|---|
| 42 | 0.378248% | 0.001983% | True | True |
| 1903 | 0.370826% | -0.003490% | False | True |
| 2026 | 0.358437% | -0.007954% | False | True |
| equal_average_diagnostic_only | 0.370009% | -0.002550% | False | True |

五项全胜的最小余量很小，其他种子存在轻微单项退步，因此不能把 seed42 的结果描述为多种子稳定五项全胜。此表是敏感性审计，不是新一轮选择。
