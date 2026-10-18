# 时间聚合、分布修正与LSTM空间正则 · 2026-10-18

联合候选通过四项及以上改善门槛，保留为新版本：`distribution_balanced_exclude_none`。 当前保留方案相对固定目标平均误差下降 **0.922898%**；直接对齐最早Chronos/TimesFM/时刻修正方案，下降 **3.642409%**。这些是六个已曝光历史区间的探索回测，不能代表官方隐藏测试或班级名次。

## 本轮做了什么

1. 诊断开发区间中15/30/60分钟块均值误差占比；约半小时74%的平方误差可由块均值偏差解释。未来真值辅助的oracle仅用于诊断，未成为训练输入、候选或收益承诺。
2. 已有固定Toto1B权重直接预测聚合历史，6种粗尺度/变换加严格原频率fullprefix对照，21份开发预测；另与旧raw576对照做54次有限融合拟合，原分支没有合格候选。
3. 六种过去经验分布/IQR幅度修正做42次单方向拟合，没有至少四项改善的合格方案。
4. 在未阅读新Toto成绩前另登记54次联合拟合，比较均值目标与最弱受保护指标目标；冻结两组五项改善配方后，才评估其余三个历史区间。
5. 纯LSTM独立完成45次随机初始化训练、90个100/600步检查点：rank8空间正交惩罚、同强度各向同性与零正则控制，固定三种子。没有外部权重或外部预测进入纯模型训练/筛选。

## 两个冻结融合候选

表中收益均相对进入本轮时的稳定版；正数表示误差减少。是否保留还同时检查固定目标基准。

| 候选 | 开发平均改善 | 六区间平均改善 | 平均指标改善数 | 改善区间 | 单折单项最大退步 | 决定 |
|---|---:|---:|---:|---:|---:|---|
| distribution_balanced_exclude_none | 0.040928% | 0.052923% | 5/5 | 5/6 | 0.116374% | 保留 |
| joint_balanced_exclude_RMSE | 0.039157% | 0.031607% | 4/5 | 4/6 | 0.128109% | 保留 |

开发结果与六区间结果的差异必须如实保留，不能看完其余区间后修改权重或挑选个别小区。冻结记录为`global_frozen.json`，所有原生预测、系数和失败结果都保存。

## 纯LSTM结果

四个可选三种子候选中，开发平均最佳为`orthogonal_0p3_step100_three_seed_mean`，相对当前最佳纯方案平均改善 **-0.653971%**，改善1/5项、1/3区间。相对同训练步数零正则控制改善0.040728%，相对同强度各向同性控制改善0.270874%。负数表示更差；不能用胜过较弱控制替代胜过当前最佳方案。

纯分支保留候选：[]。详细训练与对照见`../lstm_lowrank_20261018/README.md`。

## 为什么多模型并不自动提升

Toto的半小时方向在零融合权重附近有四项较好的局部梯度，但会损害MAPE，单独加入时总体无收益。历史分布映射可能补偿这种幅度偏差，因而值得联合验证；它也可能放大不可预测噪声。更大历史解释率、更多模型和更高显存占用都不是准确率提升的证据。

## 队友先看与复现

当前首选CSV为`runs/joint_final/distribution_balanced_exclude_none/candidate_official.csv`，SHA256为`b818460a6657a980ff718934998639e5df9f7d1b388c51813be9da7bf2365a1c`。四项改善的聚合Toto版本保留为备选，未设为默认。

首选只在上一稳定预测上新增CPU分布幅度修正，不需要新增GPU模型推理。七个登记起点均可逐位重建，正式CSV字节完全相同。20次预热后重放中位数约0.0564秒；这包含读取本轮CSV/缓存，**不包含旧稳定方案生成成本及首次哈希核验**，详见`replay_verification.json`。

下载默认latest资源及官方数据后，在仓库根目录运行：

```powershell
python scripts/download_competition_data.py
python scripts/download_artifacts.py
python competition/temporal_round_20261018/predict_frozen.py --origin 1728 --output reproduced_latest.csv
```

轻量重放需要NumPy、pandas与SciPy，不需要PyTorch。入口重算冻结公式而非复制CSV，仅支持登记的七个起点。

- 先看本文件和`round_summary.json`，再运行`output/jupyter-notebook/temporal-round-analysis.ipynb`理解误差分解、对照、四项门槛和最终决定。
- `joint.py`保存预登记的54次有限开发搜索；`confirm_joint.py`重建已冻结预测；`audit_final.py`核对CSV、指标、来源和保留规则。
- `../foundation_temporal_20261018/`是Toto原生输入/推理与失败记录，`../distribution_shape_20261018/`是CPU幅度修正，`../lstm_lowrank_20261018/`是纯训练路线。
- 结果写入命令默认拒绝覆盖旧证据。在独立副本运行，并按仓库的`download_artifacts.py`恢复研究所需历史缓存；默认latest仍只用于当前保留预测。GPU训练依赖与版本见各分支记录。

```powershell
python temporal_round_20261018/audit_final.py --check
```

上述`--check`命令只读重算并与`joint_final_audit.json`核对，可反复执行。Notebook也不修改冻结记录。首次审核写入和完整训练命令应在独立实验副本中运行。

没有自动比赛提交。GitHub更新通过独立发布回执核验；本地计算总结不等同于已发布完成。
