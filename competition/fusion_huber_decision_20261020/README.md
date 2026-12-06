# 分位区间自适应 Huber 决策：未改善，空冻结

24 次预登记 CPU 拟合全部结束；主方案、两个匹配机制对照和纯校准都选择零修正。本轮没有升级，未读取或评分新 CONF，未生成最终 CSV，也未使用 GPU。原推荐 `foundation_subspace_20261020/runs/final/matched_mean_exclude_M6` 保持不变。

## 机制与匹配对照

固定同一 Toto 权重、同一上下文、同一随机分组和三个种子，仅改变已保留分组增量的点决策。Huber 中心把小偏差按平方损失处理，大偏差按绝对损失处理，兼顾均值的分布信息与中位数的稳健性。这个思想来自 [Taggart 的点预测研究](https://arxiv.org/abs/2108.12426)，其评分实现可参见 [SciPy 官方 Huber](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.huber.html) 和 [nci/scores](https://github.com/nci/scores/blob/develop/src/scores/continuous/consistent_impl.py)。本实验是独立任务适配，不是论文完整复现或五指标解析最优解。

9 个原生分位数先非负投影、排序，在 q.1–q.9 间线性插值为 81 个固定概率点，以梯形权重表示中央 80% 分布。没有外推尾部。主方向的 Huber 截断尺度为 max(0.5×IQR,1 流量单位)；所有变量均来自已缓存预测，不读取未来真值。

- 主方向 `local_iqr_huber`：每个小区/预测步使用自身分位区间尺度。
- 机制控制 `constant_relative_huber`：用该起点四份预测的共同相对 IQR，移除局部尺度适配。
- 机制控制 `central_mean`：相同中央分布的积分均值，不声称完整预测分布的真实均值。
- 六个纯校准控制：相同优化器、目标、保护集合与校准正则。

三个方向各配六个保护集合，另加六个纯校准，共 24 个拟合。只有主方向预先允许入选，机制控制用于解释，不能看到结果后提升为主方案。

## 精确替换与数据边界

B 为上版 loadshape 基准，g 为最新 matched 基准。先分别计算原中位数与新中心的分组差分，并分别按原配方限幅，再相减：

```text
old = clip(B/(B+1e6) × (mean(median_seed) - median_joint), ±0.5B)
new = clip(B/(B+1e6) × (mean(center_seed) - center_joint), ±0.5B)
d = clip(0.6 × (new-old), ±0.5g)
p = g + alpha×d + calibration×g
```

alpha∈[0,1]，calibration∈[-0.005,0.005]。最终安全限幅不活动时，alpha=1、calibration=0 仅替换原增量的点决策；否则按预登记安全限幅限制替换。所有 289 步使用同一规则。没有近邻 PIT、随机种子重选、跨种子不确定性权重或时间投影。

开发起点720、864、1008；确认起点576、1152、1439，本轮未进入确认。所有历史窗口此前已反复曝光、相互重叠，因此属于探索回测，不能称独立盲测。

## 失败原因

下表为零修正处各指标误差比值对 alpha 的导数；负数表示局部改善，不能当作最终提升百分比。

| 方向 | MAE | RMSE | MAPE | M3 | M6 |
|---|---:|---:|---:|---:|---:|
| local_iqr_huber | +0.00065769 | +0.00138537 | -0.00020755 | +0.00016461 | +0.00026262 |
| constant_relative_huber | +0.00039353 | +0.00085575 | -0.00022979 | -0.00005836 | +0.00009513 |
| central_mean | +0.00091785 | +0.00201327 | -0.00005173 | +0.00013933 | +0.00030557 |

主方向只对 MAPE 有改善方向，其余四项变差。三个方向、六个保护集合的解析梯度可行方向检查均找不到严格的平均误差下降方向；与实际 24 次拟合全零的结果一致。这里没有把“未退步”算成改善，也没有扩大参数搜索或借确认结果调整配方。

## 验证与运行

- 合成对称/平坦分位数、平移/尺度等变、SciPy 独立 Huber 目标最优性通过。
- 上游 DEV 输入的未来1e12替换和前缀截断逐位一致。
- 原 matched 基准完整重放逐位一致，精确分量替换与非负边界通过。
- 24 行、72 份保存预测和双参考指标独立复算最大差为0；中央积分均值、截断梯度及所有方向重建通过。

在 `competition` 目录（本目录上级）运行只读 DEV 审计时，请将报告输出放独立副本；入口拒绝覆盖原结果：

```text
python fusion_huber_decision_20261020/audit.py
```

从空输出的独立副本完整重建顺序为 `register.py`，`fit.py make_experts`，`fit_fixed.py verify`，`fit_fixed.py search`，`audit.py`，`diagnose.py`。需要 NumPy/SciPy/pandas、竞赛数据与 `protocol.json` 绑定的历史缓存；版本记录见 `environment_cpu.json`。

`fit.py` 的原冻结字节保留。正式评分前发现诊断控制缺失 `eligible_for_freeze` 字段的潜在报告异常，于新 `fit_fixed.py` 改为带默认 False 的读取，未改任何拟合、目标、网格或选择规则；技术修订 SHA 见 `analysis_source_registration.json`。第一份注册脚本的重复关键字在任何协议生成/评分之前修复；没有覆盖已登记协议。

优先查看 `protocol.json`、`runs/development.json`、`runs/frozen.json`、`runs/independent_audit.json` 与 `runs/diagnostics_development.json`。旧冻结目录没有修改，比赛没有自动提交。
