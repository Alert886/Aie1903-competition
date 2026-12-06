# Toto 季节差分实验

这是独立的新实验目录，沿用固定版本的 Toto-2.0-1B 权重，将输入目标改成较前一天的变化量。未经开发筛选及固定历史检验的结果不会替换当前稳定候选。

已完成84个拟合及6个校准控制，原严格保护线下无合格收敛候选，冻结为空。18份原生预测、90组融合结果已独立重算通过。本目录不生成后续区间预测。

有一个有限系数提案实际改善四项，但未达到本实验每个保护项0.01%的额外条件，且优化器未正常收敛。按用户实际四项要求，另立 `difference_actual_four_20261018` 做固定提案检验；不改写本目录的失败结果，也不声称优化收敛。完整诊断在 `delivery_summary.json`。

## 机制与对照

对每个可见历史点计算 `d[t] = y[t] - y[t-288]`，另比较对数比率和按前缀均值缩放的 asinh 差分。Toto 预测未来变化量，再加回可见的前一天流量。第 289 步的基值必须使用预测第 1 步，不读取预测起点的真实值。全部变换只读取起点前数据。

六个模型专家是三种变换乘两种历史长度（288、576）。只使用固定中位数，第 289 步是递推点预测，不能解释为准确的和分布中位数。第七个专家是零变化的季节朴素预测；如果它胜出，只能归因于季节基线。

每个专家分别尝试替换原有 Toto 分量、独立加入稳定融合两种方式，并比较六种受保护指标集合，共 84 个拟合及 6 个校准对照。详细边界和权重范围在 `protocol.json`，运行代码与输入哈希在 `source_registration.json`。

## 复现顺序

从 `competition` 目录运行：

```bash
# 纯 CPU 正确性检查（开发前已登记的原报告应保留）
python foundation_difference_20261018/cpu_checks.py
# 使用固定 toto-2==2.0.0 环境及已有 foundation_toto_20261018/checkpoint
python foundation_difference_20261018/runtime.py dev
python foundation_difference_20261018/fit.py verify
python foundation_difference_20261018/fit.py search
python foundation_difference_20261018/fit.py freeze
# 仅当 runs/frozen.json selected 非空时继续：
python foundation_difference_20261018/runtime.py confirmation
python foundation_difference_20261018/fit.py confirm
# 独立重算与还原检查
python foundation_difference_20261018/audit_difference.py
```

已有完整结果时先运行审计命令；重新执行训练/推理应使用独立副本，避免覆盖已登记实验。CPU 检查报告属于哈希登记文件，复现应比对原报告。

所有六个历史区间已反复使用且互有重叠，这些结果属于探索性历史回测，不是独立盲测。使用标准差分方法不代表提出了新算法。不开启自动比赛提交。

参考：[季节差分教材](https://otexts.com/fpp3/arima.html#seasonal-differencing)、[Toto 官方预测接口](https://github.com/DataDog/toto/blob/main/toto2/README.md)。
