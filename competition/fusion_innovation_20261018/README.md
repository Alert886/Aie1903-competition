# 2026-10-18：粗尺度独立预测与条件分布实验

本轮唯一基准为 `accuracy_seed_next/runs/objective_blend/equal_average`。没有覆盖旧方案、上传 GitHub 或提交比赛。
仅使用开发起点720/864/1008进行筛选；这些历史区间早已多次曝光且重叠，不是盲测。

## 结果

|路线|CPU模型|整合拟合|保留候选|
|---|---:|---:|---|
|独立粗尺度Ridge|36|26|无|
|残差条件分布森林|12|18|无|

每项整合使用新专家强度和匹配全局校准两个参数；比较平均目标和最弱指标目标。筛选优先五项均值改善，其次四项，并要求多数开发区间改善、整体改善、单项退步≤2%。

- 粗尺度最高DEV平均变化：+0.040282%，2/5项均值改善，3/3区间平均改善。
- 条件分布最高DEV平均变化：+0.040449%，2/5项均值改善，3/3区间平均改善。

**两条路线均未通过保留条件，1%目标未达到，继续保留当前方案。** 新专家权重收缩到零；微小收益来自匹配校准，并非新算法贡献。因此停止于DEV，不读取CONF、不训练最终起点、不生成冒充升级的新CSV。

## 机制与数据边界

- 粗尺度：独立学习每小区未来30分钟/1小时/2小时块的算术或几何水平，再保留当前5分钟形状。块边界锚定预测起点，包括1439；前288步整块处理，第289步保持当前值。每个输出头只使用块末点严格早于该折起点的标签。
- 条件分布：LightGBM随机森林分叶后估计过去C/T残差的分布，258个固定区间保留尾部及一、二阶矩。对照为同分布中位数，新输出最小化五指标的预测风险近似。M3/M6事件和事件概率来自预测分布中的可能值，绝不来自未来实际标签。
- 所有监督特征均在其历史预测起点重建；重复标签按绝对时刻倒数加权。风险归一化常数来自训练期。新预训练模型不能直接替换该分布锚点，必须另行登记匹配的历史预测。
- 完美小时总量的10.85%方向诊断使用了未来DEV真值，只说明结构空间，**不是模型成绩、预期收益或已实现提升**。完美全网总量直接按比例上调仍会损害MAPE，因此没有强制网络总量一致。

## 如何复现

从 `数据竞赛` 执行，使用现有numpy/scipy/pandas/lightgbm环境，不需要GPU。

```bash
python fusion_innovation_20261018/coarse_audit.py
python fusion_innovation_20261018/distribution_audit.py
```

依赖版本和来源哈希在 coarse_environment.json、conditional/environment.json 和各协议中。需保留原训练/测试模板、C/T参考预测与最新当前候选。
创建新实验时使用新目录，按 register→verify→search→freeze 顺序执行 coarse_run.py 或 distribution_run.py；已冻结目录禁止重跑搜索或覆盖协议。训练中断后search可读取已完成检查点恢复，最终选择仍以原冻结文件为准。

## 交付文件

- `research_plan.json`：文献来源、排除的重复方向与提出的两个方案。
- `diagnostic_protocol.json`、`diagnostics_development.json`：仅DEV结构诊断，oracle明确隔离。
- `coarse_protocol.json`、`runs/screen.json`、`runs/frozen.json`：12粗专家及匹配控制的全部结果。
- `conditional/protocol.json`、`conditional/runs/screen.json`、`conditional/runs/frozen.json`：4森林×2决策及控制。
- `runs/coarse_independent_audit.json`、`conditional/runs/independent_audit.json`：梯度、标签边界、权重重载与指标复算。
- `delivery_summary.json`：实际单专家误差、分布事件频率/方差诊断、最终失败结论。
- `manifest.json`：逐文件SHA256；`.!!!*`和`__pycache__`不读取内容、不纳入交付。
- `revisions/`与`conditional/revisions/`：训练筛选前的连续内存浮点修复、首次专家评估前的Windows中文路径保存修复，均未改变算法矩阵或选型。

模型叶统计文件较大；GitHub如不纳入这些可重训权重，必须同时保留协议、源码、运行记录、预测与哈希，并明确下载后需重建权重才能执行完整重载审计。

方法依据：[HierarchicalForecast官方代码](https://github.com/Nixtla/hierarchicalforecast)、[QRF原论文](https://www.jmlr.org/beta/papers/v7/meinshausen06a.html)、[quantile-forest官方实现](https://github.com/zillow/quantile-forest)、[延迟标签TTA审计预印本](https://arxiv.org/abs/2610.12232)。本实现为独立简化实验，不声称完整复现论文。
