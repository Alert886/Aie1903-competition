# Trial10：原生 TabPFN-TS，未通过

本轮补齐 F15 先前受环境阻塞的原生时间序列试验，区别于 Trial09 的池化表格残差 PFN。使用上游 tabpfn-time-series 1.4.0、本地公开 v2 权重、每 Cell 最近最多 576 条记录、默认时间特征、两个预先固定随机种子，未搜索参数。

两个 FIT 窗口 861/1150 的五个有界方向不能组成共同改善方向，冻结权重均为零；五项池化改善均为 **0%**，低于预登记的逐项 0.1% 门槛。三位独立审查员完成过拟合、数据失真及开发集泄漏检查，协议通过、性能拒绝。有效提升仍为 **0 次**，未读取 1439 评分或 legacy 评分，未生成正式 CSV、未提交官网。

原生时间上下文没有解决当前缺口。此结果只适用于本轮配置及已复用的工作日窗口，不代表所有 TabPFN 版本无效，也不能证明周六迁移效果。

## 复现与口径

1. 在项目原有 NumPy/pandas/SciPy 环境运行 `python prepare.py`，仅打包 weekday CSV 的前 571/860 行，未来字段只有时间戳。
2. Linux 环境运行 `python bootstrap.py`；使用 `checkpoint.json` 指定、与 Trial09 相同的公开 v2 权重，不下载默认 3.5。
3. `env/bin/python run_native.py --smoke`；检查通过后 `env/bin/python run_native.py`。实际预测调用均为 LOCAL，30 个 Cell 按原数值顺序恢复；未来 target 全为 NaN。
4. `python study.py select` 冻结，再 `python study.py evaluate`。评价入口也先检查 FIT，失败即停止，不打开诊断窗。

`trained/environment.json` 保留运行时原记录；其中 `packages` 枚举跨父环境的重复 distribution，会覆盖同名版本，**不是依赖锁文件**。实际导入 pandas 为 2.3.3；补充的 `resolved_environment.json` 给出模块路径、导入版本与所有重复候选。原记录及冻结源码均未修改。Torch 来自既有训练环境，未改动其依赖。

五项依次为 MAE、RMSE、MAPE、MAPE≥30万、MAPE≥100万。RMSE 头使用原生均值，MAE 头使用 q50，其余头为 21 个分位数的离散逆流量加权近似；不是连续分布下的精确 Bayes 解。新模块严格不读受保护周日；继承旧基座的历史数据边界不因此改变。weekday proxy 不是 Second Guarded 的逐窗重放，收益不能等同于官网收益。

证据见 `PLAN.json`、`selection.json`、`evaluation.json`、`reviews.json` 及输入/预测元数据。

上游：[原生 TS 流水线](https://github.com/PriorLabs/tabpfn-time-series/tree/v1.4.0)、[公开 v2 权重](https://huggingface.co/Prior-Labs/TabPFN-v2-reg/tree/02a44705ff7790b50cded404bc59adb94da456a1)。
