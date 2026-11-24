# Trial12：独立总量预测＋代理协方差 GLS，未通过

F33 旧实验只做真实未来总量的 oracle 诊断，或固定总量下的份额预测。本轮首次在已核对记录范围内实际预测同一批 30 Cell 的总量，再用前缀回测误差协方差分配总量差。这里的总量是这 30 列的数学求和，没有假设 Cell 与独立测量的 Grid 流量严格相等。

固定 Chronos-2 公开检查点，工作日前缀 571/860 点；每个起点额外在 `n−289` 处做一次回测，只使用主起点前已可见的 289 点估计误差。总量与各 Cell 独立预测。使用 q50 与裁零、排序后的原生 21 分位数 midpoint-mass 均值近似，不能称为原生精确期望。

主方法采用 50% 样本协方差＋50% 对角收缩，另有固定对角协方差对照；两者各只拟合一次同样的五个有界系数。**主方法、对照权重均为零，五项 FIT 池化收益均为 0%，主方法也未超过对照 0.01 个百分点。** 预登记的逐项 0.1% 门槛失败，在 1439 前停止。三角色独立审查通过协议、拒绝性能；有效提升仍为 0，没有正式 CSV 或官网提交。

## GLS 适用范围

节点顺序为 `[总量,30个Cell]`，`A=[1,−1,…,−1]`，未限幅投影为 `f−WAᵀ(AWAᵀ)⁻¹Af`。调整后的顶节点等于调整后底层之和，**不是**强制底层和等于原始总量预测。W 来自 Chronos 底层误差，而应用时底层是 weekday proxy，因而是代理协方差 GLS，不能声称 Second Guarded 的 MinT 最优或无偏保证。后续 ±18% 方向裁剪和风险门控也不保持严格总量一致性。

`gls_unclipped.npz` 保存 8 套主/对照、median/mean、两个起点的投影前后节点及 W。最初运行只保存了模型原始输出，遗漏 PLAN 承诺的未裁剪向量；冻结后由独立 `diagnose_gls.py` 补齐，无选型用途，未改变冻结源码或选择。独立重建最大一致性残差 3.074e−8 流量单位，存储缺口已关闭。

## 复现

1. `python prepare.py` 仅打包工作日当前前缀。
2. Linux `python bootstrap.py` 准备独立环境与公开固定权重；本次网络修复见 `ENVIRONMENT_NOTES.md`。权重不进入 Git。
3. `env/bin/python run_aggregate.py` 完成四次成功预测。原始 quantiles、裁零排序后的 support、point、时刻均保留。861/1150 主预测分别有 1316/774 个负值投影、58/17 处分位重排；没有隐藏这些转换。
4. 分析环境 `python study.py select` 后 `python study.py evaluate`。新增控制门槛与原验收门槛均在加载 1439/legacy 前检查。
5. 可选 `python diagnose_gls.py` 补未裁剪诊断。已有输出拒绝覆盖。

实际运行共 **4 次成功调用＋1 次未评分的 schema 失败调用**。版本与哈希见运行元数据、checkpoint、selection；三个独立审查结论见 `reviews.json`。新模块未读受保护周日；旧基座继承的 Sunday 例外不变。weekday proxy 不是 Second Guarded 的精确逐窗重放，官网目标仍为同一文件五项各改善 5%。

来源：[MinT 原论文](https://collaborate.robjhyndman.com/publications/mint/)、[Chronos-2 固定版本](https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c)。
