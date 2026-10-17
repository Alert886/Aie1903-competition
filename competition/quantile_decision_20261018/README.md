# Toto 原生分位数决策：DEV 未通过

本轮 12 组配方相对已发布融合方案仅有 2 或 3 项平均指标实际改善，未达到至少四项要求；6 个纯校准对照均未满足约束。冻结集合为空，未读取本轮 CONF、未生成新最终 CSV、未修改默认候选。

不同评价损失可能对应不同的最佳点预测，这是本实验的动机。[Gneiting: Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902) 讨论预测目标与评分函数的匹配。本实现是有限样本五指标约束拟合，没有解析 Bayes 最优保证，也不是贝叶斯方法复现。另一篇建议文献 [Quantiles as optimal point forecasts](https://www.sciencedirect.com/science/article/pii/S0169207010000063) 的出版社页面返回 403，未据未读取的正文作结论。

明确区分参考：original target 为 accuracy_seed_next/runs/objective_blend/equal_average；published 为 foundation_gate_20261018/runs/final/load1000000_all_exclude_M6。DEV 720/864/1008；CONF 576/1152/1439。所有历史窗口此前已反复曝光且重叠，本轮是在旧门控复验和纯增量迁移之后登记的探索，不是盲测。

固定输入仅为 Toto raw_joint_c576 的 q0.3、q0.5、q0.7。b 是 original target 预测，g=b/(b+1000000)。shared 对各分位使用 dτ=g*(qτ-b)；partitioned 分别用 d0.3=g*(1-g)*(q0.3-b)、d0.5=g*(q0.5-b)、d0.7=g²*(q0.7-b)。p=(1+cal)*b+Σwτ*dτ。未根据本轮 CONF 更换分位点或门控。

权重非负且和≤0.6，cal∈[-0.01,0.01]，保证预测≥0.39*b。正则为 0.01*((Σw)²+w0.3²+w0.7²+cal²)；两个旁侧分位权重为零时，与原中位数配方的正则精确相同，避免复制专家造成正则人为减小。初值采用已发布配方完整精度 [0,0.5434514105979565,0,0.003213100078256729]。

2 种结构 × 6 保护集合（五项全保护或五个四项子集）=12 拟合，另加 6 校准对照。目标为 original target 的五指标误差比值均值；逐 DEV 折每指标相对两参考均不可退步超过 2%；受保护均值相对 published 不可退步。浮点容差统一为比值 1e-8。筛选还必须相对两参考都至少四项实际改善、多数区间改善及整体下降。

| 配方 | 相对 target 平均下降% | 相对 published 平均下降% | published 实际改善项数 | 合格 |
|---|---:|---:|---:|---|
| shared_exclude_none | 1.146573444 | 0.038575980 | 3/5 | 否 |
| shared_exclude_MAE | 1.146573444 | 0.038575980 | 3/5 | 否 |
| shared_exclude_RMSE | 1.192957865 | 0.087610821 | 3/5 | 否 |
| shared_exclude_MAPE | 1.146573444 | 0.038575980 | 3/5 | 否 |
| shared_exclude_M3 | 1.146573444 | 0.038575980 | 3/5 | 否 |
| shared_exclude_M6 | 1.154680880 | 0.047710533 | 2/5 | 否 |
| partitioned_exclude_none | 1.144502143 | 0.036327440 | 3/5 | 否 |
| partitioned_exclude_MAE | 1.144502143 | 0.036327440 | 3/5 | 否 |
| partitioned_exclude_RMSE | 1.192957865 | 0.087610821 | 3/5 | 否 |
| partitioned_exclude_MAPE | 1.144502143 | 0.036327440 | 3/5 | 否 |
| partitioned_exclude_M3 | 1.144502143 | 0.036327440 | 3/5 | 否 |
| partitioned_exclude_M6 | 1.153513026 | 0.046432969 | 2/5 | 否 |

最佳平均 DEV 配方为 shared_exclude_RMSE（partitioned 同配方退化成相同预测）：相对 published 平均下降 0.087611%，但仅 MAE、MAPE、M3 三项改善，M6 恰好不变，RMSE 退步约 0.138077%。不能把不退步算成实际改善，也不能把边界上的数值误差算成第四项。

保护全部五项时，shared 配方对 MAE/MAPE/M3 的平均改善约 0.028469%/0.122883%/0.041529%，RMSE 和 M6 在零收益边界；同样只有三项。q0.3 的权重均接近零，部分配方使用少量 q0.7，但仍未消除冲突。纯校准对照返回不可行，状态和约束缺口原样保存，不作为可用方案。

先看 protocol.json、runs/development_summary.csv、runs/frozen.json 和 runs/independent_audit.json。验证已覆盖解析指标/正则梯度、规范五指标一致、仅中位数时预测和正则恢复已发布方案、非负下界、18 组 DEV 保存结果独立重算。预测特征无真值参数；前缀变动检查复用哈希绑定的 Toto 上游记录，没有新增 GPU 推理。

在 competition 目录运行 `python quantile_decision_20261018/finish_failure.py` 可重做 DEV 审计与报告。依赖版本在 environment.json；decision.py 复用只读 branch_transfer/branch.py 的通用评分函数，协议绑定该源码哈希。原实验已冻结，不能在原目录再次搜索或覆盖。没有确认候选，因此不提供误导性的正式 CSV。默认发布和比赛提交均未改变。
