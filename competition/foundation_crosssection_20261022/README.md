# 全网总量方向的诊断：未进入模型实验

这里只做三开发起点720、864、1008的结构诊断，未拟合系数、未运行GPU、未读取新CONF。当前参照是 `foundation_subspace_20261020/runs/final/matched_mean_exclude_M6`。

为了检验共同总量偏差是否值得修正，诊断使用了**不可部署的未来真实全网总量**，分别按当前预测份额或训练前缀季节创新平方均值分摊总量差；每小区方向夹在±0.5g，观察预先固定的0.01及1两个强度。这不是候选模型、收益预估或所有损失下的严格上界。

1%小步时，历史季节创新分配仅MAE/RMSE/M6改善，MAPE退0.186446%、M3退0.040773%，整体均值反退0.007084%。按预测份额分配也仅3项改善。没有据此继续扫强度或训练总量专家，改为单独登记 `foundation_composition_20261022` 的份额预测假设。

依据是[层次预测协调原研究](https://collaborate.robjhyndman.com/publications/mint/)及[作者教材](https://otexts.com/fpp3/reconciliation.html)关于不同聚合层信息的讨论；本诊断不是MinT实现，也没有误差协方差最优性的保证。

首次前缀替换检查因C/F数组内存布局导致浮点归约末位变化而失败。原 `diagnose.py`、`diagnostic_protocol.json`保留；正式 `diagnose_fixed.py`固定连续内存前缀，唯一修订见 `diagnostic_layout_revision.json`，未改变分配公式或观察强度。修订后未来替换与截断严格一致，结果为 `diagnostics_development.json`。原失败不是未来数据泄漏。
