# 普通 LSTM 训练变化能否迁移到融合方案？

纯模型上的提升不一定能改善已有融合。这里固定使用纯分支的 `paired_zero_step100`、`iid_zero_step100` 三种子均值，将“新纯模型减旧纯冠军”的差分有界加入本轮融合基准，并与单独整体标定作比较。

```text
p = g + alpha * clip(new_pure - old_pure, -0.5*g, 0.5*g) + calibration*g
```

18 次开发拟合后没有候选满足至少四指标改善等保留条件，冻结为空，不执行确认。最佳尝试也只有三项指标改善。完整系数、失败结果见 `runs/development.json`，独立复算见 `../innovation_round_20261020/sampling_bridge_20261020_audit.json`。

这项失败说明新 LSTM 与原融合已有成分可能重复，不能把纯分支收益直接加到融合收益上；本实验并未证明所有 LSTM 差分融合都无效。
