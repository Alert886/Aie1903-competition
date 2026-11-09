# Cell30 工作日流量分段训练

以已发布的 `stress_joint` 为对照。全量共享、按流量分段训练和概率分档都做了同窗比较。没有候选满足逐窗五项下降，官网测试仍使用[上版 1728 CSV](https://github.com/Alert886/Aie1903-competition/blob/b14e0d8a9943ae982462b0e66e64e43aa931bfec/competition/track_cell30/rounds/cell_stable_weekday_20261109/results/stress/cell30_STABLE_CELL_WEEKDAY_TEST_1728.csv)。周日开发集全程封闭，官网成绩待测。

## 对照方法

- 共享、硬分段和软分段三组使用相同的工作日残差样本、特征、模型配置和融合门槛。分段用预测时可见的上版流量，阈值为 30 万、100 万、300 万。硬分段每点只走一档，软分段在边界附近重叠加权。样本较少的档位向共享头收缩。该做法与历史 R55 的预测后分位数切换不同。
- 定向对照保留共享头处理低流量和边界，只在预测流量 100 万到 300 万之间比较共享头和软分段头。
- 概率分档用历史真值训练各档条件均值、分位数和四分类器。预测时按分档概率混合条件分布，产生五项指标各自的预测头。收缩版将学习到的分档概率和工作日分位数银行的经验概率各取一半。

每个窗口的专家只读取此前已结束的工作日窗口。融合系数在 861、1150 拟合并冻结后才复验 1439。1439 已用于历史分析和本轮早期方案诊断，因此属于历史复验。合并结果包含拟合窗。

## 1439 相对上版变化

| 方案 | MAE | RMSE | MAPE | ≥30 万 MAPE | ≥100 万 MAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 共享训练 | −0.0461% | −0.0543% | +0.2342% | +0.0145% | −0.1074% |
| 硬分段训练 | −0.0189% | −0.0059% | +0.2576% | +0.0316% | −0.1182% |
| 软分段训练 | −0.0373% | −0.0469% | +0.4056% | +0.0459% | −0.1576% |
| 定向软分段 | +0.1132% | −0.0189% | +0.1765% | +0.2500% | +0.1206% |
| 概率分档 | +0.0205% | +0.0177% | +0.1386% | +0.0429% | +0.0312% |
| 概率分档收缩版 | −0.0025% | +0.0203% | −0.0361% | −0.0178% | −0.0050% |

软分段在预测 100 万到 300 万的点上对 1439 的整体 RMSE 贡献约 −682，另外三个流量区间合计抵消约 234。单独以 20% 权重加软分段 RMSE 头时，1439 的 RMSE 下降 0.5080%，普通 MAPE 和 ≥30 万 MAPE 分别回升 2.9278%、1.7450%。定向软分段的三窗合并 RMSE 降幅为 0.0662%，≥30 万 MAPE 回升 0.0170%。概率分档收缩版的三窗合并五项均下降，但 1439 的 RMSE 回升约 193。

## 复算

使用项目的工作日物理数据和预测银行，沿用 Python 3.13、NumPy 2.4.1、Pandas 2.3.3、LightGBM 4.7.0、SciPy 1.18.1 和种子 1903。每次重新选型使用新的输出目录。记录中的 `fixed_rmse_head_at_20_pct` 是固定权重消融，`check_predicted_bands` 按上版预测的流量区间分解 MAE 和 RMSE 变化。

```powershell
py -3.13 experiment.py select --output local_initial
py -3.13 experiment.py evaluate --output local_initial
py -3.13 experiment.py focused-select --output local_focused
py -3.13 experiment.py evaluate --output local_focused
py -3.13 experiment.py conditional-select --output local_conditional
py -3.13 experiment.py evaluate --output local_conditional
```
