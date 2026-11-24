# Cell30 工作日预测头与逐日残差对照

四组新候选均未通过五项逐窗下降门槛。当前供官网测试的 CSV 仍是[上一版逐网格修正](https://github.com/Alert886/Aie1903-competition/tree/b14e0d8a9943ae982462b0e66e64e43aa931bfec/competition/track_cell30/rounds/cell_stable_weekday_20261109)。当前版本的官网成绩待测。

## 官网目标

| 已归档口径 | MAE | RMSE | MAPE | ≥30 万 MAPE | ≥100 万 MAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Second Guarded 同一份官网提交 | 419470.4158 | 863985.5115 | 33.3211 | 29.9891 | 25.5537 |
| 已核验归档逐项较优值 | 419470.4158 | 853683.0441 | 33.3211 | 29.9891 | 25.5262 |

第二行的 RMSE 来自 R65_weekend，≥100 万 MAPE 来自 ScoreCalibrated，其余三项来自 Second Guarded。这一行由多份官网提交组成。两套目标均来自 [Second Guarded 官网记录及可复现归档](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-second-guarded-official-20261108)。

## 实验与验收

周日开发集全程封闭。只使用已校验的工作日原始文件、工作日分位数银行及测试模板。官网记录用于建立目标。基线为已发布的 `stress_joint`，其选择、历史得分及 CSV 逐项复核。

工作日新预测头用每隔 6 小时的因果前缀训练，标签止于当前预测的起点之前。输入有同钟点分布、近期流量比例、周期与预测步长，分别训练 MAE、RMSE、普通 MAPE 和两档掩码专家。另试低流量与主流量分开的逐 Cell 路由、逐日残差和最弱指标约束。逐日残差以早期窗口此前可用的误差生成，使用同钟点邻近位置、阈值及收缩权重。所有候选只在早期 `[288,571)` 及 861、1150 拟合，并先保存选择，再评分 1439。1439 经过多轮历史复验，合并结果包含拟合窗。

下表为相对上版的误差变化，负值代表改善。

| 1439 方案 | MAE | RMSE | MAPE | ≥30 万 MAPE | ≥100 万 MAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全局日历融合 | −0.0214% | +0.1302% | −2.1829% | +0.1375% | −0.0386% |
| 分流量逐 Cell 融合 | +0.0238% | −0.0264% | +0.1414% | +0.1334% | +0.1088% |
| 逐日残差 | +0.0867% | +0.2054% | −1.8643% | +0.0747% | +0.1007% |
| 最弱指标约束 | +0.1250% | +0.2021% | −0.0278% | +0.1791% | −0.1068% |

全局日历融合的普通 MAPE 降幅在三窗合并达 2.4652%。分流量逐 Cell 融合的合并 RMSE 降 0.0821%，最弱指标约束的合并五项均下降。逐窗门槛淘汰了这四组候选。各组绝对指标和选型系数见 `results/`。

## 复算

依赖沿用上一版的 Python 3.13、LightGBM 4.7.0、NumPy 2.4.1、Pandas 2.3.3、SciPy 1.18.1 和种子 1903。在有工作日数据和分位数银行的项目目录运行。选择阶段使用新的输出目录。

```powershell
py -3.13 blend.py select --output local_global
py -3.13 blend.py evaluate --output local_global
py -3.13 blend.py local-select --output local_routes
py -3.13 blend.py evaluate --output local_routes
py -3.13 residual.py select --output local_residual
py -3.13 residual.py evaluate --output local_residual
py -3.13 residual.py floor-select --output local_floor
py -3.13 residual.py evaluate --output local_floor
```
