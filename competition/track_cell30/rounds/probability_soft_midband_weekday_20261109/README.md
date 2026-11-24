# Cell30 概率分档收缩版与软分段中流量融合

本轮候选均未通过历史验收。交付测试 CSV 和 GitHub 同步以达标为前提，本轮实验保存在项目目录。

## 数据与选型

复现 [上一轮概率分档收缩版及软分段模型](https://github.com/Alert886/Aie1903-competition/tree/3278661db155661d12dc919d063ab49f7fab47d0/competition/track_cell30/rounds/flow_band_training_weekday_20261109) 的冻结系数、逐窗分数和代码身份。以概率分档收缩版为底座，仅修改该底座预测在 100 万到 300 万之间的点。两端渐变至零，区间外逐点保持一致。周日开发集全程封闭。所有专家仍由已结束的工作日窗口产生。

在 861、1150 优化最弱窗口的 RMSE，要求相对概率底座与已发布版的 RMSE 都下降，其他四项逐项不得回升。比较直接融合、按因果支持度分开升降方向的有界融合、逐 Cell 压力测试筛选，以及基于同钟点历史和工作日分位数的一致性门控。逐 Cell 压力测试包括整体流量 ±4%、22:00–01:00 流量下降 14% 及前后各 10 分钟的偏移。只用 861、1150 拟合权重及其优先顺序。1439 在每组冻结后复验，且已经参与历史诊断。

## 相对概率分档收缩底座的结果

| 方案与窗口 | MAE | RMSE | MAPE | ≥30 万 MAPE | ≥100 万 MAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 逐 Cell 有符号，861 | −0.5868% | −0.2684% | −0.4390% | −0.5937% | −0.7452% |
| 逐 Cell 有符号，1150 | −0.5785% | −0.3726% | −0.3151% | −0.4274% | −0.5992% |
| 逐 Cell 有符号，1439 | +0.1445% | +0.0204% | +0.2569% | +0.3374% | +0.3999% |
| 逐 Cell 有符号，三窗合并 | −0.3299% | −0.1758% | −0.1704% | −0.2285% | −0.2969% |
| 逐 Cell 非负，1439 | +0.1058% | +0.0047% | +0.1994% | +0.2619% | +0.3243% |
| 全局有符号，1439 | +0.1376% | +0.0104% | +0.2130% | +0.2797% | +0.4650% |

直接非负融合和两种逐点一致性门控均未在拟合窗找到满足约束的非零权重。逐 Cell 有符号版在 1439 相对已发布版的 RMSE 回升 0.0407%。三窗合并值包含两个拟合窗。官网目标来自 [Second Guarded 归档](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-second-guarded-official-20261108)，本轮历史成绩与官网成绩分开。

## 复算

沿用上一轮的工作日数据、模型银行、依赖和种子。每次选型使用新输出目录。门控方案在拟合阶段无合格权重，因此记录止于 `results/scenario/selection.json`。

```powershell
py -3.13 refine.py select --output local_global
py -3.13 refine.py evaluate --output local_global
py -3.13 refine.py local-select --output local_cells
py -3.13 refine.py evaluate --output local_cells
py -3.13 refine.py scenario-select --output local_scenarios
```
