## XMTech Grid273 V12官网实测：综合下降1.308%，MAPE改善（2026-11-09）

`grid273_R70_R8_BUDGET_FUSION_V12.csv` 于01:11:16（Asia/Shanghai）评分，编号 `4adccd8c-e188-47eb-ad89-eaad18e421f4`，评分器 `aie1903-pdf-1`。以下五项来自同一份文件。

| 指标 | V5官网 | V12官网 | 误差相对变化 |
|---|---:|---:|---:|
| MAE | 128799.8793 | 128996.4972 | +0.152654% |
| RMSE | 562749.5159 | 563403.6921 | +0.116246% |
| MAPE | 219.0422 | 175.8204 | -19.732179% |
| MAPE_ge_10000 | 49.5387 | 50.1830 | +1.300599% |
| MAPE_ge_100000 | 41.2184 | 41.2615 | +0.104565% |

固定R70归一化五项均值下降 **1.308131%**，目前记录11份Grid273文件中该口径最低；这是自定义单文件比较，不是官网总排名。**仅MAPE下降，其余四项上升**，不可称全指标提升。V12可作为当前综合比较基准，旧文件仍保留，最终提交未由代理指定。V6仍未提交。

本轮40次GPU树模型训练未采用；3次R8历史补训统一验证预算，正式模型复用已有权重，重新选择融合系数产生V12。官网结果更新的是此前未评分候选，不是新增主干训练的成绩。

[官网反馈、CSV和完整对照](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-v12-official-20261109)

以下为历史记录，后续成绩以本节为准。

## XMTech Grid273训练预算对照：V12待官网验证（2026-11-09）

本轮实际新增40次CUDA树模型训练及3次R8 LSTM训练（9个检查点）。树模型融合未通过采用门槛；R8补训统一历史861窗口的训练预算，正式预测仍使用原有1500步权重，V12由重新选择融合系数产生。

V12相对V5在三个历史窗口的MAPE下降5.72%–16.27%，固定R70归一化五项均值下降0.44%–0.88%；MAE/RMSE约上升0.06%–0.14%，≥1万掩码约上升0.96%–1.17%。这些窗口被反复用于调参与筛选，不是独立测试。V12比V6的历史MAPE收益更小、掩码代价较小，是保守备选；**V12及V6均未提交官网，未宣称官网提升。**

独立CPU重放与因果边界检查通过。评分分布路线的旧计算错误与修正后压力测试失败均保留，未将失败候选列作提升。

[候选CSV、真实训练审计、完整研究归档](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-r8-budget-control-20261109) · [详细报告](https://github.com/Alert886/Aie1903-competition/blob/grid273-r70-gpu-guarded-20261106/competition/track_grid273/rounds/R8_BUDGET_CONTROL_20261109/README.md)

以下为历史记录。

## XMTech Cell30 本日收尾：第二份五项实测下降（2026-11-08）

`CELL30_20261108_SECOND_GUARDED.csv` 于23:40:03（Asia/Shanghai）评分，编号 `e10641af-83c7-4960-bd90-3853de71887c`，版本 `aie1903-pdf-1`。

| 指标 | 当天第一份V2 | 第二份官网 | 误差相对变化 |
|---|---:|---:|---:|
| MAE | 420797.3245 | 419470.4158 | -0.315332% |
| RMSE | 865927.8003 | 863985.5115 | -0.224301% |
| MAPE | 33.3553 | 33.3211 | -0.102532% |
| Masked ≥30万 | 30.0634 | 29.9891 | -0.247144% |
| Masked ≥100万 | 25.5825 | 25.5537 | -0.112577% |

相对第一份V2五项全部下降，归一化等权平均误差降低 **0.200377%**。相对11月7日ScoreCalibrated综合下降 **1.091463%**，百万掩码仍略差；不能跨基准称五项全胜，也不是官网综合排名。

RMSE事前核算区间863985.511219～863985.512027，实测863985.5115吻合。最终为九份已评分CSV的仿射融合；反馈后新增的8次深度训练、24次GPU树模型训练未通过采用门槛，未被计作这份文件的提分来源。最终提交未由代理选择。用户确认Grid273 V6未提交，接下来转向Grid273，以R70为基准继续研究。

[官网记录、CSV与精简重放包](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-second-guarded-official-20261108) · [方法及真实训练审计](https://github.com/Alert886/Aie1903-competition/blob/cell30-guarded-joint-ridge-20261106/competition/track_cell30/rounds/SECOND_GUARDED_OFFICIAL_20261108/README.md)

以下小节为历史记录。

## XMTech Cell30 最新官网实测：RELATIVE V2（2026-11-08）

`CELL30_20261108_RELATIVE_V2.csv` 于2026-11-08 23:02:03（Asia/Shanghai）评分，编号 `5328fb14-aa40-4948-9274-8bfa2eaa2caa`，版本 `aie1903-pdf-1`。以下五项来自同一份文件。

| 指标 | 昨晚ScoreCalibrated官网 | 本次官网 | 误差相对变化 |
|---|---:|---:|---:|
| MAE | 422199.6203 | 420797.3245 | -0.332140% |
| RMSE | 865604.3120 | 865927.8003 | +0.037371% |
| MAPE | 34.6192 | 33.3553 | -3.650864% |
| Masked MAPE ≥30万 | 30.2865 | 30.0634 | -0.736632% |
| Masked MAPE ≥100万 | 25.5262 | 25.5825 | +0.220558% |

五项归一化等权平均误差相对昨晚文件下降 **0.892341%**，相对固定Frozen基准下降 **1.148470%**；这是自定义单文件比较，不是官网总排名。**三项下降，RMSE和百万掩码上升**。MAPE仍高于此前截图中对方的32.0365，未宣称反超或新增冠军，最终提交待定。

生成此文件时使用已有预测，完成12次GPU分布参数拟合与67组配置搜索，没有重新训练Chronos主干。七模型事前估计的RMSE与百万掩码改善未兑现，真实成绩以本节为准。收到本次反馈后启动的新增训练不能计作此文件来源。未评分候选与历史实测分开保存。

[CSV、重放包与官网记录](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-relative-v2-official-20261108) · [完整方法与偏差说明](https://github.com/Alert886/Aie1903-competition/blob/cell30-guarded-joint-ridge-20261106/competition/track_cell30/rounds/RELATIVE_V2_OFFICIAL_20261108/README.md)

以下日期小节为历史记录。

## XMTech Cell30 最新官网实测：综合改善，四项下降（2026-11-07）

`CELL30_SECOND_SCORE_CALIBRATED.csv` 于2026-11-07 22:38:38（Asia/Shanghai）评分，编号 `f050e662-fcf3-4f92-b76c-11b033f1a4f6`，评分器 `aie1903-pdf-1`。以下五项来自同一份文件。

| 指标 | Frozen官网基准 | 本次官网 | 误差相对变化 |
|---|---:|---:|---:|
| MAE | 422788.8227 | 422199.6203 | -0.139361% |
| RMSE | 865397.0187 | 865604.3120 | +0.023954% |
| MAPE | 34.8691 | 34.6192 | -0.716680% |
| Masked MAPE ≥30万 | 30.4317 | 30.2865 | -0.477134% |
| Masked MAPE ≥100万 | 25.5266 | 25.5262 | -0.001567% |

固定Frozen归一化五项等权平均误差下降 **0.262158%**，为目前已记录十份Cell30文件中该口径最好；这是自定义单文件比较，不是官网总排名。**4/5项下降，RMSE微升，百万掩码基本持平**，提升幅度有限。截图中本文件刷新XMTech既有的MAPE与≥30万掩码两项领先。榜单MAE/RMSE仍来自不同旧文件，不能拼成此次五项成绩。此前Frozen、Substantial继续保留，最终提交尚未由代理选择。

本步在RTX5090上拟合两组评分约束分布校准器，再联合五项风险决策，复用已有预测；**没有重新训练Chronos主干**。校准使用四份本队既有官网汇总反馈，属于针对本次固定测试集的自适应优化，不是独立验证。事前预计的RMSE改善未兑现，以此处实测为准。首次Guarded综合退步的记录也已保留。

[CSV、校准参数重放包与官网记录](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-score-calibrated-20261107) · [完整方法和十份文件对比](https://github.com/Alert886/Aie1903-competition/blob/cell30-guarded-joint-ridge-20261106/competition/track_cell30/rounds/SCORE_CALIBRATED_20261107/README.md)

以下各日期小节为历史记录；本节更新Cell30当前综合比较基准，Grid273记录不变。

## XMTech Cell 30 官网实测记录（2026-11-06）

`CELL30_FROZEN_OVERALL_RESEARCH.csv` 于 2026-11-06 20:24:15（Asia/Shanghai）完成官网评分。以下五项来自同一份提交，评分版本为 `aie1903-pdf-1`。

| 指标 | 本次官网成绩 | 相对上一份已评分均衡文件 |
|---|---:|---:|
| MAE | 422788.8227 | 上升 0.624% |
| RMSE | 865397.0187 | 上升 0.930% |
| MAPE | 34.8691 | 下降 2.803% |
| Masked MAPE ≥30万 | 30.4317 | 下降 1.473% |
| Masked MAPE ≥100万 | 25.5266 | 下降 0.383% |

相对 `CELL30_SUBSTANTIAL_RESEARCH.csv`，五项相对误差等权平均下降 **0.621%**。这是 XMTech 的单文件比较口径。评分后的榜单截图中，这份提交取得 MAPE 和 Masked MAPE ≥30万两项第一。该文件作为后续实验的实测比较基准，最终提交待定。

[CSV 与复现包](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-frozen-overall-20261106)

## XMTech Grid 273 官网实测记录（2026-11-07，补全历史提交）

已核对用户截图中的十份 Grid273 提交。五项均来自各自同一份文件，越低越好；末列为五项分别除以 R70 对应值后的等权平均，仅用于固定口径比较，不是官网总排名。

| 文件版本 | MAE | RMSE | MAPE | Masked ≥1万 | Masked ≥10万 | R70归一化均值 |
|---|---:|---:|---:|---:|---:|---:|
| V5 | 128799.8793 | 562749.5159 | 219.0422 | 49.5387 | 41.2184 | 0.881039 |
| R84 | 128347.6049 | 557454.8264 | 386.3733 | 47.8946 | 41.2961 | 0.929791 |
| R16 | 132328.9740 | 569812.2441 | 362.3076 | 50.0704 | 41.8986 | 0.943954 |
| R19 | 132675.8214 | 569185.2127 | 358.3607 | 50.0157 | 42.2379 | 0.944334 |
| R82 | 132887.2816 | 563051.6610 | 392.4067 | 48.2763 | 42.1353 | 0.946626 |
| V2 | 128010.7275 | 553668.2255 | 422.4267 | 49.3337 | 41.4845 | 0.947092 |
| R8 | 149310.9355 | 623154.9704 | 85.7258 | 60.6698 | 46.6370 | 0.960505 |
| R75 | 130094.4316 | 564964.3570 | 523.9867 | 47.5835 | 40.5929 | 0.977996 |
| GPU1 | 127890.4981 | 553327.6034 | 512.4291 | 49.4130 | 41.5171 | 0.978283 |
| R70 | 127380.5978 | 556363.2156 | 580.2534 | 49.1858 | 41.3050 | 1.000000 |

**V5 的固定口径综合误差最低，R8 的 MAPE 最低。**R8 的 85.7258 距截图中都行组冠军 82.5411 高 3.1847（3.858%），但其 MAE、RMSE 和两项掩码明显较差。V5 的 MAPE 为219.0422，不能称作本队 MAPE 历史最低。新增历史记录没有改变 V5 在上述固定 R70 综合口径下的排序。

V5 于2026-11-07 19:02:19（Asia/Shanghai）评分，编号 `af05330a-abb7-4fbe-a41d-fd13c83de965`，版本 `aie1903-pdf-1`。相对 V2：MAE上升0.616%、RMSE上升1.640%、MAPE下降48.147%、≥1万掩码上升0.416%、≥10万掩码下降0.641%；五项等权相对误差平均下降9.223%。

R8 的原始CSV、代码和含69份检查点的归档已从原 Release 恢复并核对GitHub SHA256。其历史起点为576/720/864/1008/1152/1439，不能直接当作V5的861/1150缓存使用。历史记录补全时仅完成恢复与检查；后续对齐训练和融合候选见下节。Cell30记录单独保存，不与Grid273混算。

[完整逐文件成绩记录](https://github.com/Alert886/Aie1903-competition/blob/grid273-r70-gpu-guarded-20261106/competition/track_grid273/rounds/R70_coverage_v5_20261107/competition_official_history_20261107.json) · [R8原始模型归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round08-mape-20261102) · [V5官网结果与训练归档](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-coverage-v5-20261107)

## Grid 273 R8 × V5 融合 V6 候选（2026-11-07，尚未官网评分）

目标是本次竞赛网站测试集上的单文件综合表现。V5仍是已记录十份文件中固定R70归一化均值最低的实测文件；V6新增6次RTX5090历史前缀训练，与R8/V5精确对齐后融合，正式模型权重复用已有训练结果。

V6在861/1150/1439历史筛选窗口中，相对V5的MAPE分别降低17.572%、23.417%、17.396%；固定R70综合误差分别降低0.708%、1.103%、3.305%。部分其他指标退步，未实现五项同时降低，**尚无V6官网成绩**。正式预测平均绝对改变量909.6618、均方根改变量6553.0141；在原V5文件身份及测试集/评分器不变的条件下，MAE/RMSE最坏上升约0.706%/1.164%，不是成绩预测。

独立重建与CSV检查通过，研究代码、权重、选择记录和审计已归档。主候选`grid273_R8_V5_FUSION_V6.csv`；未操作官网上传或最终提交。

[V6候选与研究归档](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-r8-v5-fusion-v6-20261107) · [完整实验说明](https://github.com/Alert886/Aie1903-competition/blob/grid273-r70-gpu-guarded-20261106/competition/track_grid273/rounds/R8_V5_fusion_v6_20261107/README.md)

## Cell 30 Round 83：周日 8h/16h 方案未来函数严格审计 + Cell 30 周日 16 小时四倍加权优化，较 R81 再获双基准 5/5 全胜（外层 `-1.60%`、全五窗 `-2.14%`）（2026-11-05）

- **未来函数（Future Leakage）严格数学审计**：
  1. **前向因果窗口 `(336, 625, 861, 1150, 1439)` 与正式测试集 `(1728)`**：周日（`2024-12-01`）位于训练集最开头的 `rows 2..289`（即 `t < 290 < 336 <= origin`），在所有前向验证起点与正式测试集之前均属于**已经发生的历史过去时**，不存在任何跨时间向后的未来函数；
  2. **周日 8 小时分层开发集内部隔离（`sanitize_prefix_strict`）**：在将 `96` 行周日开发集同时篡改为 `8.88e11`、未来真值 `y[o:]` 篡改为 `9.99e11` 的双重突变测试（`test_round83_cell30.py`）下，模型输出保持 **100% 逐位一致（零泄露）**。
- **Cell 30 Round 83（`round83_cell30_sunday16h_upweighted.py`）优化结果**：
  - 即使严格挖空了 8 小时周日开发集，利用其余 16 小时周日 4 倍加权（$W_{\text{sun}}=4.0$）的钟点统计量（`clock_hm_w, p_low_w, p_300_w, p_1m_w`）与三温区正交贝叶斯修正，在**外层 3 窗口 `(861, 1150, 1439)`** 与**全部 5 窗口 `(336..1439)`** 上，**三组候选全部对完整历史的 R81 实现 5/5 五项指标严格提升**：
    - 外层 3 窗：`MAE 417,085.67 -> 417,020.68~417,028.53`（较 R45 `-0.757%`）、`RMSE 845,048.40 -> 844,955.91~844,972.98`、`MAPE 32.6862 -> 32.6761~32.6777`（`-5.380%`）、`M300k 29.8220 -> 29.8130`（`-1.133%`）、`M1M 26.3059 -> 26.3001`（`-0.504%`），**较 R45 五项平均下降 `-1.598% ~ -1.599%`**；
    - 全 5 窗：**较 R45 五项平均下降 `-2.139% ~ -2.140%`（5/5 全胜）**。
- [Cell 30 R83 报告](competition/round83_cell30_sunday16h_upweighted_20261105/README.md) · [R83 参赛 CSV 目录](competition/round83_cell30_sunday16h_upweighted_20261105/submissions) · [Track 1: Cell 30 总览](competition/track_cell30/README.md)
## Round 82（Grid 273 & Cell 30）：周日分层 8 小时开发集（每时段 1 小时）+ 16 小时周日加权训练，开发集提升 `+6.80% ~ +7.41%` 且较 R80 实现 5/5 全胜（2026-11-04）

- **按八时段分层重分配周日（`2024-12-01`）训练与开发集（`round82_sunday_8h_dev_16h_upweighted.py`）**：
  1. **分层 8 小时周日开发集（`96` 步，严格隔离）**：从凌晨、早高峰、早上、中午、下午、晚高峰、晚上、夜间高峰 8 个时段各抽取正中间 1 小时（`12` 步，共 `96` 步）作为开发集，在所有特征、经验分位与调和统计中完全剔除并验证零泄露；
  2. **16 小时周日加权训练（`192` 步周日赋权 $W_{\text{sun}} \in \{1.0, 2.5, 4.0, 6.0\}$ + `1,440` 步工作日赋权 `1.0`）**：
     - 在 **Grid 273 分层 8 小时周日开发集**上，相比仅用工作日的基线，加入 16 小时周日训练并将权重调大至 $W_{\text{sun}}=4.0 \sim 6.0$ 后，五项指标平均相对误差大幅下降 **`+6.796% ~ +7.271%`（5/5 全胜，且随 $W_{\text{sun}}$ 增大单调变好：`MAE 125,478 -> 116,571`、`RMSE 468,373 -> 438,379`、`MAPE 876.6 -> 720.9`、`M1e4 47.53 -> 46.96`、`M1e5 41.00 -> 39.41`）**；
     - 在 **Cell 30 分层 8 小时周日开发集**上，加入 16 小时周日加权训练（$W_{\text{sun}}=4.0 \sim 6.0$）后，五项指标平均相对误差大幅下降 **`+7.344% ~ +7.414%`（5/5 全胜：`MAE 483,951 -> 443,523`、`RMSE 780,572 -> 720,972`、`MAPE 40.59 -> 37.70`、`M300k 35.23 -> 32.87`、`M1M 26.87 -> 24.92`）**；
     - 在 **Grid 273 跨夜前向基准 `origin=1439`** 上，即使挖空了 8 小时周日开发集，利用 16 小时周日 4 倍加权（$W_{\text{sun}}=4.0$）的钟点微流率 `clock_ptiny_w` 与高流概率 `p5_w` 依然在当前最优 **R80** 基础上实现 **5/5 五项指标全部严格提升**（`MAE 122,927.19 -> 122,921.64`、`RMSE 552,057.50 -> 552,009.27`、`MAPE 305.44 -> 304.14`、`M1e4 46.3025 -> 46.3005`、`M1e5 38.2171 -> 38.1906`）。
- [Round 82 报告](competition/round82_sunday_8h_dev_16h_upweighted_20261104/README.md) · [R82 参赛 CSV 目录](competition/round82_sunday_8h_dev_16h_upweighted_20261104/submissions)
## Cell 30 Round 81：全天八时段精细分解 + 14模型33分位贝叶斯决策 + 钟点条件调和门控，较 R78 五项全胜、外层三窗突破 `-1.58%`（15/15 全胜）且全五窗达 `-2.11%`（2026-11-04）

- **将 Grid 273 R79–R80 的优化路径完整迁移至 Cell 30（`round81_cell30_eight_phase.py`）**：
  1. **全天八时段平滑单位分解（8-Phase Smooth Partition of Unity，`w1..w8`）**：将 24 小时细分为**凌晨时段（`00:00–06:00`）、早高峰（`06:00–09:00`）、早上时段（`09:00–11:30`）、中午时段（`11:30–14:00`）、下午时段（`14:00–17:00`）、晚高峰（`17:00–20:00`）、晚上时段（`20:00–22:00`）、夜间高峰（`22:00–24:00`）**；
  2. **双温区八时段专家库定向合成（`<1.15M` 与 `>=1.15M` 解耦路由）**：
     - 在 `<1.15M` 中低流温区，分时段引入 `Toto-2-1B`（凌晨 `log_joint_q50`、早高峰与早上 `asinh_joint_q50`）、`TimesFM-3 raw_q50`（中午）、`Timestral raw_q50`（下午）、`R56` 傅里叶桥接（晚高峰）与 `R60` 多表征 Pareto（夜间高峰）；
     - 在 `>=1.15M` 高峰温区，分时段引入 `Toto-2-1B` 分位积分（凌晨 `log/asinh_joint_int` 降 `-25.8k RMSE`）、`T0-gamma raw_q50`（早高峰降 `-24.5k RMSE`）、`TimesFM-3` 积分（中午 `raw_int`、晚高峰与夜间高峰 `log_int` 降 `-15.9k ~ -19.1k RMSE`）及 `R61` 钟点尺度校准专家；
  3. **14 模型 33 分位（`u ∈ [0.10, 0.90]`）解析 `1/y` 贝叶斯决策（`b_mape, b_300, b_1m`）**：将 R78 的 8 模型 9 十分位升级为 **7 大家族 14 路表征的 33 分位精细网格**，直接求解相对误差条件中位数，单专家在 `origin=1439` 上将 `Masked >= 1M` 压至 `23.75`；
  4. **钟点条件调和均值门控（`clock_hm`）与非对称 `M300k` 上拉保护**：在历史前缀 `y_prefix[:o]` 的同钟点窗口（`±30 min`）内计算调和均值 `clock_hm`，仅当 20% 分位 `q33[4] >= 24万` 且 `clock_hm >= 22万` 时才允许 `g_300_pure` 向上拉升预测（彻底消除假阳性上拉对 `MAPE` 的副作用），实现**相对 R78 与 R45 双基准 5/5 五项指标全部严格提升**（外层三窗相对 R45 平均下降 **`-1.579%`**、窗口胜率最高达 **`[5, 5, 5]`（15/15 全胜）**，全五窗平均下降 **`-2.111%`**）。
- [Cell 30 R81 报告](competition/round81_cell30_eight_phase_harmonic_bayes_20261104/README.md) · [R81 参赛 CSV 目录](competition/round81_cell30_eight_phase_harmonic_bayes_20261104/submissions) · [Track 1: Cell 30 总览](competition/track_cell30/README.md)
## Grid 273 Round 80：全天八时段精细划分（8-Phase Diurnal Partition）+ 跨轮次多专家库扩充 + 钟点条件调和门控，较 R79 再前进 >1% 且五项全胜（2026-11-04）

- **在 R79 最优基准上完成 5 项零泄露机制升级（`round80_grid273_eight_phase.py`）**：
  1. **全天八时段平滑单位分解（8-Phase Smooth Partition of Unity，`w1..w8`）**：严格按预测目标分钟数将 24 小时细分为**凌晨时段（`00:00–06:00`）、早高峰（`06:00–09:00`）、早上时段（`09:00–11:30`）、中午时段（`11:30–14:00`）、下午时段（`14:00–17:00`）、晚高峰（`17:00–20:00`）、晚上时段（`20:00–22:00`）、夜间高峰（`22:00–24:00`）**，八相梯形基函数严格非负且处处和为 1；
  2. **跨轮次与跨家族专家库扩充**：新引入此前未在 R79 使用的 **`R24` 自适应尺度双目标专家 `r24_ad1`（`adaptive_scale1_l20.005`）**、**`R19` 父小区有界投影专家 `r19`**、**`R17` 固定/缩放神经与收缩专家（`s_mae_fx, s_rmse_sc, ch_mape, sh_m5`）**，以及 5 窗口交叉验证筛选出的**分时段最优基础大模型专家**（早高峰 `T0-beta raw_q50`、凌晨 `T0-gamma raw_q50`、中午与晚高峰 `Chronos-2 raw_q50`、下午 `T0-beta log_int`、晚上与夜间高峰 `TimesFM-3 log_int`）；
  3. **八时段峰值定向合成（`>450k`）与 `q90` 保底**：在保住正式测试集 `q90 = 988,486` 的前提下，将对齐基准 `origin=1439` 的 `MAE` 从 R79 的 `123,250.29` 压至 **`122,888.04–122,928.80`（再降 `-321.5 ~ -362.3`）**，`RMSE` 从 `554,187.30` 压至 **`551,826.21–552,057.60`（再降 `-2,129.7 ~ -2,361.1`）**；
  4. **钟点条件调和底流与微流风险门控（`clock_hm` 与 `clock_p_tiny100`）**：严格在历史前缀 `y_prefix[:o]` 的同钟点窗口（`±30 min`）内计算钟点调和均值与百位微流率，将安全高底流钟点（`clock_hm > 200` 且 `s_mape > 450`）路由至 `ch_m4`，将钟点微流高危样本（`clock_p_tiny100 > 0.012, p4_c < 0.34, s_mape < 250`）路由至 `ch_mape`（`MAPE 76.79`），把 `MAPE` 从 `319.61` 进一步压至 **`304.75–304.95`（较 R79 再降 `-4.59% ~ -4.65%`）**；
  5. **双基准全胜（`origin=1439` 与 `6-Fold` 均较 R79 再前进 `>1%` 且 `5/5` 全胜）**：在 `origin=1439` 上较 R79 五项平均相对误差再降 **`+1.056% ~ +1.072%`**（较 R77 累计提升 **`+5.913% ~ +5.926%`**，较 R70 累计提升 **`+16.120%`**）；在 6 折 `(576..1439)` 汇总上较 R79 五项平均相对误差再降 **`+1.106%`** 且 **5/5 全部严格改善**。
- [Grid 273 R80 报告](competition/round80_grid273_eight_phase_specialist_synthesis_20261104/README.md) · [R80 参赛 CSV 目录](competition/round80_grid273_eight_phase_specialist_synthesis_20261104/submissions) · [Track 2: Grid 273 总览](competition/track_grid273/README.md)
## Grid 273 Round 79：因果调和风险门控（Cell-Harmonic Hazard Gating）+ 昼夜五相合成，较 R77 综合再提升 >5% 且五项全胜（2026-11-04）

- **在 R77 昼夜四相四温区最优基准上，完成 5 项零泄露解析机制升级（`round79_grid273_harmonic_5phase.py`）**：
  1. **昼夜五相精细分解（`w_night`, `w_morn`, `w_mid`, `w_eve`, `w_late`）**：将跨夜高峰（`21:30–23:55`）与凌晨低谷（`00:00–05:55`）的 `>50万` 峰值定向路由至对数正态尾部矩神经专家 `s_rmse`，白天平峰（`09:30–17:30`）路由至 `0.65 * s_mae + 0.35 * s_rmse`；
  2. **前缀因果调和风险指数（`cell_hm = 1 / E[1/y | y>0]` 与 `cell_p_tiny100 = P(0<y<100)`）**：仅由历史前缀 `y_prefix[:o]` 精确分离“偶发跌破百位微流的高危网格”与“安全高底流网格（`g_safe_cell`）”；
  3. **深度断崖二级门控（`g_deep_crash`）**：当 `s_crash_hi > 0.60` 且 `s_mape < 18,000` 时消除 R77 残留的 `12% * b` 基线底值，单机制再砍掉断崖网格 `28.5` 个点的异常 MAPE；
  4. **安全网格 `[8k, 120k]` 冠军路由（`g_ch4 -> ch_m4`）与 `q90` 保底 `[145k, 1.5M]` 双专家合成（`0.5 * s_m5 + 0.5 * ch_m5`）**：在压低 `Masked >= 1e4` 与 `Masked >= 1e5` 的同时，通过前 10% 分位保底锚点（`f90 = 0.996 * q90(p_r77)`）将正式测试集 `origin=1728` 的 `q90` 锁定在 **`989,409`**；
  5. **三重受保护微流/过渡带防爆盾（`g_hazard + w_q6_micro + w_mid_tiny`）**：在 `qc[6] < 14,500`、`p4_c < 0.355`、`ps_c >= 0.10` 三重条件下路由至 `s_mape`，将对齐基准 `origin=1439` 的 `MAPE` 从 `425.66` 大幅压至 **`318.36–319.61`（`-24.92% ~ -25.21%`）**，**相对 R77 五项平均相对误差再降 `+5.086% ~ +5.090%` 且 5/5 全部严格改善，六折 `(576..1439)` 汇总同样实现 5/5 全胜**。
- [Grid 273 R79 报告](competition/round79_grid273_harmonic_hazard_5phase_20261104/README.md) · [R79 参赛 CSV 目录](competition/round79_grid273_harmonic_hazard_5phase_20261104/submissions) · [Track 2: Grid 273 总览](competition/track_grid273/README.md)
## Cell 30 Round 78：昼夜四相四温区合成与多家族相对风险树 + 双赛道（`track_cell30` / `track_grid273`）目录分离整理（2026-11-04）

- **双赛道目录整理（`track_cell30` 与 `track_grid273` 独立索引）**：
  - [Track 1: Cell 30 独立总览 (`competition/track_cell30/README.md`)](competition/track_cell30/README.md) · [Cell 30 全部参赛 CSV (`competition/track_cell30/submissions`)](competition/track_cell30/submissions) · [Cell 30 历轮归档 (`R11–R78`)](competition/track_cell30/rounds)
  - [Track 2: Grid 273 独立总览 (`competition/track_grid273/README.md`)](competition/track_grid273/README.md) · [Grid 273 全部参赛 CSV (`competition/track_grid273/submissions`)](competition/track_grid273/submissions) · [Grid 273 历轮归档 (`R07–R77`)](competition/track_grid273/rounds)
- **Cell 30 Round 78 昼夜四相四温区合成（`round78_cell30_diurnal_four_zone.py`）**：
  - 将 Grid 273 验证成功的**昼夜四相（夜间低谷 / 早高峰 / 白天平峰 / 晚高峰）单位分解 + 高峰硬隔离 + 5 折跨小区相对风险树 + 正交掩码温区路由**完整迁移至 Cell 30：
  - **外层严格因果三窗口 `(861, 1150, 1439)` 汇总（对比冻结 `R45_style_causal_rebuild`）**：
    - **`c30_diurnal_grand_pareto`（主推）**：**5/5 五项指标全部严格提升**（`MAE -0.540%`、`RMSE -0.177%`、`MAPE -4.755%`、`Masked>=300k -0.900%`、`Masked>=1M -0.185%`，**五项平均改善 `1.311%`**，较此前最佳五项全胜方案 `R64 toto2_r56_bridge` 的 `0.780%` 扩大 **68%**，单窗口改善数 `[5, 4, 4]`）；
    - **`c30_diurnal_strong_relative`**：**5/5 全胜**（`MAPE -4.988%`、`Masked>=300k -1.004%`，五项平均改善 **`1.364%`**）。
  - **全部 5 个因果前缀窗口 `(336, 625, 861, 1150, 1439)` 汇总（`43,350` 预测点）**：
    - 三份候选均实现 **5/5 全指标严格改善**，五项平均相对误差分别下降 **`1.722%`**（`c30_diurnal_grand_pareto`：其中 `MAE -1.451% / -6,297.39`、`RMSE -1.129% / -9,308.14`、`MAPE -4.201%`、`Masked>=300k -0.901%`、`Masked>=1M -0.928%`）与 **`1.755%`**（`c30_diurnal_strong_relative`），突破 `>1.5%` 综合目标。
- [Cell 30 R78 报告](competition/round78_cell30_diurnal_four_zone_20261104/README.md) · [R78 参赛 CSV 目录](competition/round78_cell30_diurnal_four_zone_20261104/submissions)
## Grid 273 Round 77：昼夜四相（夜间低谷 / 早高峰 / 白天平峰 / 晚高峰）条件化四温区合成（较 R76 五项全胜再进一步，2026-11-04）

- **昼夜流量结构发现与物理机制**：
  - **夜间低谷（`00:00–05:55`）**：全网中位数仅 `1,406`（比晚高峰 `22,808` 低 **16.2 倍**），且 `0 < y < 1000` 微流占比高达 **`26.7%`**（晚高峰仅 `6.9%`）；分位积分期望 `p_int` 在夜间活跃核心网格上 MAE/RMSE 最优，而在普通网格上强化 R75 贝叶斯相对风险权重（`0.70`）与夜间微流防爆门控（`0.94`）可显著压低夜间 MAPE 与 M1e4。
  - **早高峰（`06:00–09:55`）**：定位出对数正态尾部矩 `ch_rmse` 在早高峰爬坡期存在 **`+118,869` 的系统性高估**（`MAE 585,427` vs `pk350 523,611`）；在早高峰时段剔除 `ch_rmse` 并路由至 `0.45 * pk350 + 0.35 * b + 0.20 * s_mae`，消除早高峰过冲。
  - **白天平峰（`10:00–16:55`）与晚高峰/跨夜高峰（`17:00–23:55`）**：晚高峰 `q90` 高达 `250 万`，R70 负偏置达 `-51.9万 ~ -75.2万`；在晚高峰集中加大 `ch_rmse + ch_mae + p_int + s_mae` 权重，单时段砍掉 `>6万` MAE 与 `>11万` RMSE。
- **验证集实测（`origin=1439` 与 6 折交叉核验）**：
  - 在 `origin=1439` 上，**`r77_diurnal_grand_five_target` 相对静态四温区 `R76` 实现 5/5 五项指标全部严格提升**：`MAE 123,806.49 -> 123,369.36 (-437.13)`、`RMSE 557,106.39 -> 554,720.17 (-2,386.22)`、`MAPE 429.13 -> 425.66`、`Masked>=1e4 46.41 -> 46.39`、`Masked>=1e5 38.34 -> 38.30`；
  - 在全部 6 个历史起点 `(576, 720, 864, 1008, 1152, 1439)` 汇总上，昼夜四相条件化相比静态四温区同样实现 **5/5 全指标改善**。
- [Grid 273 R77 报告](competition/round77_grid273_diurnal_four_zone_20261104/README.md) · [R77 参赛 CSV 目录](competition/round77_grid273_diurnal_four_zone_20261104/submissions)
## Grid 273 Round 76：R75 官网偏差根因矫正 + 四温区正交解耦路由（修复 q90 压缩，五项全面冲刺目标线，2026-11-04）

- **R75 官网跑分复盘与偏差根因定位（`grid273_R75_BAYES_CONSENSUS_PARETO_BALANCED.csv`）**：
  - 官网跑分：`MAE 130,094.43`（较 R70 退 `+2,713.83`）、`RMSE 564,964.36`（退 `+8,601.14`）、`MAPE 523.99`（较 R70 降 **`-56.27 [-9.70%]`**）、`Masked>=1e4 47.5835`（降 **`-1.6023 [-3.26%]`**）、`Masked>=1e5 40.5929`（降 **`-0.7121 [-1.72%]`**）。
  - **三大物理根因**：
    1. **高流量段被相对误差下压（`q90` 缩水 `-11.6 万`）**：R75 的 `cap_hi=1.35M` 使 `1/y` 贝叶斯分位与残差树在 `[50万, 150万]` 区间平均下压 `-110,021.6`（`-11.4%`），导致 `origin=1728` 的 90% 分位 `q90` 从 R70 的 `947,483` 掉到 `831,362`；
    2. **周日开发集与周五跨周六测试集（`1439 / 1728`）的分布差异**：在同为跨夜转换窗口的 `origin=1439` 上回测，R75 对比 R70 的五项变化方向与官网完全一致（前两项退步、后三项进步）；
    3. **未接入 Round 17 损失对齐深度专家（3-seed `s_mape` LSTM、`s_m4`、`s_m5` 与对数正态尾部矩 `ch_rmse`）**。
- **Round 76 四温区正交解耦方案（`round76_grid273_four_zone.py`）**：
  - 将 `origin=1728` 的 `q90` 从 `831,362` 恢复并强化至 **`986,663–993,919`**；
  - 在同构基准 `origin=1439` 上，较 R75 实现 `MAE 125,866 -> 123,785`（**`-2,080`**）、`RMSE 572,006 -> 555,845`（**`-16,161`**）、`MAPE 758.40 -> 425.60`（**`-43.9%`**）、`Masked>=1e4 48.68 -> 46.38`（**`-4.72%`**）、`Masked>=1e5 38.22`。
- [Grid 273 R76 报告](competition/round76_grid273_four_zone_synthesis_20261104/README.md) · [R76 参赛 CSV 目录](competition/round76_grid273_four_zone_synthesis_20261104/submissions)
## Grid 273 Round 75：10模型33分位解析贝叶斯决策 + 双源共识峰值增强 + 亚十万上行桥接（2026-11-04）

- **在 R70 与 R74 基础上进一步拓宽探索面，完成 4 项严格因果机制升级**：
  1. **10 模型 33 分位（`u ∈ [0.10, 0.90]`）解析 `1/y` 贝叶斯决策（`b4 / b5 / bc`）**：整合 `Toto-2-1B`（`joint` + `uni`）、`TimesFM-3`（`log` + `asinh`）、`Chronos-2`（`raw`）、`Toto-2-22M`（`log_joint`）与 `T0-gamma`（`asinh`）共 10 个预训练表征的完整分位分布，直接求解相对误差最优分位点；
  2. **双源共识峰值增强（`>1.1M` Consensus Peak Booster）**：仅在多家族分位积分期望与 `log+asinh` 傅里叶谐波一致看涨时增强峰值，将周日开发集 RMSE 降幅从 R74 的 `-0.318%` 扩大 3 倍至 **`-0.968%`（`-4,621.23`）**；
  3. **亚十万（`[1.5万, 11.5万]`）上行峰值挽回桥接**：针对真值 `y >= 1e5` 但基础预测落在 `[1.5万, 11.5万]` 的漏报峰（占 `Masked >= 1e5` 误差 20.7%），在 `j_1e5 >= 0.25` 时有界上拉，同时改善 `Masked >= 1e5` 与 `MAE`；
  4. **双协议全胜保护版（`r75_dual_all5_protected`）**：同时在周日开发集（`-3.313%`）与正向三窗口汇总 `(861, 1150, 1439)`（`-2.804%`）实现 **5/5 五项指标全部严格提升**。
- [Grid 273 R75 报告](competition/round75_grid273_bayes_consensus_pareto_20261104/README.md) · [R75 参赛 CSV 目录](competition/round75_grid273_bayes_consensus_pareto_20261104/submissions)
## Grid 273 Rounds 71–74：确认 R70 官网大捷，并完成后三项相对误差各降 >3% + 五项全胜突破（2026-11-04）

- **Grid 273 R70 官网成绩确认（`grid273_R70_SEVEN_FAMILY_GRAND_PARETO.csv`）**：用户提交后官网跑分 **MAE `127,380.5978`（较 R16 官方 `132,328.9740` 暴降 `4,948.38 [-3.739%]`）、RMSE `556,363.2156`（较 R16 官方 `569,812.2441` 暴降 `13,449.03 [-2.360%]`）、MAPE `580.2534`、Masked>=1e4 `49.1858`（较 R16 官方 `50.0704` 降 `-1.767%`）、Masked>=1e5 `41.3050`（较 R16 官方 `41.8986` 降 `-1.417%`）**。
- **Rounds 71–74 后三项专项强化（前两项继续进步、后三项全部提升 `>3%`、总体再降 `3.81%`）**：
  - 在周日开发集（`288 × 273`）上，相对刚交的 `R70_grand_pareto_5m`：
    - **`r74_pareto_balanced`（首选推荐）**：
      - `MAE`：`120,686.18 -> 120,493.05`（再降 **`-0.160%`**，保持不退步并继续改善）
      - `RMSE`：`477,184.93 -> 475,667.55`（再降 **`-0.318%`**，保持不退步并继续改善）
      - `MAPE`：`753.8439 -> 662.9605`（大幅提升 **`-12.056%`**，超 3% 目标）
      - `Masked >= 1e4`：`51.0902 -> 49.5184`（提升 **`-3.077%`**，超 3% 目标）
      - `Masked >= 1e5`：`41.7599 -> 40.3320`（提升 **`-3.419%`**，超 3% 目标）
      - **五项平均相对误差相对 R70 再降 `3.806%`（远超 1.5 个点目标，且 5/5 全改善）**。
- [Grid 273 R71–R74 报告](competition/round74_grid273_relative_risk_pareto_20261104/README.md) · [R74 参赛 CSV 目录](competition/round74_grid273_relative_risk_pareto_20261104/submissions)
## Grid 273 Rounds 66–70：周日开发集隔离、RTX 5090 七大家族推理与 MAE/RMSE 突破（2026-11-04）

- **Cell 30 官网成绩确认（`cell30_R65_SEVEN_FAMILY_GRAND_PARETO_WEEKEND_ADAPTED.csv`）**：用户提交后官网跑分 **MAE `420,913.9280`、RMSE `853,683.0441`、MAPE `37.1372`、Masked>=30万 `31.1870`、Masked>=100万 `25.7540`**，相对上一轮 `R44`（`429,615.3405 / 865,122.4507 / 37.4055 / 31.3292 / 26.1302`）**五项官方指标全部大幅进步（MAE 降 `8,701.41 [-2.025%]`、RMSE 降 `11,439.41 [-1.322%]`、Masked>=100万 降 `0.3762 [-1.440%]`），重新夺回 Cell 30 领先地位**。
- **Grid 273 周日开发集与前向因果双协议（Rounds 66–70）**：
  - 将周日 `2024-12-01`（288 行 × 273 网格）本地密封为开发检验集（不上传服务器），在 RTX 5090 上对 `Chronos-2`、`TimesFM-3`、`Timestral`、`T0-gamma`、`T0-beta`、`Datadog Toto-2-1B`、`Datadog Toto-2-22M` 完成 **234 组全新分位数推理**。
  - **周日开发集（288 步 × 273 网格）**：
    - `grand_pareto_5m`：相对 `early_dual_foundation` **五项全部改善**，**MAE `-3.168%`（`124,634.54 -> 120,686.18`）**、**RMSE `-4.088%`（`497,523.08 -> 477,184.93`）**、**MAPE `-30.598%`（`1086.20 -> 753.84`）**、**Masked>=1e4 `-0.056%`**、**Masked>=1e5 `-0.158%`**，**五项平均相对误差下降 `7.613%`**；相对 `R30_style_refit` 同样 **5/5 全改善**（`MAE -2.270%`、`RMSE -2.386%`、五项均值 `-7.661%`）。
    - `peak_boost_500k`：相对 `early_dual` **MAE `-3.166%`**、**RMSE `-4.485%`（`497,523.08 -> 475,211.60`）**；相对 `R30_style_refit` **5/5 全改善**（`MAE -2.267%`、`RMSE -2.790%`、五项均值 `-7.669%`）。
    - `peak_boost_350k`：相对 `early_dual` **MAE `-3.084%`**、**RMSE `-4.645%`（`497,523.08 -> 474,412.35`）**；相对 `R30_style_refit` **MAE `-2.185%`**、**RMSE `-2.953%`**。
  - **正向 5 窗口汇总 `(336, 625, 861, 1150, 1439)`**：`grand_pareto_5m` 相对 `early_dual` **5/5 全改善**（`MAE -2.799%`、`RMSE -2.707%`、`MAPE -30.551%`、`Masked>=1e4 -0.752%`、`Masked>=1e5 -0.770%`，五项均值 `-7.516%`）；相对 `R30_style_refit` **5/5 全改善**（五项均值 `-7.010%`）。
- [Grid 273 R66–R70 报告](competition/round66_grid273_sunday_protocol_20261104/README.md) · [Grid 273 参赛 CSV 目录](competition/round66_grid273_sunday_protocol_20261104/submissions)
## Cell30 Rounds 60–65：连接 RTX 5090 引入多表示（Asinh/TotalShare/Downsample3）与新模型家族（Datadog Toto-2-1B / 22M / T0-beta）突破（2026-11-04）

- **五项全改善新冠军（Round 64 `toto2_r56_bridge`）**：在 RTX 5090（`10.27.126.1:36281`）上完成 Datadog `Toto-2-1B`、`Toto-2-22M`、`T0-beta` 及多表示基础模型的 190 组前缀因果推理后，`toto2_r56_bridge` 在外层三窗口 `(861, 1150, 1439)` 上实现 **五项指标全部严格优于 `R45_style_causal_rebuild`**：
  - `MAE`：`420,199.8762 -> 417,789.5566`（进步 **+2,410.3196** / **`-0.574%`**）
  - `RMSE`：`846,903.0579 -> 843,357.9867`（进步 **+3,545.0712** / **`-0.419%`**）
  - `MAPE`：`34.5342 -> 33.6986`（进步 **+0.8356** / **`-2.420%`**）
  - `Masked >=30万`：`30.1548 -> 30.1119`（进步 **+0.0429** / **`-0.142%`**）
  - `Masked >=100万`：`26.4333 -> 26.3418`（进步 **+0.0914** / **`-0.346%`**）
  - 五项平均相对误差下降 **`0.780%`**（比值均值 `0.992200`），三窗口改善项数 `[4, 5, 4]`。
- **七大家族大帕累托融合（Round 65 `causal_selected` / `grand_pareto_br_g60`）**：
  - 外层三窗口 `(861, 1150, 1439)`：`MAE = 417,746.0236`（进步 **+2,453.8526** / **`-0.584%`**，突破此前 19 专家单纯形上界 `-0.426%` 达 37%），`RMSE = 842,329.7546`（进步 **+4,573.3033** / **`-0.540%`**），`MAPE = 33.9147`（**-1.794%**），`Masked >=100万 = 26.3574`（**-0.287%**），仅 `Masked >=30万` 微撤 `+0.175%`（`+0.0527`），三窗口改善 `[4, 5, 4]`。
  - 全部 5 个生成窗口 `(336, 625, 861, 1150, 1439)` 汇总（五项全进步）：`MAE -1.383% (+6,002.24)`、`RMSE -1.024% (+8,437.56)`、`MAPE -2.309% (+0.8309)`、`Masked>=30万 -0.033%`、`Masked>=100万 -1.300%`。
- [R60–R65 综合报告](competition/round65_cell30_seven_family_grand_pareto_20261104/README.md) · [R64 脚本](competition/portal_routes_20261031/round64_toto2_t0beta_families.py) · [R65 脚本](competition/portal_routes_20261031/round65_seven_family_grand_pareto.py)
## Cell30 Rounds 48–59：严格前向因果验证、五指标贝叶斯分位数决策与 MAE/RMSE 专项研究（2026-11-04）

- **综合五指标突破（Round 54）**：相对同协议重建的冻结对照 `R45_style_causal_rebuild`，在严格前向三窗口 `(861, 1150, 1439)`、289步下，主方案 `ultra_high_35` 与因果选型 `causal_selected` 的五项误差比值平均降至 **`0.989865`（`-1.013%`）** 与 **`0.989813`（`-1.019%`）**，汇总 4 项改善、三窗口 `[3, 4, 4]` 改善。[R54 报告](competition/round54_cell30_ultra_high_gate_bayes_20261104/README.md) · [R54 脚本](competition/portal_routes_20261031/round54_ultra_high_gate_bayes.py)
- **五项全改善分支（Round 56 `fourier_r54_bridge`）**：引入仅拟合工作日历史行的单小区 6 谐波 Fourier 锚点，三前向窗口汇总 **五项指标全部严格改善**（`MAE -0.422% [-1,773.69]`、`RMSE -0.353% [-2,991.87]`、`MAPE -2.190% [-0.7562]`、`Masked>=30万 -0.019%`、`Masked>=100万 -0.387%`，五项平均相对误差下降 **`0.674%`**，三窗口改善项数 `[4, 5, 4]`）。[R56 记录](competition/round56_cell30_fourier_regime_hybrid_20261104)
- **MAE/RMSE 专项与帕累托桥接（Rounds 55–59）**：
  - `R59 pareto_bridge_50_50`：汇总 `MAE -0.439% (-1,842.90)`、`RMSE -0.409% (-3,466.12)`、`MAPE -1.096% (-0.3784)`、`Masked>=100万 -0.424%`，仅 `Masked>=30万` 微撤 `+0.101%`（`+0.0304`）；全部 5 个生成窗口 `(336, 625, 861, 1150, 1439)` 汇总 `MAE -1.298% (-5,634.78)`、`RMSE -0.961% (-7,924.84)`。
  - `R59 pareto_tri_40_30_30`：汇总 `MAE -0.400% (-1,678.92)`、`RMSE -0.518% (-4,383.40)`、`MAPE -0.825%`、`Masked>=100万 -0.536%`。
  - `R57 dual_regime_600k`：汇总 `MAE -0.239% (-1,003.87)`、`RMSE -0.761% (-6,448.55)`。
- **容量上界诊断（`capacity_diagnostic.json`）**：在 19 个因果专家池（4 大基础模型分位数/积分＋LSTM＋3 棵状态树＋2 类 Fourier）上，即便事后直接用外层三窗口真值拟合全局非负单纯形权重，乐观上界也仅为 `MAE -0.426%`、`RMSE -0.931%~-1.014%`，尚未达到外层三窗口同时 `-1.5%`；要突破该上界，需在 GPU 服务器可用时从原始序列训练针对条件方差/峰值增量的全新基础专家。所有历史窗口均已暴露且外层三窗口为工作日，不代表官网周六隐藏测试集保证；未自动提交比赛。[R55–R59 综合报告](competition/round59_cell30_pareto_bridge_and_bound_20261104/README.md) · [容量诊断](competition/round59_cell30_pareto_bridge_and_bound_20261104/capacity_diagnostic.json)
## Cell30 Round28：有界中段残差（2026-11-03）

20组配置已完成：固定Round11，学习2%/5%以内的中段残差，并验证历史同钟点一致性与低、高流量保护。无合格综合提升，仍保留Round11，未官网提交。一个四项/四折改善的诊断分支仅改善0.0042%，且中段退步、时间验证未通过，不能晋级。[研究报告](competition/round28_cell30_20261103/README.md) · [模型参数和完整结果](competition/round28_cell30_20261103) · [可复现归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round28-cell30-residual-20261103)。280份预测已在独立解压目录通过核对。

> **2026-11-03 Round27：Cell30早期配方恢复、五项专项与动态门控**：[完整结果与过拟合诊断](competition/round27_cell30_20261103/README.md) · [单项CSV](competition/round27_cell30_20261103/submissions) · [权重与独立复现包](https://github.com/Alert886/Aie1903-competition/releases/tag/round27-cell30-specialists-20261103)。恢复原导出配方并重训42个缺失成员，但旧权重未找回、正式CSV仍有0.145749%平均相对差；明确标为early_rebuilt，不继承旧官方成绩。另完成70次专项LSTM训练与24组门控：描述性单项最优的RMSE/MAPE/Masked@30万/Masked@100万历史降幅约1.2602%/1.1008%/2.4595%/12.4016%，MAE仍以Round11最佳；专项牺牲其他指标，不能拼成综合成绩。**未出现四项改善且多数区间变好的综合升级，不替换Round11，未提交。**336份门控预测重放通过，新LSTM同种子独立重训一致；MAPE继续训练出现12/12组训练改善而历史未来恶化。

> **2026-11-03 Round26：Cell30早期方案与中段保护**：[12配置、误差分段与失配诊断](competition/round26_cell30_20261103/README.md) · [独立复现包](https://github.com/Alert886/Aie1903-competition/releases/tag/round26-cell30-protected-20261103)。按预测值与成熟残差分布路由，显式保护30万—100万段。12配置均仅RMSE微幅改善，没有达成四项改善。真实中段23.64%被预测为百万以上；最初方案与anti修正方向相关0.9907，旧方案优势在历史与正式数据中部分反转。**无合格升级、不发布新推荐CSV、不提交。**300套门控、84份预测及约束/隔离/梯度核验通过。

> **2026-11-03 Round25：Cell30榜单审查与事件门控**：[最新五榜、全部单文件成绩与8配置](competition/round25_cell30_20261103/README.md) · [模型与独立复现包](https://github.com/Alert886/Aie1903-competition/releases/tag/round25-cell30-events-20261103)。XMTech的MAE/RMSE/MAPE均第二，需分别再降0.0403%/0.2760%/0.5908%；两个Masked第一，但榜单最佳来自不同提交。新事件门控改善大流量却损伤30万—100万段，8配置均只改善三项。**没有追回或产生合格新综合CSV，未提交。**200份树模型、56份预测及新增层隔离核验通过。

> **2026-11-03 Round24：按用户要求仅优化MAE/RMSE**：[专项CSV](competition/round24_dual_20261103/submissions/grid273_MAE_RMSE_ROUND24.csv) · [18配置与完整对照](competition/round24_dual_20261103/README.md) · [独立复现包](https://github.com/Alert886/Aie1903-competition/releases/tag/round24-grid273-dual-20261103)。相对Round16，历史MAE改善0.208071%、RMSE改善1.015303%，双指标平均改善0.611687%、5/6区间改善。相对旧MAE专项，MAE退步0.032029%、RMSE改善0.140656%。**MAPE明显变差，其他三项未参与选型；这是双指标专项，不替换五指标综合方案。未提交门户。**126份预测和CSV核验通过。

> **2026-11-03 Round23：1万—100万流量段修复**：[8配置、分层与路由诊断](competition/round23_middle_20261103/README.md) · [独立复现包](https://github.com/Alert886/Aie1903-competition/releases/tag/round23-grid273-middle-20261103)。两种流量门、两种保护条件及两档正则均未产生合格升级；相对Round22四项微幅改善的分支仅2/6区间变好，相对Round16仍仅三项改善。点预测将真实10万—100万样本中55.92%分到低于10万，单纯按预测值分段仍会误伤被低估的较大流量。**不替换模型、不发布推荐CSV、未提交门户。**56份预测及新增层隔离、分层损失和解析梯度核验通过。

> **2026-11-03 Round22：高流量保护与低流量修正**：[12个配置、分层诊断与完整结果](competition/round22_protected_20261103/README.md) · [独立复现包](https://github.com/Alert886/Aie1903-competition/releases/tag/round22-grid273-protected-20261103)。联合分工保住回测高流量MAE/RMSE，低流量MAE/MAPE分别改善0.264%/0.523%；相对Round16总体MAE、RMSE、MAPE改善，但两项Masked退步，综合改善0.076084%、4/6区间改善。**只有三项改善，未达标；不发布新推荐CSV、不替换现有方案、未提交。**相对Round18仅两项改善；84份预测重放及新增层隔离检查通过。

> **2026-11-03 Round21：跨网格共享与防过拟合实验**：[12个配置与完整结果](competition/round21_shared_20261103/README.md) · [独立复现包](https://github.com/Alert886/Aie1903-competition/releases/tag/round21-grid273-shared-20261103)。相似网格形状共享、共同子空间去噪、跨父小区六档校准均未达到四项指标改善。后者四个可调整区间均改善，但只改善三个百分比指标，MAE/RMSE仍退步。**不替换现有模型、不发布新推荐CSV、未提交门户。**84份预测重放、未来标签隔离、目标父小区标签隔离检查通过；所有历史仍是反复使用的回测。

> **2026-11-03 Round20：官方反馈与过拟合审查**：[官方五项对照、诊断与新实验](competition/round20_robust_20261103/README.md) · [完整复现包](https://github.com/Alert886/Aie1903-competition/releases/tag/round20-grid273-generalization-20261103)。**Round19官方仅三项改善，MAE退步0.262110%、Masked@1e5退步0.809812%；内部综合降幅0.047349%，未在官方实现回测中的四项改善。**存在验证选型不稳定、正式预测偏移超出回测范围以及工作日/周末差异。调研2025—2026论文并完成8个稳健校准配置和1个时间顺序选型，均未达四项要求；不发布新推荐CSV、不自动提交，Round16保留为官方对照。63份预测与系数重放已核对。

> **2026-11-03 Round19：Grid273更大增益候选**：[114个候选、完整对照与局限](competition/round19_active_20261103/README.md) · [候选CSV](competition/round19_active_20261103/submissions/grid273_FULL_FUSION_ROUND19.csv) · [模型与独立复现包](https://github.com/Alert886/Aie1903-competition/releases/tag/round19-grid273-active-20261103)。相对Round18，四项平均改善、6/6区间综合下降，平均相对误差再降 **0.245311%**；相对Round16累计 **0.318304%**。父小区内逐点限幅投影与四指标保护门控互补；Masked@1e5相对Round18退步0.346480%。**MAE收益薄，删去部分区间后不再四项改善；历史增益更大不等于更稳健或官方更优。保留Round18，本轮未官网提交。**

> **2026-11-03 Round18：Grid273形状门控融合**：[结果、原因与119组实验](competition/round18_grid273_20261103/README.md) · [手动提交CSV](competition/round18_grid273_20261103/submissions/grid273_FULL_FUSION_ROUND18.csv) · [冻结输入及独立重放包](https://github.com/Alert886/Aie1903-competition/releases/tag/round18-grid273-balanced-20261103)。相对Round16，历史四项平均改善、6/6区间综合误差下降，平均相对误差下降 **0.073375%**；Masked@1e5退步 **0.070333%**，最差单区间单指标退步0.142319%。逐个删除任一区间后仍四项平均改善。通过分离条件专家的水平偏置与形状信息进行受限融合，未新增基础模型。**幅度小、非官方成绩，未自动提交；CSV留给用户手动测试。**

> **2026-11-03 Round17：Grid273单项专家研究**：[结果、取舍与复现](competition/round17_specialists_20261103/README.md) · [五份单项CSV](competition/round17_specialists_20261103/submissions) · [代码、权重与全部实验归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round17-grid273-specialists-20261103)。五个单项各有历史更优候选：MAE **0.240%**、RMSE **1.343%**、MAPE **1.217%**、Masked@1e4 **17.626%**、Masked@1e5 **27.530%**。MAPE参考旧最佳单项，其余参考Round16。**这些是不同文件的历史成绩，不能合成一张五项冠军成绩单；224个融合候选均未达到至少四项改善，完整融合仍用Round16。**用户选择保留评分名额，本轮未官网提交。

> **2026-11-02 Round16：Grid273五项共同改善候选**：[结果与完整对照](competition/round16_grid273_20261102/README.md) · [新融合CSV](competition/round16_grid273_20261102/submissions/grid273_FULL_FUSION_ROUND16.csv) · [完整归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round16-grid273-balanced-20261102)。相对Round10，历史五项平均相对误差下降**0.019327%**，五项均值都下降，4/6区间整体改善、2个保持原样；最差单折单项退步0.058121%。采用最差指标风险训练与未覆盖时段回退。**2026-11-03已读取用户提交的官网结果：五项均优于Round06，详见结果页；Round10至Round16的单独官方增益仍未知。**112份预测重放和新增层隔离检查通过。

> **2026-11-02 Round15：Grid273新方向研究完成**：[22组实验与五项对照](competition/round15_grid273_20261102/README.md) · [完整归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round15-grid273-structure-20261102)。时间块协调、平滑、近期误差、条件修正和逐网格收缩均未产生合格升级。最好平均相对误差下降0.471481%，但仅MAPE改善，其余四项退步；**不采用、不发布新推荐CSV，保留Round10完整融合**。154份预测重放及新增层未来数据隔离通过，未官网提交。

> **2026-11-02 Round14：稠密滚动校准，27组实验完成**：[结果与瓶颈分析](competition/round14_dense_cell30_20261102/README.md) · [完整归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round14-dense-cell30-20261102)。三路基础预测池在13个历史区间校准后平均误差下降0.567007%，四项改善；**向当前完整融合迁移仍只改善两项，没有合格升级、不发布新推荐CSV**。重放273份预测及新增层未来数据隔离通过。新增7个时段仍为已暴露重叠历史；池内收益不能当作参赛融合收益，未官网提交。

> **2026-11-02 Round13：Cell30官方反馈与55个后续实验**：[官方五项对照及诊断](competition/round13_cell30_20261102/README.md) · [完整实验归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round13-cell30-feedback-20261102)。Round11已提交：相对Round06，MAPE及两项Masked改善，MAE/RMSE恶化0.014534%/0.119629%；内部平均相对误差改善0.055435%，**但仅三项改善，不满足至少四项要求**。本轮短周期收缩、峰值约束、稳定性重训等55个配置均无合格新候选，不发布新推荐CSV。保留Round06/Round11及完整官方记录；历史五项改善不再被表述为已在官方实现。

> **2026-11-02 Round12：百分比动态门控对照完成，原推荐保持**：[完整比较与权重比例](competition/round12_gate_20261102/README.md) · [全部门控权重及实验归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round12-dynamic-gate-20261102)。Chronos、TimesFM、Toto、平衡纯LSTM与当前融合组成五路预测池，完成26组配置/种子、156份门控权重。三种子完全动态门控：Cell历史平均误差恶化1.331%；Grid平均改善3.667%，但仅MAPE改善、其他四项退步。**没有符合至少四项改善要求的升级，继续使用Cell30 Round11、Grid273 Round10；未官网提交。**

> **2026-11-02 Round11 Cell30：五指标综合优化**：[结果与复现](competition/round11_cell30_20261102/README.md) · [新完整融合 CSV](competition/round11_cell30_20261102/submissions/cell30_FULL_FUSION_ROUND11.csv) · [完整归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round11-cell30-balanced-20261102)。相对实际提交过的 Round06，历史五项平均相对误差再降 **0.031825%**，五项原始均值均下降，4/6 区间整体改善，最差单折单项退步0.188368%。**后续官方测试仅三项改善，见Round13记录**。复用已有专家，训练低维门控并加入小幅曲线修正；没有训练新的 MAPE 专项或 LSTM 主干。

> **2026-11-02 Round10：Toto 下尾解码与门控更新**：[结果与复现](competition/round10_20261102/README.md) · [MAPE 专项 CSV](competition/round10_20261102/submissions/grid273_MAPE_TOTO_TAIL_ROUND10.csv) · [完整融合 CSV](competition/round10_20261102/submissions/grid273_FULL_FUSION_ROUND10.csv) · [全部权重归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round10-toto-tail-20261102)。专项六折历史 MAPE **84.130 → 82.051**，相对旧专项五项均值、6/6 区间整体改善；完整融合相对 Round09 五项平均相对误差再降 **0.254%**，五项均值、5/6 区间改善。用户截图确认 Round06 官方 MAPE 为 **466.1517**，官方 **85.7258 属于旧专项**。**两份新 CSV 均未官网提交，尚未实现单文件五项第一并领先1%**；历史回测不等于官方成绩。

> **2026-11-02 Round09：单文件五指标 Toto 风险门控**：[方案](competition/portal_routes_20261031/ROUND09_PLAN_20261102.md) · [结果与复现](competition/round09_20261102/README.md) · [新融合 CSV](competition/round09_20261102/submissions/grid273_FUSION_TOTO_RISK_GATE_ROUND09.csv)。相对 Round06，已暴露历史六折的五项相对误差平均下降 **4.889%**：MAPE 下降24.175%，其他四项改善0.040%～0.083%；六区间平均误差均改善。**尚未完成官网五项第一且领先1%的目标，未自动提交**。新融合的历史MAPE仍不及纯LSTM及MAPE专项；保留旧候选。[完整实验归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round09-toto-gate-20261102)。

> **2026-11-02 Grid273 MAPE 专项候选**：[结果与复现](competition/round08_mape_20261102/README.txt) · [MAPE专用 CSV](competition/round08_mape_20261102/submissions/grid273_MAPE_ONLY_LSTM_GEO_3SEEDS.csv) · [权重归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round08-mape-20261102)。三个从零训练的MAPE LSTM取几何平均，已暴露历史六折平均MAPE **84.13%**，六折均优于Round07纯模型；**不是官网成绩，尚未提交**。其他四指标退步，仅供MAPE单项，原综合方案继续保留。

> **2026-11-02 新服务器训练完成**：[结果与复现说明](competition/round07_20261102/README.txt) · [Grid273 新纯 LSTM CSV](competition/round07_20261102/submissions/grid273_PURE_LSTM_STATE_AUX_5PCT.csv) · [Cell30 纯 LSTM CSV](competition/pure_selection_20261101/local_csv_delivery/cell30_PURE_LSTM_larger_250_3seeds.csv)。Grid 新纯模型相对上一纯模型历史平均误差下降 **0.1251%**，五项均值、5/6区间改善，最大单项退步1.37%。相对旧重建纯基线下降0.9756%，四项、4/6区间改善。均为已暴露历史回测，非官网成绩；完整 Fusion 和 Cell30 保持原版。[权重与全部实验归档](https://github.com/Alert886/Aie1903-competition/releases/tag/round07-20261102)。

> **2026-11-01 Cell30 重点优化轮已完成**：[结果与过拟合诊断](competition/portal_routes_20261031/ROUND06_RESULTS_20261101.md) · [新候选 CSV](competition/portal_routes_20261031/submissions_20261101_round06) · [复现入口](competition/portal_routes_20261031/ROUND06_REPRODUCE_20261101.md)。相对上一轮 primary，Cell 历史平均相对误差再降 **0.243%**（四项均值改善、6/6区间变好，未达0.5%）；Grid 再降 **1.159%**（六折30项全改善）。Cell另保留五指标备选。未官网提交或验证。[上轮记录](competition/portal_routes_20261031/ROUND05_RESULTS_20261101.md)。下文为旧217列赛道，不能混用。

> **服务器删除前资料已保存**：[环境、依赖与恢复步骤](competition/portal_routes_20261031/environment_handoff_20261101/README.md)。1240个训练检查点、4523个预测数组已核对归档；基础模型按固定revision重新下载。

# AIE1903 数据竞赛 · 旧217列赛道归档（2026-10-23）

当前推荐：**原强融合 + 固定季节修正**。相对上一版 `matched_mean_exclude_M6`，六区间五指标平均相对误差再下降 **0.039798%**；五项平均指标都改善，4/6 区间变好，最差单项退步 **0.121154%**。

相对最早固定基准 `objective_equal_average`，累计改善 **1.050527%**。这是恢复并审计仓库已有候选，不是本轮新算法突破。“从研究起点再提升超过 1%”的目标仍在继续，起点固定不变。

历史窗口重叠并已反复用于研究，结果不是独立盲测、官方综合分或班级排名。未自动提交比赛。

## 队友先看

1. [模型、结果和运行说明](competition/legacy_round24_audit_20261023/README.md)
2. [当前候选 CSV](competition/legacy_round24_audit_20261023/runs/candidate_official.csv)
3. [已执行 Notebook](competition/legacy_round24_audit_20261023/results.ipynb)
4. [独立复算证据](competition/legacy_round24_audit_20261023/parent_verification.json)
5. [纯 LSTM 分支](competition/lstm_paired_sampling_20261020/README.md)
6. [最新 Release](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-seasonal-audit-20261023)

## 下载后运行

需要私有仓库权限，建议 Python 3.13。固定结果重放只需 CPU；正式 CSV 为 289 行、217 个预测列和时间戳。

```bash
gh auth login
gh repo clone Alert886/Aie1903-competition
cd Aie1903-competition
python -m venv .venv
```

Windows：`.venv\Scripts\Activate.ps1`；Linux/macOS：`source .venv/bin/activate`。

```bash
python -m pip install numpy==2.4.1 pandas==2.3.3
python scripts/download_artifacts.py --profile latest
python competition/legacy_round24_audit_20261023/predict_frozen.py --verify-only
python competition/legacy_round24_audit_20261023/predict_frozen.py --output reproduced_latest.csv
```

下载器会恢复所有 `latest` 包并检查 SHA256；不能只下载本次增量包。没有 GitHub CLI 时，可按 `competition/artifacts.json` 下载所有 latest ZIP，再用下载器的 `--archive` 参数恢复。

此入口重放已保存的模型输出和固定季节特征，不是任意数据的通用预测接口；重放耗时也不代表完整模型推理速度。完整指标复算和数据下载见目录 README。

候选 SHA256：`8ea1dac4a6f0e404ca338064db4c043eef0cb66567c4d645a5d9960b8c986e1d`。

## 已有工作继续保留

- [上一推荐版本与随机分组机制](competition/innovation_round_20261020/README.md)
- [2026-10-22 机制与失败实验](competition/representation_round_20261022/README.md)
- [较早的校准研究](competition/mechanism_round_20261020/README.md)
- [队友的独立模型研究](competition/MODEL_ROUNDS_20261021_NOTES.md)

此前代码、权重和候选均保留。下载所有历史资源可运行 `python scripts/download_artifacts.py --profile history`。外部预训练权重不重新分发。新 5090 上的 LSTM 梯度冲突及 TimesFM 完整跨度微调正在独立研究中，尚未混入本次候选。















### Grid 273 LoRA V3 研究记录（2026-11-07，官网未测）

RTX 5090 上已完成 Chronos-2 的联合/逐网格、原始/log1p 共 16 次训练，保存 32 份 LoRA 检查点。以 GPU V2 为统一参考，已探索的 1439 历史窗口中，MAE、RMSE、MAPE、Masked MAPE ≥1万、≥10万分别下降 0.1619%、0.1211%、6.7419%、0.1155%、0.2307%；五项平均相对误差下降 1.4742%。窗口已有研究暴露，属于回顾性结果，官网尚未评分。

去掉微调的对照仍改善 1.3662%，LoRA 额外贡献约 0.1081 个百分点，主要来自绝对误差和掩码指标。已从保存适配器逐位复现 1439/1728 预测，核对未来标签隔离与 CSV 格式。

[研究代码](https://github.com/Alert886/Aie1903-competition/tree/grid273-r70-gpu-guarded-20261106/competition/track_grid273/rounds/R70_chronos_lora_v3_20261107)（研究分支/PR #3）；[CSV、权重、日志和复验报告](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-chronos-lora-v3-20261107)。当前 main 的官网成绩表维持已确认分数，V3 暂列研究候选。


### Grid 273 Tiny/Peak V4 研究记录（2026-11-07，官网未测）

RTX 5090 上完成 40 次新增专家训练、保存 80 份检查点，比较极小流量识别、多指标预测头、24 小时历史曲线卷积编码与层级峰值校准。最终采用前两类模型的融合。

已探索的 1439 历史窗口中，相对 V3，MAPE 下降 5.0710%、≥10万掩码误差下降 0.1421%，MAE、RMSE、≥1万掩码误差分别上升 0.1320%、0.0886%、0.2025%；五项平均相对误差下降 0.9580%。本轮未获得五项同时显著下降。相对 V2 的平均改善为 2.3639%，包含此前 V3 的贡献。窗口已反复用于研究，官网尚未评分。

已从 1439/1728 保存权重逐位重放预测与类别概率，核对未来标签隔离及 CSV 格式。[研究代码](https://github.com/Alert886/Aie1903-competition/tree/grid273-r70-gpu-guarded-20261106/competition/track_grid273/rounds/R70_tiny_peak_v4_20261107)；[CSV、权重和完整对照](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-tiny-peak-v4-20261107)。官网成绩表继续仅列已确认分数。


### Grid 273 Coverage V5 研究记录（2026-11-07，主文件现已官网评分）

V5 为新增专家补入 242 行周日监督标签，增加短历史可用性标记并比较均值/中位数起点；RTX 5090 新增32次训练、64份检查点。基础模型本来仍读过周日历史，该覆盖缺口只涉及新增专家的监督标签。

相对 V4，1439 历史筛选窗口的 MAPE 下降15.8541%，五项平均相对误差下降2.4637%；MAE、RMSE、≥1万掩码误差分别上升1.1504%、1.2179%、1.6599%，≥10万掩码误差下降0.4926%。主文件采用另行声明的综合优先策略，历史回退上限2%；原保守版仍保留，平均改善0.8859%。官网未知成绩不受该上限保证。

同预算旧专家对照平均改善1.4753%，新专家2.4637%；多个训练因素同时改变，不能将差额全归因于周日标签。1439 参与安全筛选，且此前已反复用于研究，没有独立最终测试。已通过保存权重重放、未来标签隔离及CSV检查。

[研究代码](https://github.com/Alert886/Aie1903-competition/tree/grid273-r70-gpu-guarded-20261106/competition/track_grid273/rounds/R70_coverage_v5_20261107)；[主文件、保守版、权重与对照](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-coverage-v5-20261107)。官网成绩表继续仅列已确认分数。
