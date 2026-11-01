# 三次官网反馈与后续实验

来源：用户提供的全部提交截图。原始四位小数记录在 `official_scores_20261101.json`；运行 `python official_score_review.py` 可重算下表。正数为误差下降，单位为百分比。五项相对误差的平均是项目内部摘要，**不是官网综合分或排名**。

|赛道 / 对比|MAE|RMSE|MAPE|Masked MAPE低阈值|Masked MAPE高阈值|五项平均|改善项|
|---|---:|---:|---:|---:|---:|---:|---:|
|Cell30 第二次 / 第一次|0.2541|-0.4915|-1.1878|1.2078|1.3314|0.2228|3/5|
|Cell30 第三次 / 第一次|0.1050|0.0592|-0.2771|-0.0278|0.1759|0.0070|3/5|
|Grid273 第二次 / 第一次|-0.4040|-0.4400|6.8294|-0.6011|0.1411|1.1051|2/5|
|Grid273 第三次 / 第一次|0.2140|-0.0154|2.6813|0.2213|0.3238|0.6850|4/5|

第二次为 `final_fusion`，第三次为 `anti_overfit_fusion`。后一个名称只是版本标识，不是过拟合已解决的证明。

## 反馈说明了什么

- Grid第三次达到相对首次至少四项改善，RMSE退步仅0.0154%。第二次虽然内部平均改善超过1%，但三项退步，不能按用户验收条件称为成功。
- Cell第三次整体几乎持平，MAPE和低阈值Masked MAPE变差，未满足四项改善。需要降低相对误差，同时保留已有RMSE优势。
- 三个版本各有指标优势，没有某一个版本在所有五项上支配其他版本。截图不包含逐时刻、逐小区误差，不能直接定位到某一负荷段、周末或特定小区。
- 三次官网反馈已用于提出新研究方向；测试标签仍不可见，但不能把后续选择过程描述为完全未接触官网反馈的盲测。

## 新研究机制

### 分位数与不确定性修正

过去固定取Toto的q40/q50平均，所有流量一视同仁。新方案仅根据基准预测 `b` 决定点预测分位数：

`q(b) = 0.35 + 0.20 * b / (b + 高阈值)`。

低流量更重视相对误差，高流量适当提高分位数。随后根据模型分位区间宽度降权：

`可靠性权重 = 1 / (1 + (q70-q30) / max(b, 低阈值))`。

该权重只是模型分布宽度启发式，不声称为已校准的正确概率。仅读取模型预测；不在推理时读取真实负荷或官方掩码。先比较固定10%融合、区间降权和13步创新项平滑，再按现有25%融合上限复验；另有只根据过去可见误差拟合权重的方案。所有后续实验均注明探索性，未扫描大量权重追逐官网分数。

### 稳健自建LSTM

在严格确定性运行设置下，从随机权重重新训练匹配对照、SAM扰动训练和训练窗口风险正则三组。风险正则惩罚不同训练窗口损失的波动，检验能否降低对少数窗口的依赖；SAM检验较平坦的局部解是否更稳定。每组使用种子42和1903、250/500步检查点、六个历史起点及全量预测起点。

纯LSTM训练只读取公开原始数据，不读取基础模型预测或本目录的官网分数JSON。融合另行执行，固定小权重并保留原参考作为退路。没有把标准SAM或上述分位数决策称为发明新算法。

### 预测分布到五指标点决策

另试一个固定决策层：把Toto九个分位数近似当作预测分布，从该分布计算五项损失的期望，选择折中点预测。MAE和三项MAPE采用绝对误差，RMSE采用平方误差的局部替代；各项尺度与掩码比例只由起点之前的训练数据估计。通过48步二分求解一维凸目标，并用已知均值/中位数案例验证求解器。

这是预测分布的后处理，不是精确最小化官网五指标：九分位数遗漏尾部，RMSE用了近似，分布校准也可能不充分。Grid再对这两个点决策作固定等权平均；Cell仅对分布决策加上已有日历残差，均不搜索组合权重。

不同损失对应不同最优点预测的依据参见 [Gneiting, Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902)。SAM训练方法来自 [Foret et al., Sharpness-Aware Minimization](https://arxiv.org/abs/2010.01412)；论文的方法动机并不能保证在本数据上有效。

## 可复现入口

已有前一轮完整Release快照后，在独立进程中分别运行：

```bash
for TRACK in cell30 grid273; do
  export TRACK
  .venv/bin/python quantile_risk_round.py
  .venv/bin/python causal_risk_fusion.py
  .venv/bin/python distribution_decision_round.py
  .venv/bin/python paired_decision_fusion.py
  .venv/bin/python robust_lstm_round.py
  .venv/bin/python verify_feedback_round.py
  .venv/bin/python robust_lstm_bridge.py
  .venv_toto/bin/python full_context_expert_round.py
  .venv/bin/python export_feedback_candidates.py
done
```

本阶段结果位于各赛道 `quantile_risk_20261101`、`causal_risk_fusion_20261101` 和 `robust_lstm_20261101`。参考仍是第三次提交对应的候选；Cell30通过CSV重放容差，Grid273只能称相对重建参考，不能证明对原提交有相同幅度的增益。

完整结果和保留/拒绝结论见 `SCORE_FEEDBACK_RESULTS_20261101.md`。新Toto日历对照使用已安装的单独Toto环境，安装说明仍在 `REPRODUCE_20261101.md`。
