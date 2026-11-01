# 三次官网反馈后的候选（尚未提交官网）

|文件|历史平均改善|适用说明|
|---|---:|---|
|grid273_score_feedback_rebuilt_reference.csv|0.830702%|默认Grid研究版；六折30个指标全部改善|
|grid273_score_feedback_lstm_gain_rebuilt_reference.csv|1.259787%|Grid增益备选；五项均值改善、6/6区间改善，但相对上面版本四项均值回退|
|cell30_score_feedback_four_metrics.csv|0.423485%|Cell四项版；6/6区间改善，RMSE均值退步0.225093%|
|cell30_score_feedback_five_metrics.csv|0.056730%|Cell保守版；五项均值改善、6/6区间改善|

参考是第三次anti_overfit候选；Grid参考由新服务器重建，未精确恢复原权重。这些是历史回测增益，不是官网新增分数，也不能与三次官网增益直接相加。六折已被反复使用。

两个Grid文件都保留，**不把1.260%版自动覆盖0.831%版**。Cell优先五项均值都改善时使用five_metrics版本；four_metrics版本平均改善更大，但有RMSE退步。

每个CSV已检查289行、时间戳、列序、非负有限值和读回一致性。没有自动提交或改变官网最终提交。详细来源与指标见 `cell30_summary.json`、`grid273_summary.json` 和上级 `SCORE_FEEDBACK_RESULTS_20261101.md`。
