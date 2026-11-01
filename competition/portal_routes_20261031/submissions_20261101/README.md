# 2026-11-01 研究候选（尚未官网评分）

|文件|历史平均改善|说明|
|---|---:|---|
|cell30_calendar_candidate.csv|0.056730%|相对最新anti_overfit候选，五项平均改善、6/6折改善|
|cell30_complementary_candidate.csv|0.142521%|同参考，四项平均改善、6/6折改善；RMSE平均退步0.028205%|
|grid273_complementary_rebuilt_reference_research.csv|0.238056%|仅相对新服务器重建参考，四项平均改善、4/6折改善；MAPE平均退步0.397955%|

没有达到新增1%目标，也没有保证官网改善。历史六折已被反复使用，尤其不能把文件名理解为消除了过拟合。优先五项全部改善时，Cell30选择calendar文件；其他两个为四项改善研究候选。旧提交保留，不自动提交或修改官网最终提交。

详细指标、来源路径与文件校验值见同目录 `*_candidate_summary.json`；完整讨论见上级 `ROUND_RESULTS_20261101.md`。
