# 原融合方案 + 从零 LSTM

已经执行少量全局权重的预测层融合试验；不重训、不修改 LSTM，也不把预训练模型预测当作教师标签。

最新总览见 `summary.html` 和 `comparison.csv`。独立训练中的第四轮 LSTM 已在开发集选中；同一融合脚本在 `runs/v4` 仍选出 5% 权重，重复历史平均收益只有 **0.054%**，改善三项，MAE、MAPE 退步。独立 LSTM 在开发上的微小优势没有转化为更好的历史表现，两版融合都缺乏跨折一致性；不能据历史结果回选分支，也没有稳定提升的证据。完整最新过程见 `output/jupyter-notebook/hybrid-round4-results.ipynb`。

当前 `runs/v3` 使用上一版冻结六成员 LSTM。开发折总体均衡标准选出 **95% 原融合 + 5% LSTM（算术平均）**。重复历史回测相对对齐原基线平均改善约 **0.184%**；把同一权重直接用于引用任务里的 LoRA + 平滑修正方案，又比该方案改善约 **0.180%**，四项改善，MAE 退步约 **0.086%**。

但第二开发折只有一项改善，平均误差略增，**没有通过所有开发折的逐折均衡标准**。只保留实验候选，不替换旧候选、不宣称稳定收益。历史区间已曝光，官方隐藏测试未知。内部相对误差均值不是官方综合分；旧提交 CSV 的日历日校准与本次对齐基线不同，不能将这些数字当成旧提交与新提交的真实增益。

阅读已执行的 `output/jupyter-notebook/hybrid-results.ipynb` 或 `runs/v3/report.html`。候选为 `runs/v3/latest_plus_lstm_candidate.csv`；另一份 `original_plus_lstm_candidate.csv` 使用原对齐基线。未提交比赛。

补充比较 log-MSE、sqrt-pinball、asinh-pinball 三条训练分支与原六成员 LSTM，共 56 种混合。没有组合在三个开发折均满足平均改善、至少三项改善、单项退步不超过 2% 的更严格标准。因此停止该分支，未为这些组合追加种子或重复历史评分。登记和完整结果位于同级 `lstm_round4/runs/hybrid_diversity`，包括负面结果。

复现依赖同级 `lstm_scratch` 的数据和对齐预测、`lstm_refinement` 的冻结模型记录与开发预测，以及 `forecast/research_round5_20261012/extension` 的已核验 LoRA/平滑预测：

```bash
python blend.py --lstm-project ../lstm_refinement --out runs/reproduce
python report.py --out runs/reproduce --notebook output/jupyter-notebook/reproduce.ipynb
```

权重网格和筛选规则先登记，开发选型后写入冻结文件，再评分重复历史区间。更大权重虽然可能降低平均误差，却通常只改善两项，不符合用户五项均衡的偏好。引用任务的新方案没有这套协议全部三个开发起点的缓存，所以这里只检验冻结权重的迁移，不据此声称完成其全部开发验证。
