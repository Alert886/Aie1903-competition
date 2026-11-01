Round07 — 新服务器训练与筛选结果（2026-11-02）

本轮交付：Grid273 新纯 LSTM 组合。Cell30 和两个赛道的完整 Fusion 保留既有版本。
新模型没有使用预训练权重、外部训练数据、基础模型输出或蒸馏标签。
组合公式：0.95 × 最新三种子纯 LSTM + 0.025 × 新辅助任务 LSTM(seed42) + 0.025 × 新辅助任务 LSTM(seed1903)。
辅助任务预测零值/小正流量/正常/高流量状态；最终使用点预测头，非推理时的状态切换。
新成员固定使用250步检查点，配方在全量1728行训练前冻结。1000步训练过程中的其余检查点仅留作归档。

相对刚补训的三种子纯 LSTM：
五项相对误差均值下降0.125099%，5项均值改善，5/6区间改善。
MAE下降0.146468%，RMSE下降0.122722%，MAPE下降0.276743%，Masked@1e4下降0.006447%，Masked@1e5下降0.073115%。
最后一个历史区间平均退步0.264233%；最差单折单项退步1.370014%。
相对旧重建纯模型：平均下降0.975618%，4项均值、4/6区间改善；RMSE均值退步0.026255%，最差单项退步1.823047%。
旧重建参考并非10月31日官网提交的精确复现，不能把上述数字写成官网提升。
所有六个区间重叠且已反复用于选型；这不是独立盲测，不宣称统计显著，也没有提交官网。

本轮工作：
两个赛道分别训练状态辅助、状态双头模型，六折筛选；Grid再做保持最佳配置的控制/辅助任务配对实验，并复核第二个种子。
总计44次LSTM训练（含2次全量训练），108个保存检查点。另训练线性和小MLP的历史残差校正器。
首轮状态门控、全局混合、因果残差校正及向Fusion传递纯模型升级差值均未达到四指标且多数区间改善门槛。
失败结果均保留；不会把只改善MAPE导致的总均值下降当作合格升级。
配对单模型250步辅助任务只改善2项；组合的五项提升不能全部归因于辅助任务本身，模型平均和互补也发挥作用。

检查：未来数据修改不影响预测/特征；不可见标签不影响训练损失；第289步季节索引；小批量可学习；所有保存检查点重载预测一致；新校正器指标与官方定义一致。
CSV：289行、timestamp+273列，与模板时序和列序一致；有限非负无缺失，读回与冻结公式一致。

文件使用：
submissions/grid273_PURE_LSTM_STATE_AUX_5PCT.csv 可用于Grid273纯模型参赛。
submissions/grid273_summary.json 记录精确指标、配方、失败的Fusion传递实验。
现有Cell30纯模型继续使用 pure_selection_20261101/local_csv_delivery/cell30_PURE_LSTM_larger_250_3seeds.csv。
完整Fusion继续使用 portal_routes_20261031/submissions_20261101_round06/ 下的两个primary.csv。

恢复与复现：
解压round07_20261102.tar.gz，reference/与portal_routes_20261031/必须同级。
Python3.12、PyTorch2.11.0+cu130、NumPy2.4.1、Pandas2.3.3；完整依赖见requirements.txt。
设置 TRACK=grid273、OMP_NUM_THREADS=4、OPENBLAS_NUM_THREADS=4、CUBLAS_WORKSPACE_CONFIG=:4096:8。
进入portal_routes_20261031，运行 python round07_transfer_export.py --export 可用保存预测复核并重导出。
训练入口：python round07_matched_lstm.py --arm aux --seed 42 --origins 576,720,864,1008,1152,1439,1728；种子1903同理。
旧3种子模型的新增本机权重见pure_lstm_local_completed_20261102.tar.gz，旧服务器种子42见generalization-complete-20261101归档。
训练时只改独立输出目录，不覆盖旧实验或修改旧哈希。
