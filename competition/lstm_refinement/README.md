# LSTM 第二轮定向优化

这是上一轮历史结果已公开之后进行的探索性优化。以三个开发折选型；1439 起点只用于冻结后重复历史回测，不能再称为盲测。官方隐藏测试仍未知。

新增 24 组配置重点比较：部分标签窗口、逆预测步覆盖加权、分位数 0.3/0.4/0.5/0.6、混合五指标损失、峰值/小区尺度/近期样本加权、同钟点历史轮廓、训练窗口步长、容量及正则化。各模型仍是随机初始化 LSTM，没有外部训练数据、预训练权重或教师预测。

部分窗口只读取截止时间之前的标签；未知标签由布尔掩码排除损失和梯度，逆覆盖权重防止短期预测因样本多而占据目标。样本重叠不等于独立信息量同比增加。

## 复现

使用同级 lstm_scratch 的数据、参考预测和已锁定环境，设置环境变量 AIE1903_BASE_PROJECT。AIE1903_PREVIOUS_PROJECT 指向同级 lstm_research。

    python -m unittest discover -s tests -v
    python -m research search --out runs/main
    python -m research stability --out runs/main
    python -m research freeze --out runs/main
    python -m research finalize --out runs/main
    python -m research verify --out runs/main

train/backtest/predict/benchmark 命令保留，具体参数见 --help。只能在开发折选训练轮数，全量重训采用开发折最佳轮数的中位数。训练使用同一个 48 GPU 小时总预算账本。

完整保留旧两轮目录和候选，不自动提交比赛。若新候选未在开发折改善，仍保留上一轮候选。所有已完成的已知标签窗口、训练配置、代码哈希、数据哈希、随机种子及学习曲线写入 runs。
\nrun_iteration.sh 和 continue_stability.sh 是本次服务器调度记录，含当次进程号。复现时使用上面的显式命令，不原样执行这两个调度脚本。\n
## 冻结前追加的训练强度对照

首批部分窗口配置在 1–2 轮达到开发最优后过拟合。新增窗口同时增加每轮更新次数，因此另外登记六组学习率/批大小对照，记录在 phase2_amendment.json 和 configs/phase2_matrix.json。它们属于看到首批开发结果后的自适应探索，不声称事先固定：

    python -m research search --out runs/phase2 --configs configs/phase2_matrix.json
    python -m research stability --out runs/main --extra runs/phase2

该步骤应放在 freeze 之前。最终候选在两阶段全部开发结果中统一选择。原来的 continue_stability.sh 已停止，continue_phase2.sh 是本次一次性的衔接记录，不作为可移植复现入口。

## 本轮完成结果

已完成 24 组初筛、6 组训练强度对照、前两配置的三个种子复验以及全量重训。最终选择两套训练配置、每套三个种子的等权平均；六个成员的 LSTM 结构相同。内部名称 two_structure_six_seed_mean 沿用了通用候选命名，不代表本轮采用了两种不同结构。

- 开发相对误差均值：1.037904 → 1.036576，改善约 0.13%。
- 重复历史回测：与原融合方案的差距由 8.01% 降到 5.20%；五项相对上一版 LSTM 均改善，MAPE/M3 略优于原融合，整体仍未胜出。
- 固定单模型、前三个种子平均、六模型平均，相对融合的误差比值均值分别约 1.07124、1.05685、1.05199。成员/子集仅供报告，未按重复历史结果重新选择主方案。
- 六模型完整任务中位耗时约 0.0866 秒，融合参考约 2.3405 秒。比上一版三模型 LSTM 更慢。
- 此轮新增约 0.518 GPU 小时，累计约 1.334 小时；未启用第二张卡。

先阅读 runs/main/reports/report.html 或 output/jupyter-notebook/refinement-results.ipynb。新主候选为 runs/main/candidate.csv，固定单模型为 candidate_seed42.csv。最终权重在 runs/main/final_models/1728/，0 至 5 分别是六个成员。旧候选保持原样，未提交比赛。

最终交付包根目录的 DELIVERY_MANIFEST.json 是本次完整清单；项目 runs 里的原始传输清单保留了首次下载的记录。Python 环境和外部预训练权重不在交付包内，使用前两轮已锁定环境和下载说明。
