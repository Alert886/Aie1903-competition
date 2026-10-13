# 纯LSTM：中流量损失与稳健性

本轮只调整训练目标，保持上一轮三类 LSTM 主干与容量。全部模型从随机权重训练，仅用比赛原始 CSV；没有读取外部模型预测来训练或构造特征。

**结论：作为研究候选保留，不替换上一轮纯 LSTM：综合均值没有改善，且指标取舍明显。**

登记 **24 配方 × 4 检查点 × 3 开发起点**，每个预测头按 DEV 选一个配方，再以步长0.1搜索三个纯模型的内部权重，随后冻结才评其余三个历史起点。固定配方：point_balanced075_bias025@500, mq_balanced075_bias025@250, normal_balanced075_bias025@250；权重 **[0.4, 0.3, 0.3]**。种子42/1903/2026均按同配方训练；根联合实验使用seed42，种子均值单独报告。

最终三个种子平均，相对上一轮 `lstm_accuracy_next` 九网络组合，六区间平均误差改善 **-0.0371%**，改善 **4/6** 区间，五项均值全部改善：**否**；最差单项退步 **11.4337%**。正数是改善，负数是退步。相对更早旧纯三种子改善 **+1.3225%**，相对当前强融合 `asinh_c288_q35_mean` 的误差差距为 **+5.0332%**（负数代表纯模型更好）。固定seed42相对上一轮九网络的平均改善为 -0.4617%。

五指标六区间均值变化：MAE -2.1813%、RMSE -5.8815%、MAPE +7.9369%、M3 +2.4087%、M6 -2.4681%。

数值复现边界：36个相同配方随机重训对照中，只有3个满足原来的严格预测容差；配置级开发平均指标变化最大 0.2362%，单折单指标变化最大 4.2533%。cuDNN确定性设置不等于所有训练算子都确定；具体原因尚未证实。这里记录的是重新训练轨迹的变化，固定权重的重载一致性另外核验。小于这种观察到的控制漂移的收益不能单独宣称结构突破，仍需结合多种子和区间结果。

因此另行登记了冻结后匹配控制：同主干、同seed、同训练步数，但使用原始控制损失，覆盖六个历史起点与全量1728；固定混合权重也完全相同。新损失的最终三seed组合相对此匹配控制平均改善 **+1.1654%**，五项均值全改善为 **否**，改善 4/6 区间。配对结果只用于归因与稳定性，不重新选型；同seed仍不等于逐位确定。

开发矩阵中，96个单结构/检查点有 2 个平均误差改善，0 个五项均值全改善。全部失败结果保留，不根据确认区间再挑配方、轮数或种子。所有历史均已反复曝光且部分重叠，不是独立盲测，不能直接推断隐藏测试表现。

## 损失的直觉与边界

上一轮中流量30万–100万偏高，本轮尝试让这部分训练误差更有权重，同时限制组内平均偏差。每个窗口、小区、流量组独立按可见标签数归一化；空组跳过。真实流量组只用于训练损失与事后诊断，推理时不会看到未来真值，也不会据此选择模型。

令相对误差 r=(预测−真值)/真值。附加项为组内平均 rho(r) 加组内平均 r 的平方惩罚；尺度由该折训练期季节基线误差计算。比较绝对误差、q=.4非对称误差和平滑误差 sqrt(r²+0.1²)−0.1。非对称版本令同样大小的中流量高估承担更大损失，例如高估10%的附加未归一化代价0.12，而低估10%为0.08。平方偏差正则不是对每个误差取平方，也不保证所有指标的最优解。

8个配方：原始控制；中流量权重.25/.75/1.5；.75加.25偏差正则；.75非对称相对损失；.75平滑相对损失加.25偏差正则；.75低中高三组平衡加.25中流量偏差正则。每个配方分别用point、MQ、normal预测头。网络仍128维、同一历史LSTM与可见top8相关同伴，没有扩大容量。

结果分组诊断：中流量MAPE改善 +5.7505%，平均相对有符号偏差由 +2.4401% 变为 -0.6682%；高流量MAPE改善 -2.4681%，低流量RMSE改善 +33.2585%。这是对取舍的描述，不是确认后调参依据。

## 文件和复现

- `output/jupyter-notebook/pure-midband.ipynb`：已执行Notebook。
- `protocol.json`、`configs.json`、`runs/frozen.json`：登记矩阵、DEV冻结与候选排序、源码及预测哈希。
- `runs/summary.json`、`reports/metric_gains.csv`：三种子与均值的全部六区间结果。
- `reports/development_all.csv`、`runs/screening.json`：全部失败配置。
- `reports/slices.csv`：流量分组、预测跨度与偏差/M3/RMSE取舍。
- `runs/control_reproduction.json`：随机重训的原始损失控制与上一轮DEV预测比较，绝不用于训练。
- `reports/control_repeat.csv`、`runs/runtime_environment.json`：控制重训的逐折指标变化和训练运行设置，只读记录而未中途修改。
- `matched_control_protocol.json`、`runs/matched_controls.json`、`reports/matched_control_gains.csv`：冻结后匹配原始损失控制和逐折配对效果，包含所有失败结果。
- `runs/evaluator_restore_audit.json`：记录确认训练开始前，校验曾因评估脚本新增元数据字段而拒绝执行；已逐字节恢复冻结时的脚本，没有修改冻结、训练代码或选型。匹配控制登记哈希保存在该独立记录中。
- `runs/training_prefix_checks.json`、`runs/verification_*.json`、`runs/loss_checks_cpu.json`、`runs/reload.json`：全部训练张量前缀不变、遮罩外label无影响、空组安全、第289步及重载检查。
- `environment.json`、`delivery_manifest.json`：环境与白名单交付哈希。未知 `.!!!` 文件保留原处并排除交付；本轮GPU阶段记账 0.3961小时。

候选CSV：`runs/final/ensemble/equal_average/candidate.csv`；seed42为 `runs/final/ensemble/42/candidate.csv`。没有自动提交比赛。旧模型、冻结文件和候选未修改。

保持同级 `lstm_accuracy_next`、`lstm_pure_next`、`lstm_scratch` 与原始数据目录；只复用定义，不读取它们的权重来训练。模型源码/数据哈希参与安全加载校验。

```bash
python package.py verify
python predict.py --device cpu --output reconstructed.csv
python predict.py --device cuda --seed 42 --output reconstructed_seed42.csv
# 正确性会刷新日志；保留清单时先复制整个实验目录
python midband.py verify --device cpu
python check_training_prefix.py
# 随机重新训练固定矩阵；身份匹配的既有实验跳过
python midband.py screen
```

服务器目录 `/ai/aiaiai/aie1903-next-20261013/lstm_midband_next`，Python为父目录 `.venv/bin/python`。研究机制沿用上一轮记录中的 MQ-RNN / DeepAR / N-HiTS / StemGNN，仅使用标准结构和原始训练数据，不是论文或预训练权重复用。
