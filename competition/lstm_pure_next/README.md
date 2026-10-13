# 纯自建 LSTM 独立优化

本轮只用比赛原始训练 CSV，从随机权重训练共享 LSTM；没有预训练模型、外部模型预测、蒸馏或教师。独立试验12种配置、每种3个训练步数；随后根据开发集过拟合现象，单独登记前4种配置75/150/225步检查，共48个开发候选，最多冻结两种后才看确认区间。

选定 `direct_log_metric4_early@225`。相对旧纯 LSTM 单模型（`log_metric25`，300步，种子42）：开发区间平均改善 **-0.224%**，六区间平均改善 **0.194%**（负数表示退步）；相对更强的原融合仍有 **5.821%** 五项平均相对误差差距。每个区间五项都改善：**False**；每个区间至少四项改善：**False**。这是独立纯模型研究结果，不自动替换原融合。

六区间都曾被历史实验查看且有重叠，属于探索性历史回测，不能说盲测。结构及步数由开发区间固定，三种子验证不再重新挑选。完整指标包括各随机种子和等权种子平均，见 `runs/stability.json`、`reports/metric_gains.csv`。

## 文件与复现

- `pure_lstm.py`：独立模型、仅原始数据的特征/训练、预算与泄漏检查。
- `protocol.json`、`runs/frozen.json`：搜索范围、选择规则、数据与源码哈希。
- `runs/models/`：全部配置日志、预测及权重；种子42/1903/2026。
- `runs/final/42/candidate.csv`：选定纯模型候选，289行、217小区，尚未提交。
- `output/jupyter-notebook/pure-lstm.ipynb`：已执行分析 Notebook，只读结果。
- `environment.json`：运行版本；`runs/budget.json`：本轮独立GPU阶段计时。

依赖同级 `lstm_scratch/data/` 及其只读 Data/metrics 工具。评分另外依赖同级旧实验结果；预测/训练不会读取它们。服务器目录 `/ai/aiaiai/aie1903-next-20261013/lstm_pure_next`，Python为父目录 `.venv/bin/python`。

```bash
python predict_pure.py --device cuda --seed 42 --out my_pure_lstm.csv
python predict_pure.py --device cpu --seed 42 --out my_pure_lstm_cpu.csv
python pure_lstm.py verify
# 完整搜索会消耗GPU；已有完成记录且身份一致时跳过
python pure_lstm.py screen
```

原训练有cuDNN默认设置，详见 `runs/reload.json`。同设备重载通过数值容差；CPU/GPU会有正常浮点差异。纯模型推理中位数 **0.802ms**，仅模型前向及返回217×289结果，历史张量已驻留，不含文件读取/特征准备。GPU阶段累计 **0.0984小时**。

## 机制与实验解释

分段 LSTM 把连续6/12个五分钟采样拼成一个输入，缩短递归链；未来时钟和只由过去数据构造的季节轮廓引导分段输出。`direct` 仅去掉季节残差的加法，依然输入历史季节统计，并非“完全无季节”消融。季节第289步会重复第1步相位，取索引始终严格小于起点。

损失使用训练前缀季节误差归一化的五指标目标加pinball，尝试log/asinh、损失权重、容量、短窗、分辨率和残差。训练步数过多可能拟合少数日内样本的噪声，所以用冻结的开发步数，不能因看到确认误差而继续调参。

参考机制：[SegRNN](https://arxiv.org/abs/2308.11200)、[CycleNet](https://arxiv.org/abs/2409.18479)。本实现是独立机制改造，不宣称复现论文性能或发明LSTM算法。
