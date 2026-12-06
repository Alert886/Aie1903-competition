# 低容量纯 LSTM 定向优化

仅比赛原始训练CSV，从随机初始化训练LSTM。没有外部模型预测、预训练权重、教师或蒸馏；外部预测只出现在独立评分程序。

本轮登记10个配置×4个训练步数（75/150/300/600），开发区间选定 `smooth64_q45@150`，随后冻结两种配置并一次评估其余历史区间。仍有指标或区间取舍，不能宣称五项均衡提升。旧纯模型与融合默认方案均保持不变。

固定种子42：相对旧纯LSTM单模型六折平均误差下降 **0.3096%**，改善 **3/6** 区间；相对旧纯三种子均值改善 **-0.2833%**；相对上一轮纯单模型改善 **0.0886%**。负数表示退步。与原强融合fusion_frontier仍差 **5.7406%**。完整三个种子及种子平均见 `runs/summary.json`。

五指标的六折平均改善：MAE -0.5739%、RMSE -0.8334%、MAPE 2.0571%、M3 0.3059%、M6 0.5922%。最差单项退步 5.1947%，如超过2%旧护栏会明确保留为研究，不能掩盖。所有历史窗口反复曝光且重叠，不是独立盲测，隐藏测试未知。

## 实现与假设

采用32/64维单层共享LSTM。分段编码减少递归长度；平滑输出头只学习73个节点并插值到289步，试图减少噪声拟合。比较分位数.45/.50、增加MAE/RMSE损失权重、季节残差收缩/幅度约束、历史12/72步趋势。季节统计只取预测起点以前数据，289步同钟点索引有专门检查。

`configs.json` 是完整十项矩阵。`protocol.json` 在训练前登记；`runs/frozen.json` 记录开发选择、预测及源码哈希。不根据确认结果重选结构、步数或种子。确定性cuDNN、TF32关闭的设置同时用于训练和重载；不据此承诺跨不同硬件逐位一致。

开发实验观察：同为64维、q=.45、150步，分段输出相对旧纯模型退步约0.645%，平滑节点输出改善约0.331%。提高MAE/RMSE训练权重使开发RMSE略改善，但总体收益缩小到约0.168%。季节占比、约束残差和额外趋势未胜过上述主模型；150步后继续训练通常更差。它们支持“输出正则化和训练强度值得考虑”，并未证明可以同时解决所有负载与指标。

## 复现

保持同级 `lstm_pure_next/` 和 `lstm_scratch/`，仅复用前者原始数据Bank和后者Data/metrics工具；不加载其模型权重。依赖文件哈希也参与新权重身份校验。Python/PyTorch等版本见 `environment.json`。

```bash
# 只加载权重，不重新训练，输出路径必须尚不存在
python predict.py --device cuda --seed 42 --out my_pure.csv
python predict.py --device cpu --seed 42 --out my_pure_cpu.csv

# 小批量学习、泄漏边界、第289步、保存恢复
python refine.py verify --device cpu
python refine.py verify --device cuda

# GPU搜索，已有身份一致结果会跳过；不要改写冻结结果
python refine.py screen
python package.py verify
```

服务器目录 `/ai/aiaiai/aie1903-next-20261013/lstm_pure_refine`；Python为父目录 `.venv/bin/python`。候选CSV为 `runs/final/42/candidate.csv`，三种子均值另存 `runs/final/equal_average/candidate.csv`，均未提交比赛。

## 先看文件

- `output/jupyter-notebook/pure-refine.ipynb`：已执行、只读实验结果的Notebook。
- `reports/metric_gains.csv`：逐种子、逐区间、逐指标的误差变化。
- `runs/screening.json`：全部40个开发候选，含失败实验。
- `runs/stability.json`：三种子与等权平均的完整指标。
- `runs/reload.json`：七起点重载和前缀扰动检查，以及同步GPU测速。
- `runs/budget.json`：本轮独立GPU阶段记账 **0.0444小时**，未修改其他实验账本。

纯模型217×289推理中位数 **0.936ms**，历史张量已驻留GPU；不含加载、特征准备，不直接和包含这些步骤的完整融合计时比较。

参考机制：[SegRNN](https://arxiv.org/abs/2308.11200)、[N-HiTS](https://arxiv.org/abs/2201.12886)、[CycleNet](https://arxiv.org/abs/2409.18479)。这是独立机制改造，不是论文复现，也不宣称发明新的LSTM算法。
