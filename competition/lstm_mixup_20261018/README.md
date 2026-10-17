# 纯 LSTM：同时间原始轨迹混合增强

本轮没有产生可升级的候选。12 个结构 × 固定 100/300/1000 次更新，共 36 个 DEV 候选全部完成；`runs/frozen.json` 为空。按事先协议止于 DEV，未读取本轮 CONF、未增加种子、未训练正式 1728 起点模型，也未生成新的比赛候选 CSV。原有纯模型和发布融合默认均不变。

## 结论与比较口径

所有数字是三个开发窗口 720/864/1008 的五项相对误差等权平均。正收益表示误差下降；这些不是六折成绩或官方隐藏测试成绩。

| 诊断配置 | 对同头、同更新数 none 的收益 | 对当前最佳纯组合的收益 | 含义 |
|---|---:|---:|---|
| normal_similar08，100 更新 | +0.126669% | −0.786893% | 本轮总体最接近现有纯方案，仍不合格 |
| mq_similar02，1000 更新 | +1.907153% | −2.764408% | 五项均值、3/3 窗优于匹配控制；未超过最佳纯组合 |
| normal_similar02，1000 更新 | +1.216170% | −2.624247% | 五项均值、2/3 窗优于匹配控制；未超过最佳纯组合 |

本轮最接近现有纯方案的 `normal_similar08_step100`，相对当前 bestpure 仅 MAPE 均值改善 1.990981%；MAE/RMSE/M3/M6 分别恶化 1.371206%/2.029821%/1.335418%/1.189001%。只赢 1/3 窗，最坏单折单指标退步 5.216747%，因此没有放宽门槛。

同一个配置相对更早的 pure9 平均误差高 0.370887%，相对本轮锁定发布混合方案高 7.798118%。这三个基准不可互换：

- bestpure（主要门槛）：`../lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{origin}.npy`，先前纯内部 75/25 组合。
- pure9：`../lstm_accuracy_next/runs/final/ensemble/equal_average/{origin}.npy`，先前三头 × 三种子组合。
- published_hybrid（仅评分）：`../foundation_gate_20261018/runs/final/load1000000_all_exclude_M6/{origin}.npy`。

**可归因的发现**：弱强度、相似小区配对缓解了分位数和正态头长训练的退步，但没有解决与最佳纯组合之间的差距。随机配对在 1000 更新处令 point/mq/normal 相对各自 none 分别恶化约 4.833%/3.466%/1.857%；增强不是越强或越随机越好。现有证据来自单个选择种子和重叠历史窗口，不能据此断言机制在独立数据上有效。

上述两项长训练增强即使相对 none，也有单折单指标退步 3.866%/4.756%；五项均值改善并不等于每一个窗口的每项都改善。

## 实验做了什么

只使用比赛 1728×217 原始训练数据；每个模型从随机权重开始。共享 LSTM 编码器、既有多尺度模块和三种预测头保持不变，新增的是训练数据增强，不是借用外部模型预测或权重。

对同一绝对时间的两列原始流量做对称凸组合：

`x̃_i(t) = λ x_i(t) + (1−λ) x_j(t)`，
`x̃_j(t) = λ x_j(t) + (1−λ) x_i(t)`。

相同 λ 用于整条输入/标签轨迹及可学习身份嵌入。这保持非负和每时刻全网流量总和。之后重新计算 log1p、训练前缀归一化、季节基线和网络历史统计；不混合已经变换好的旧缓存。

- 三个头：point、mq（有序分位数）、normal。
- 四个配置：none、随机配对 Beta(0.2,0.2)、相似配对 Beta(0.2,0.2)、相似配对 Beta(0.8,0.8)。使用 `max(λ,1−λ)`。
- 相似配对只拟合本折可见前缀：log 历史相关系数 ≥0.5、中位流量比例 ≤2，从最近最多 8 个未配对小区中随机抽取。没有地理邻接假设。
- 每折 8 个固定合成面板；奇数步真实面板，偶数步轮换合成面板。none 始终真实。
- 同头四配方共享初始化、训练窗口采样、dropout 随机流、损失、优化器和更新预算；种子固定 42。
- 每个滑窗季节基线只读取其自身起点之前。全折前缀拟合邻居和归一化是训练数据处理，不使用 DEV/CONF 目标；训练标签超出折起点的部分一律遮罩。
- 第 289 步的同钟点原始季节值严格复用可见历史，不读取未知起点值。

选择条件使用统一比例容差 1e-8：平均比值 `<1−1e-8`、至少四项均值与多数窗口 `<1−1e-8`、每折每指标 `≤1.02+1e-8`；五项优先。最多冻两个，空冻结立即停止。无事后扩矩阵、头间权重搜索或择窗换模型。

## 先看哪些文件

1. `runs/summary.json` 和 `runs/all_comparisons.csv`：36 候选、四类对照、所有失败门槛。
2. `output/jupyter-notebook/mixup.ipynb`：已执行的 CPU 结果分析及训练步数曲线。
3. `protocol.json`、`runs/registration.json`、`runs/frozen.json`：矩阵、因果边界、源码/数据/基准哈希和停止决定。
4. `runs/cpu_verification.json`、`runs/cpu_extra_checks.json`、`runs/audit_cuda.json`：学习、梯度、遮罩、前缀、289 步及 108 个权重的重载校验。
5. `runs/models/{config}/42/{origin}/`：100/300/1000 更新的全部 `.pt`、`.npy`、训练日志和身份记录。
6. `runs/banks/{recipe}/42/{origin}/complete.json`：合成配对、系数、面板哈希；体积较大的 panel 张量不打包，可重建。

## 复现

训练环境是 RTX5090 / PyTorch 2.11.0+cu128，依赖记录在 `requirements-training.txt`。FP32、关闭 TF32、cuDNN deterministic=True、benchmark=False。没有承诺所有算子或跨平台重训逐位确定；已保存权重在原 CUDA 环境重载与原预测完全一致，108 次最大差 0。

本轮训练与 GPU 审计共计 413.202537 秒（0.114778 GPU 小时），见 `runs/budget.json`；CPU 缓存准备和同步不计入该 GPU 阶段账本。小批学习损失由 4.562766 降至 2.773715。Notebook 的 6 个代码单元已全部执行且无异常；一次 Windows CPU 回放与 CUDA 缓存最大绝对差为 22 个流量单位，已如实记录。

代码依赖三个只读旧源码：`../lstm_accuracy_next/accuracy.py`、`../lstm_pure_next/pure_lstm.py`、`../lstm_scratch/lstm_lab/core.py`。原始 CSV 位于 `../lstm_scratch/data`；也可用环境变量 `AIE1903_DATA_DIR` 指定。训练不需要旧模型权重或预测缓存；评分才需要上述三个基准的三个 DEV `.npy`（共九个，哈希已锁定）。

权重回放（会拒绝覆盖输出文件）：

```bash
python -B replay.py --config normal_similar08 --origin 720 --step 100 --device cuda --output /tmp/mixup-replay.npy
python -B audit.py --device cpu
```

CPU 回放允许不同内核带来的数值差，报告最大差；不要将 CPU 差值误称为权重不一致。

全量重跑须使用**新的项目目录**，避免覆盖已封存结果：

```bash
python -B prepare_reproduction.py --project-dir /tmp/mixup-rerun-project
cd /tmp/mixup-rerun-project/lstm_mixup_20261018
python -B mixup.py verify
python -B mixup.py prepare
python -B mixup.py screen --device cuda
python -B evaluate.py select
python -B audit.py --device cuda
python -B summarize.py
```

隔离入口仅复制必要原始数据、固定源码、登记及评分基准，不复制模型、增强面板或旧成绩；目录必须不存在。本轮正式注册及哈希不因重跑而改变。

## 修正、局限与来源

GPU 评分开始前有两次正确性修正，均保留原始快照：第一层零初始化预测头导致第一次反向时上游嵌入梯度为零，因此 CPU 检查调整为先更新一次再验证嵌入梯度；随后统一选择器的 1e-8 容差。算法、矩阵未因结果改变。见 `records/`、`runs/pre_gpu_correction.json`、`runs/tolerance_amendment.json`。缓存元数据迁移验证 84 个面板张量未改，见 `runs/cache_metadata_amendment.json`。

静态混合仅增加合成变化，没有增加独立自然日；历史窗口已曝光且重叠，不是盲测。本轮没有确认集成绩；不得将开发诊断、匹配控制收益或当前旧方案混写。

依据为 [Mixup 原论文](https://arxiv.org/abs/1710.09412)、[C-Mixup](https://arxiv.org/abs/2210.05775) 及其[官方实现](https://github.com/huaxiuyao/C-Mixup/blob/main/src/algorithm.py)、[Amazon 时间序列 Mixup 研究](https://www.amazon.science/publications/improving-time-series-forecasting-with-mixup-data-augmentation)。这些为方法动机；这里的历史相关配对不是 C-Mixup 的标签 KDE 复现，也不援引其理论保证。外部数据、权重、教师预测均未进入训练。

交付仅包含明确允许的代码、数据结果、权重和说明；未知 `.!!!` 文件保留原处、排除打包。未自动提交比赛或发布 GitHub。
