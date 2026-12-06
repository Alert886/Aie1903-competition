# 纯 LSTM：SAM 与固定权重轨迹平均

本轮已完成 **36 个开发候选＋4 个计算预算诊断控制**，冻结为空。没有升级既有纯模型或发布混合方案；按预登记规则未读取本轮确认区间、未增加种子、未训练正式 1728 起点模型，也未生成正式候选 CSV。

## 结果及其正确解释

三个开发起点为 720、864、1008。每项误差除以同窗口基准误差，五指标及三窗口等权平均；正收益表示相对误差下降。这是内部比较口径，不是官方综合分，也不是六折成绩。

本轮最接近既有最佳纯模型的是 **normal_sam005_swa50_step600**：normal 头，SAM 扰动半径 0.05，600 更新，50/60/…/600 步权重等权平均。

| 该候选的参考方案 | 平均误差下降 | 改善的指标均值 | 改善窗口 | 最坏单折单指标退步 |
|---|---:|---:|---:|---:|
| 当前最佳纯组合 bestpure | **−0.851984%** | 1/5 | 1/3 | 5.041963% |
| 较早 pure9 组合 | −0.433006% | 1/5 | 1/3 | 3.462811% |
| 已发布 hybrid | −7.860754% | 0/5 | 0/3 | 16.339405% |
| 同头、同 600 更新 AdamW | +4.586539% | 5/5 | 2/3 | 1.855078% |
| 同头、同 1200 前反向计算 AdamW2x | +2.354073% | 5/5 | 2/3 | 6.450540% |
| 同一 SAM 训练轨迹的第 600 步当前权重 | +3.239666% | 5/5 | 2/3 | 0.888020% |

因此，**减轻长训练退步的证据成立，但没有超过最佳纯组合**。相对 bestpure，该候选 MAPE 均值改善 3.045057%，MAE/RMSE/M3/M6 分别退步 1.149935%/1.370423%/3.457906%/1.326712%。不能将同更新或同计算预算控制上的收益写成对现有最佳方案的提升。

分位数头也呈现类似情况：`mq_sam005_swa50_step600` 比同更新 AdamW 好 4.070850%、比双更新控制好 4.362492%，但仍比 bestpure 差 1.504822%。所有 40 行、每项指标与窗口比值均保留；没有事后增加平均配方或挑种子。

## 研究依据与未重复性

只读检索了此前 15 个纯模型目录、203 个源码/协议/README 文件，未发现 SAM、ASAM、SWA、EMA、AveragedModel 等实验。旧预测组合不等于权重平均。扫描清单和三份官方实现的只读 SHA 在 `runs/research_record.json`。

- [SAM 原论文](https://arxiv.org/abs/2010.01412)及[官方实现](https://github.com/google-research/sam/blob/main/sam_jax/training_utils/flax_training.py)提供参数邻域最坏损失的一阶近似思路。
- [SWA 原论文](https://arxiv.org/abs/1803.05407)与[官方实现](https://github.com/timgaripov/swa)提供同一训练轨迹权重平均的机制；本轮没有使用其 SGD、循环/高学习率方案。
- [PyTorch 2.11 AveragedModel](https://docs.pytorch.org/docs/2.11/generated/torch.optim.swa_utils.AveragedModel.html)用于核对 EMA/SWA 的定义。本轮为独立固定公式实现。
- [ASAM ICML 论文](https://proceedings.mlr.press/v139/kwon21b.html)及[作者实现](https://github.com/shi27feng/ASAM)也已调查，但本轮没有加入自适应尺度，避免扩张矩阵。

这些论文主要在视觉数据上验证，本项目结果不由论文效果保证。没有直接测量损失地形几何，因此不声称已经证明找到更平坦的极小值。

## 固定配方与公平控制

仅比赛原始训练数据，所有模型从随机权重开始；不加载旧训练权重、外部预测、外部权重、教师或蒸馏信号。网络保持既有共享多尺度 LSTM，width128、patch12、过去可见跨小区相关特征；normal/mq 两头、原损失不变。

- 三种轨迹：AdamW、SAM rho=0.02、SAM rho=0.05。学习率恒定 1e-4，weight decay 0.01，FP32，无额外数据增强。
- SAM 第一梯度**不裁剪**，用全参数 L2 范数：`e = rho*g/(||g||₂+1e−12)`。两次前向、反向使用同批和同 dropout 随机状态。第二梯度计算完后先逐位恢复原参数，再将第二梯度裁剪到 1.0 并执行一次 AdamW；上升步不更新 Adam 状态。
- 三种读出：当前权重 raw；EMA(.98)；从第 50、60、…步采样的等权平均 swa50。后两种仅平均**同一初始化的同一训练轨迹**，不是平均不同随机种子的参数。
- EMA 从更新后第 50 步复制初始化，此后每步 `avg=.98*avg+.02*current`。100/600 时计数为 51/551。
- swa50 从第 50 步初始化，每 10 步 `avg+=(current−avg)/(count+1)`。100/600 时计数为 6/56。没有循环学习率，名称指 SWA 式算术平均，不是原论文训练配方复现。
- 浮点状态按上述公式；非浮点状态复制最新采样值。本模型没有 BatchNorm，无需重新估计 BN 统计。
- 检查点事先固定为 100/600 更新，2头×3轨迹×3读出×2点 = 36 个选型候选。
- 另有每头 AdamW2x：每宏步同批、同 dropout 连续做两次 AdamW 更新。100/600 宏步对应 200/1200 次更新和前反向，共 4 行**仅诊断**控制，不能进入冻结选择。与 SAM 相比前反向次数相同，但更新次数不同；与普通 AdamW 不能称同计算预算。

训练窗口及目标只到当前折起点前；归一化和损失尺度拟合训练前缀。每个滑窗季节信息只用其自身起点前历史。未来时钟是已知特征，未来流量标签遮罩；289 步的同钟点季节滞后不读取未知起点值。

## 冻结门槛与参考文件

DEV=[720,864,1008]，CONF=[576,1152,1439]。当前 bestpure 为主要门槛：平均误差比 `<1−1e−8`，至少四项指标均值及多数窗口改善超过 1e−8，每折每指标 `≤1.02+1e−8`；五项均值优先。最多冻两个不同预测，空冻结停止。

参考仅用于评分，不进入训练：

- bestpure：`../lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{origin}.npy`。
- pure9：`../lstm_accuracy_next/runs/final/ensemble/equal_average/{origin}.npy`。
- published_hybrid：`../foundation_gate_20261018/runs/final/load1000000_all_exclude_M6/{origin}.npy`。

这些历史窗口已曝光且重叠，不是盲测或三个独立样本。没有把 DEV 结果冒充确认结果。

## 验证、成本与文件入口

- `protocol.json`、`runs/registration.json`：评分前固定矩阵、源码/数据/参考哈希；注册源没有为打包而改写。
- `runs/cpu_checks.json`：rho=0 与 AdamW 连续三步逐位相同；同 dropout 及下一步随机状态；扰动范数、正常/异常路径参数精确恢复；EMA/SWA 手算及整数状态；标签遮罩、前缀、289 步及重载。SAM 二次函数检查损失 2.5→0.492890。
- `runs/all_dev_results.json`、`runs/all_comparisons.csv`：完整 40 行及全部六类参考。
- `runs/summary.json`、`runs/delivery_summary.json`：失败门槛与精简结论。
- `runs/frozen.json`：空冻结，诊断控制被排除。
- `runs/audit_cuda.json`：120 份权重重载及修改未来值后的预测全部一致，最大差 **0**；240 项指标比较重新计算通过。
- `runs/models/{head_method}/42/{origin}/{readout}_{step}.pt/.npy`：全部权重和预测，及对应 `complete.json`。
- `output/jupyter-notebook/flatness.ipynb`：已执行的结果分析、固定检查点曲线及预算控制解释。

本轮训练与 CUDA 审计共 **314.254234 秒（0.087293 GPU 小时）**。CPU 准备、文件同步不计入 GPU 阶段账本。GPU 已释放，不再运行本轮新配置。

## 如何运行

服务器环境 PyTorch 2.11.0+cu128 / RTX5090；完整依赖在 `requirements-training.txt`。关闭 TF32，cuDNN deterministic=True、benchmark=False；没有承诺跨设备、全部算子或重训逐位一致。固定权重在原 CUDA 环境已验证逐位一致，CPU 回放会报告实际数值差。

只读源码依赖：`../lstm_accuracy_next/accuracy.py`、`../lstm_pure_next/pure_lstm.py`、`../lstm_scratch/lstm_lab/core.py`。原始 CSV 由 `../lstm_scratch/data` 或 `AIE1903_DATA_DIR` 提供。训练不需要旧模型权重；评分需要上述九个 DEV 参考文件，哈希已锁定。

回放单个已保存权重：

```bash
python -B replay.py --config normal_sam005 --origin 720 --step 600 --readout swa50 --device cuda --output /tmp/flatness-replay.npy
python -B audit.py --device cpu
```

完整重训使用新的隔离目录，避免覆盖冻结证据：

```bash
python -B prepare_reproduction.py --project-dir /tmp/flatness-rerun-project
cd /tmp/flatness-rerun-project/lstm_flatness_20261018
python -B checks.py
python -B flatness.py screen
python -B evaluate.py select
python -B audit.py --device cuda
python -B summarize.py
```

隔离入口只复制固定源码、登记、授权记录、原始数据及评分参考，不复制训练权重或旧成绩。目录必须不存在。`delivery_manifest.json` 锁定全部交付文件；未知 `.!!!` 文件保留原处并排除打包。比赛提交与 GitHub 发布由主线程处理，本分支未自动执行。
