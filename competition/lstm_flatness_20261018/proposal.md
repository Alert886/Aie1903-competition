# SAM / 固定权重轨迹平均：预注册提案

根代理已同意 36 个选型候选和 4 个仅诊断控制；GPU 仍待 CPU 检查通过后的独立令牌。

此前只读检索 15 个 lstm 目录的 Python、protocol JSON、README，没有 SAM/ASAM/SWA/EMA/AveragedModel 实验命中。旧预测集成不等于权重平均，先前冻结参数、损失及 Mixup 研究也没有改变这一点。

保持 normal、mq 两头既有多尺度 LSTM、宽度128、patch12、原始比赛数据和损失；全部随机初始化。三种训练轨迹是 AdamW、SAM rho=.02、SAM rho=.05，保持 lr=1e-4、weight_decay=.01、clip=1，恒定学习率，无数据增强。SAM第一梯度不裁剪，以全参数L2范数+1e-12确定扰动；第二次前反向采用同batch、同dropout。精确恢复原参数后才裁剪第二梯度并进行AdamW更新。

每条轨迹同时固定输出当前权重、EMA(.98，自第50更新初始化)、等权平均（第50、60、…更新）。后者是恒定学习率AdamW/SAM轨迹上的SWA式平均，没有论文的循环学习率或SGD声明。非浮点buffer复制最新状态，浮点参数/状态按相同公式平均；模型没有BatchNorm，因此不重算BN统计。检查点100和600：2头×3轨迹×3读出×2点=36候选。

每个头另外从随机权重训练 AdamW2x：每个宏步同batch、同dropout连续更新两次，原始权重100/600宏步共4行，仅用于同前反向次数诊断，不参与资格选择。主控制是同更新数AdamW；平均读出另与同轨迹当前权重对照，避免混淆扰动、训练预算和平均收益。

主参考仍是 ../lstm_refine_20261018/runs/cache_final/head09_alpha0p25；pure9和已发布hybrid只作独立评估。DEV=[720,864,1008]，CONF=[576,1152,1439]。要求平均相对误差<1−1e-8、≥4均值指标和≥2/3窗口改善、每折每指标≤1.02+1e-8，五均值优先。空冻结停止；至多两个合格候选再用固定三个种子和确认/全量数据，不重选。

主要依据：

- [SAM原论文](https://arxiv.org/abs/2010.01412)及[官方JAX实现](https://github.com/google-research/sam/blob/main/sam_jax/training_utils/flax_training.py)：参数邻域最坏损失的一阶近似；两次梯度共享PRNG。这里以AdamW作为基础优化器，无论文视觉任务效果外推保证。
- [SWA原论文](https://arxiv.org/abs/1803.05407)及[官方代码](https://github.com/timgaripov/swa)：权重轨迹平均的机制动机，不声称复制其SGD/学习率配方。
- [PyTorch2.11 AveragedModel](https://docs.pytorch.org/docs/2.11/generated/torch.optim.swa_utils.AveragedModel.html)：SWA/EMA实现参考；本轮独立实现固定更新公式及手算检查。
- [ASAM ICML论文](https://proceedings.mlr.press/v139/kwon21b.html)及[作者官方仓库](https://github.com/shi27feng/ASAM)：已调查，但自适应尺度会新增解释变量，本轮不扩入矩阵。

CPU检查不读DEV目标评分：rho=0与AdamW逐位相同、扰动方向/范数、参数精确恢复、同dropout/下一步随机流、EMA/SWA公式与计数、非浮点buffer、标签遮罩、前缀不变性、第289步、保存重载。预计GPU5–8分钟，阶段上限3600秒，未获得令牌不启动。
