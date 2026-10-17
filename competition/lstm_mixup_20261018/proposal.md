# 同类小区原始轨迹 Mixup：预注册前的机制说明

本轮只训练纯LSTM，所有网络重新随机初始化，不使用外部模型权重、预测、教师或蒸馏。旧目录只读；GPU等待Time-MoE释放。

此前已试网络容量、季节/多尺度分解、不同训练目标、FreDF式频域损失、dropout/weight decay、遮挡预训练、参数冻结、Ridge及检索。本轮的新干预是原始小区轨迹的混合增强。

来源：

- [mixup: Beyond Empirical Risk Minimization, ICLR 2018](https://arxiv.org/abs/1710.09412)：输入与标签的凸组合。
- [C-Mixup, NeurIPS 2022](https://arxiv.org/abs/2210.05775)及[官方代码](https://github.com/huaxiuyao/C-Mixup/blob/main/src/algorithm.py)：回归中随机混合可能制造不合理标签，配对策略需要检验。该代码基于训练标签相似性；本方案改用本折可见历史相似性，不声称复现其算法或理论保证。
- [Improving Time Series Forecasting with Mixup Data Augmentation, 2023](https://www.amazon.science/publications/improving-time-series-forecasting-with-mixup-data-augmentation)：研究数值与类别嵌入混合，以及静态/动态、标签/损失混合；效果依赖数据。其Transformer实验不构成本LSTM必然受益的证据。

将同一绝对时间的小区i、j配成一对，整个本折训练前缀使用同一lambda：

`new_i(t)=lambda*x_i(t)+(1-lambda)*x_j(t)`，
`new_j(t)=lambda*x_j(t)+(1-lambda)*x_i(t)`。

相同系数覆盖输入、可见训练标签与身份embedding。对称配对保留每个历史时间点的全网流量总和。217列为奇数，未配对列保持原值。相似配对只在本折prefix拟合：优先中位水平相差不超过2倍、标准化log轨迹相关为正的近邻；不存在可用近邻则不混。无地理信息，因此不把这些对称关系称为地理邻接图。

每个增强设置固定8个合成面板，所有派生量在原始混合后重算：log1p、折前缀均值尺度、季节几何原型及全网历史统计。季节原型仍只使用每个内部滑窗起点之前的历史；网络统计只取该滑窗历史时间点。折级归一化及配对允许拟合整段训练prefix，与普通训练预处理一致；绝不使用验证起点及之后数值。所有训练窗口标签由同一fold mask过滤。

12配置=原pure9三个头（point/direct、mq/season、normal/season）×四设置：none、random Beta(.2,.2)、similar Beta(.2,.2)、similar Beta(.8,.8)。100/300/1000固定更新点，**36个DEV候选**，不追加内部融合或新权重搜索。偶数更新从8个固定合成面板循环取样，奇数更新用真实面板；none始终真实。所有分支使用相同初始化、窗口抽样、dropout随机流、批大小、优化器、损失及总更新数。

静态面板提高可重建性，但样本多样性有限。它是正则化，不增加真实独立日期，也不把合成标签称为新观测。

主比较为当前bestpure `lstm_refine_20261018/runs/cache_final/head09_alpha0p25`；pure9和发布hybrid `foundation_gate_20261018/runs/final/load1000000_all_exclude_M6`独立列出。另按相同头/种子/步数报告匹配none收益。>=4项平均改善、整体下降、多数DEV窗改善、最坏fold metric退步<=2%，5项优先；最多冻结2，空冻结停止。只在有合格冻结之后运行固定三种子与CONF/ALL7。所有窗口历史曝光，不称盲测。

代码完成后正式protocol登记准确的相似度、随机数、8面板系数、全部输入/源哈希和正确性检查，再等待GPU评分。
