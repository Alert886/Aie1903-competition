# Round17：Grid273 单项专家及联合门控

目标：五个单项目标分别优化，再检验融合。以下均为已暴露、相互重叠的六折历史回测；没有自动提交，没有官方Round17分数。不能称为排行榜冠军。

|单项目标|此前对应参考|当前历史最小均值|逐折相对改善均值|改善区间|来源|
|---|---:|---:|---:|---:|---|
|MAE|117269.292226|116988.099270|+0.2400%|4/6|shrinkage/rmse|
|RMSE|509136.775497|501988.624237|+1.3434%|5/6|specialist_gate/rmse_fixed|
|MAPE|82.050637|81.034762|+1.2166%|5/6|shrinkage/mape|
|MAPE_ge_10000|48.439643|39.887680|+17.6259%|6/6|trees/masked1e4_leaves7|
|MAPE_ge_100000|38.747847|28.072837|+27.5298%|6/6|specialist_gate/masked1e5_regime_neural|

## 每份单项CSV的完整代价

下面每行对应同一个候选文件的历史五项均值；不能把各行最小值拼成一份完整融合的成绩。

|文件目标|MAE|RMSE|MAPE|Masked>=1e4|Masked>=1e5|
|---|---:|---:|---:|---:|---:|
|mae|116988.0993|504480.9026|784.2411|48.8843|39.0942|
|rmse|117897.5591|501988.6242|1251.3775|50.7324|39.8568|
|mape|139846.7496|583162.7038|81.0348|63.3358|44.5150|
|masked1e4|125566.8785|530387.0972|9469.8937|39.8877|39.4435|
|masked1e5|202029.5169|539007.0302|93459.9111|306.5378|28.0728|

MAPE参考为Round10已有最佳单项；其余为Round16完整融合。相对改善先逐折求比值再平均，因此不等于两列均值的直接比值。文件在submissions下，BEST标记仅表示本地候选集合内历史最优。

联合门控合格数：0/224。本轮尚无满足至少四项改善、多数区间改善、最差单折指标退步不超过2%的新完整融合；继续保留Round16。

## 主要结论与限制

- 两个阈值目标不应提前合并。独立目标与双阈值等权LSTM结果见lstm目录；相同网络结构并不能保证共同目标达到各单项最低。
- 阈值专家允许在所有位置输出不低于阈值的值；计分集合由真实值决定，这对该单项成立，但会在其他流量区间造成严重误差。
- 单项模型互补不等于可部署门控能够识别正确专家。joint_gate中的oracle_NOT_DEPLOYABLE只用于诊断上界，不用于任何CSV。
- 门控仅使用已成熟的旧起点预测和真值；重复时刻降权，未覆盖时钟位置回退。神经门控另有过去时间段验证，不使用本次外层目标选择每折权重。
- 各结构与超参数仍通过这六个已暴露区间筛选，可能过拟合；不作统计显著性或官方名次承诺。
- 本轮MAE最优来自RMSE专家与Round16各占一半，因此二者可以共享主要预测分支；MAPE与两个阈值目标仍分别保留。两个阈值专家的逐项最低点不能通过简单平均同时实现。
- 600步延长到1800步后，独立MAE/RMSE/MAPE/1e5 LSTM的历史目标均变差，只有1e4小幅改善；长训MAPE虽然单独变差，但与旧方案做小权重对数融合产生互补。
- 测试了目标匹配的加权经验决策、单项/双阈值LSTM、单项凸门控、残差树、固定比例收缩、时间跨度保护、神经门控、最差风险目标、过去风险反馈及低维固定适用性规则。
- 收缩比例和固定规则在这六折上筛选，属于探索性调参分；support目录的跨度保护是在首轮结果后追加的统一对照，不是新的独立验证。

## 复现

将本轮归档解压到competition目录，数据/代码/缓存路径保持相邻。CPU复算安装requirements.cpu.txt；GPU训练使用Python3.12与requirements.remote.lock.txt，PyTorch从官方cu130索引安装。归档自带prepared冻结预测，因此重放不需要下载原预训练模型。
为避免分发大量可立即重建的重复数组，归档省略support/fixed_controller的预测数组及神经门控逐点weights数组；保留结果记录、检查点及其他预测。先执行下面三个重建命令，再复算报告。不要运行prepare，除非另外恢复了Round09/10/16原始归档。
```text
python portal_routes_20261031/round17_specialists.py checks
python portal_routes_20261031/round17_support.py
python portal_routes_20261031/round17_fixed_controller.py
python portal_routes_20261031/round17_fixed_controller.py --soft
python portal_routes_20261031/round17_report.py
```

重新训练/研究示例（已有complete.json的LSTM运行会跳过；在独立解压目录移走对应lstm子目录后重训可保留原权重）：
```text
python portal_routes_20261031/round17_specialists.py empirical
python portal_routes_20261031/round17_specialists.py train --task mae --steps 600
python portal_routes_20261031/round17_gate.py --task masked1e5 --mode regime --neural
python portal_routes_20261031/round17_neural_gate.py --kind linear --budget 0.1 --robust
python portal_routes_20261031/round17_checks.py
python portal_routes_20261031/round17_checks.py --torch
```

理论参考：[Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902)。这是标准损失对齐与条件专家设计，不声称发明新算法。
