# 基于历史形状的小区分组：未通过开发筛选

Toto 的 `series_ids` 决定哪些序列能相互进行变量注意力。本实验只修改这个分组，不改变预训练权重，也不使用预测起点之后的小区真值。

取预测前 576 点，对每个小区的 `log1p` 序列去均值并作 L2 归一化，再用 Ward 聚类分成 4 或 16 组。相同组大小的随机分组、全部联合和每小区单独成组作为控制。没有地理信息，因此这些组不是地理邻接图。

候选修正公式为：

```text
p = g + alpha * clip(g/(g+1e6) * (分组Toto - 联合Toto), -0.5*g, 0.5*g) + calibration*g
```

`g` 是本轮固定融合基准；alpha 限制在 [0, 0.6]，calibration 在 [-0.005, 0.005]。全部选择仅使用 720、864、1008 三个开发起点。

36 次拟合结束后，Ward 主方案未通过保留门槛，`runs/frozen.json` 为空。随机分组控制反而有小幅收益，由此提出后续假设，另登记在 `../foundation_subspace_20261020/`。不能把控制结果描述为 Ward 聚类有效。

`native.py` 生成原生分位数；`fit.py` 完成有限开发搜索；`../innovation_round_20261020/audit_interventions.py` 独立重算全部预测和指标。已验证未来替换、截断输入、组编号改名、其他组输入干预和权重重载：被检查预测均逐位一致。环境和权重版本见 `environment_gpu.json`、`protocol.json`。

运行路径为工程根目录；原生推理需要按 `../fusion_recovery_20261020/README.md` 恢复 Toto 和 CUDA 环境。已有输出不会被覆盖，复现实验应使用独立工程副本。

```bash
python foundation_groups_20261020/native.py
python foundation_groups_20261020/fit.py
```

参考：[Toto 官方实现](https://github.com/DataDog/toto)。本实验是对已有注意力分组接口的任务适配，不是新的基础模型。
