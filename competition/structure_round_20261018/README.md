# 季节差分、表格基础模型与 LSTM 训练实验

先看 `RESULTS.md` 的简明结论、`round_summary.json` 的精确记录和已执行的 `output/jupyter-notebook/structure-review.ipynb`。Notebook 解释算法直觉、对照实验与固定结果，只用 CPU，不会重新训练或提交比赛。

本轮包括三个独立方向：

| 目录 | 问题 | 固定比较范围 |
|---|---|---|
| `lstm_flatness_20261018` | 同一纯 LSTM 能否通过 SAM、EMA、轨迹权重平均改善？ | 36 个候选，4 个计算预算诊断控制 |
| `lstm_flatness_seeds_20261018` | 固定最佳单种子结构，匹配三种子预测平均后能否超过旧纯组合？ | 1 个候选及1个三种子普通训练控制，旧种子42复用，两新种子随机训练 |
| `foundation_difference_20261018` | 预测较前一天变化量是否优于预测原始流量？ | 6 个 Toto 专家及 1 个季节朴素对照，84 个组合拟合及 6 个校准控制 |
| `foundation_tabicl_20261018` | 表格基础模型能否提供不同的预测信息？ | 4 个 TabICL 专家、4 个同特征树模型，共48个组合拟合及6个校准控制 |
| `difference_actual_four_20261018` | 严格优化器保护线之外，实际四项改善提案是否有效？ | 1 个已算出的有限系数配方，无重新拟合，不声称优化收敛 |
| `tabicl_actual_four_20261018` | 同一实际改善规则用于表格分支是否有效？ | 只固定一个已有树模型提案；五项优先，无新拟合和新专家 |

保留标准是至少四项平均指标改善、整体平均下降、多数区间改善；五项改善优先，单个区间某项退步不超过2%（浮点比值容差1e-8）。混合模型同时与固定目标及本轮开始时的稳定发布版本比较。纯 LSTM 只根据最佳纯 LSTM 参考筛选，外部模型预测不参与它的训练和选择。

开发起点为720、864、1008，后续历史检验为576、1152、1439，正式候选起点1728。先冻结配方，才生成后续预测；开发未通过则停止该分支。六个历史区间已被多轮研究查看且互有重叠，不是独立盲测。

在仓库 `competition` 目录运行：

```bash
python structure_round_20261018/audit_pure.py
python structure_round_20261018/audit_seed_average.py
python foundation_difference_20261018/audit_difference.py
python difference_actual_four_20261018/audit.py
# TabICL 的独立审计入口见其 README
python structure_round_20261018/build_summary.py
python structure_round_20261018/build_report.py
```

先用仓库 `scripts/download_artifacts.py --profile latest` 恢复稳定预测；深入研究才需要可选的 `--profile history` 资源。训练权重和实验预测在 history 包，官方预训练权重按固定 revision 另行获取。默认候选是否变化以 `round_summary.json` 和仓库 `artifacts.json` 为准。

本轮未执行比赛提交。
