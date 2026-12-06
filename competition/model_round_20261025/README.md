# model_round_20261025

没有复用已经训过的 Chronos-2、TimesFM、Moirai、Timer、DLinear、N-HiTS、iTransformer。

| 方案 | 类型 | 做法 |
|---|---|---|
| TiDE | 新结构，从零训练 | 残差 MLP，lookback 192，4000 步 |
| TimeMixer | 新结构，从零训练 | 三个尺度混合，不是 IBM TinyTimeMixer |
| FreTS | 新结构，从零训练 | 频域 MLP |
| PatchTST | 新结构，从零训练 | 通道独立 patch Transformer，不是 Granite 预训练权重 |
| Chronos-Bolt 零样本 | 新基础模型 | `amazon/chronos-bolt-small`，64 步滚动到 289 |
| Chronos-Bolt 输出头 | 新基础模型训练 | 只训输出头 500 步 |
| Chronos-Bolt 全量 | 新基础模型训练 | 全参数 500 步 |

每个起点只用该起点之前的前缀。融合系数只在 DEV（720、864、1008）上选，CONFIRM 盲测。相对底板是 GitHub 推荐 `matched_mean_exclude_M6`。三项都过闸才替换推荐 CSV，并先备份为 `candidate_official.before_20261025.csv`。

```powershell
python -u competition/model_round_20261025/run_all.py
```
