# model_round_20261026

引进还没在这个仓库训过的模型和基础模型。

| 方案 | 类型 |
|---|---|
| TimeXer | 从零训练，历史 patch 对未来时刻做交叉注意力 |
| TFT | 从零训练，LSTM 解码已知的未来日历 |
| MOMENT-1-small 零样本 | `AutonLab/MOMENT-1-small`，512 上下文、64 步滚动到 289 |
| MOMENT-1-small 预测头 | 冻结编码器，只训预测头 300 步 |
| TabPFN-TS | 本地模式。没有 PriorLabs token 时不走云端 |

融合系数只在 DEV 上从 0.02、0.05、0.08 里选。CONFIRM 盲测。相对底板是 `matched_mean_exclude_M6`。三项都过闸才替换推荐 CSV，并备份为 `candidate_official.before_20261026.csv`。

```powershell
python -u competition/model_round_20261026/run_all.py
```
