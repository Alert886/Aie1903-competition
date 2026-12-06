# model_round_20261029

上一轮没有开跑的三个模型，这一轮按同一套规则各试一次。

| 方案 | 类型 |
|---|---|
| PathFM-300M | 查找公开权重。预测论文的权重尚未发布 |
| TimeBraid-2.5B | 零样本。单小区，上下文 512，一次预测 289 步 |
| MOMENT-1-large | 零样本，以及冻结编码器后微调预测头。上下文 512，原生 64 步滚动到 289 |

融合系数只在 DEV 上从 0.02、0.05、0.08 里选。CONFIRM 盲测。底板是 `matched_mean_exclude_M6`。过闸才替换推荐 CSV，并备份为 `candidate_official.before_20261029.csv`。

```powershell
python -u competition/model_round_20261029/run_all.py
```
