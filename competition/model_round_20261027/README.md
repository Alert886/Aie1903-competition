# model_round_20261027

基础对照，不重复已经测过的 Chronos、TimesFM、Moirai、Toto、MOMENT、TimeXer、TFT。

| 方案 | 类型 |
|---|---|
| N-BEATS | 从零训练。多项式趋势块加傅里叶季节块 |
| TimesNet | 从零训练。按主周期折成二维，再用卷积混合 |
| Lag-Llama | 零样本。原生 32 步，滚动到 289 |

融合系数只在 DEV 上从 0.02、0.05、0.08 里选。CONFIRM 盲测。底板是 `matched_mean_exclude_M6`。三项都过闸才替换推荐 CSV，并备份为 `candidate_official.before_20261027.csv`。

```powershell
python -u competition/model_round_20261027/run_all.py
```
