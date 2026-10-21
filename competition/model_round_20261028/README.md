# model_round_20261028

基础对照。只引入还没在这套数据上跑过、而且权重已经公开的大基础模型。

| 方案 | 类型 |
|---|---|
| Timestral-209M | 零样本。217 个小区联合预测，一次给出 289 步。已知协变量只用小时和星期 |

官方包只提供推理，没有微调接口。融合系数只在 DEV 上从 0.02、0.05、0.08 里选。CONFIRM 盲测。底板是 `matched_mean_exclude_M6`。过闸才替换推荐 CSV，并备份为 `candidate_official.before_20261028.csv`。

```powershell
python -u competition/model_round_20261028/run_all.py
```
