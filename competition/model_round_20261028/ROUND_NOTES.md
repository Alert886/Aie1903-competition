# model_round_20261028

基础对照：Timestral-209M 零样本，217 个小区联合预测，一次给出 289 步。
融合权重只在 DEV 上从 0.02、0.05、0.08 里选。CONFIRM 盲测。底板是 `matched_mean_exclude_M6`。

| 专家 | DEV | CONFIRM | ALL_SIX | 过闸 |
|---|---:|---:|---:|:---:|
| timestral | -0.000% | 0.012% | 0.006% | 否 |

没有方案同时过 DEV、CONFIRM、ALL_SIX。推荐 CSV 保持 `matched_mean_exclude_M6`。
