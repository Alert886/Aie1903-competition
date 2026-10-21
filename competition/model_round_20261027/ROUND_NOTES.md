# model_round_20261027

基础对照：N-BEATS、TimesNet 从零训练，Lag-Llama 零样本并滚动到 289 步。
融合权重只在 DEV 上从 0.02、0.05、0.08 里选。CONFIRM 盲测。底板是 `matched_mean_exclude_M6`。

| 专家 | DEV | CONFIRM | ALL_SIX | 过闸 |
|---|---:|---:|---:|:---:|
| nbeats | -0.009% | 0.015% | 0.003% | 否 |
| timesnet | -0.006% | 0.012% | 0.003% | 否 |
| lagllama | -0.010% | -0.044% | -0.027% | 否 |

没有方案同时过 DEV、CONFIRM、ALL_SIX。推荐 CSV 保持 `matched_mean_exclude_M6`。
