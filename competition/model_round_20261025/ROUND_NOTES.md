# model_round_20261025

新结构从零训练：TiDE、TimeMixer、FreTS、PatchTST。
新基础模型：Chronos-Bolt-small 的零样本、输出头微调、全量微调。
超参只在 DEV 上选，CONFIRM 盲测。对照底板是 `matched_mean_exclude_M6`。

| 专家 | DEV | CONFIRM | ALL_SIX | 过闸 |
|---|---:|---:|---:|:---:|
| tide | 0.014% | -0.007% | 0.003% | 否 |
| timemixer | -0.007% | 0.011% | 0.002% | 否 |
| frets | -0.002% | 0.012% | 0.005% | 否 |
| patchtst | -0.018% | -0.005% | -0.012% | 否 |
| bolt_zeroshot | -0.006% | -0.006% | -0.006% | 否 |
| bolt_head | -0.004% | -0.006% | -0.005% | 否 |
| bolt_full | -0.010% | -0.004% | -0.007% | 否 |

没有方案同时过 DEV、CONFIRM、ALL_SIX。推荐 CSV 保持 `matched_mean_exclude_M6`。
