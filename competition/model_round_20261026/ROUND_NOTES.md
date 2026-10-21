# model_round_20261026

新引进：TimeXer、TFT（都使用未来时刻），MOMENT-1-small 零样本和预测头微调，TabPFN-TS 本地模式。
融合权重只在 DEV 上从 0.02、0.05、0.08 里选。CONFIRM 盲测。底板是 `matched_mean_exclude_M6`。

| 专家 | DEV | CONFIRM | ALL_SIX | 过闸 |
|---|---:|---:|---:|:---:|
| timexer | -0.020% | 0.004% | -0.008% | 否 |
| tft | -0.038% | 0.010% | -0.014% | 否 |
| moment_zeroshot | -0.023% | 0.005% | -0.009% | 否 |
| moment_head | 0.001% | 0.012% | 0.006% | 否 |

没有方案同时过 DEV、CONFIRM、ALL_SIX。推荐 CSV 保持 `matched_mean_exclude_M6`。
