# model_round_20261029

基础对照：PathFM-300M、TimeBraid-2.5B、MOMENT-1-large。
融合权重只在 DEV 上从 0.02、0.05、0.08 里选。CONFIRM 盲测。底板是 `matched_mean_exclude_M6`。

| 专家 | DEV | CONFIRM | ALL_SIX | 过闸 |
|---|---:|---:|---:|:---:|
| timebraid | -0.020% | -0.008% | -0.014% | 否 |
| moment_large_zeroshot | -0.022% | 0.007% | -0.007% | 否 |
| moment_large_head | -0.003% | 0.012% | 0.004% | 否 |

没有方案同时过 DEV、CONFIRM、ALL_SIX。推荐 CSV 保持 `matched_mean_exclude_M6`。

`runs/pathfm_skip.json` 记录了没能产出全部起点预测的原因。
