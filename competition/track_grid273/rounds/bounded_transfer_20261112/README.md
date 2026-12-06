# Grid273 bounded transfer research, 2026-11-12

The deliverable is `grid273_GPU_GUARDED_BOUNDED_RESEARCH_20261112.csv`.
It is a new, small correction to the actual scored GPU Guarded forecast, not
an old submission renamed. It is **not an all-five performance-qualified
upgrade**, and no automatic official submission was made.

The user's latest Cell30 manual submission was verified on the authenticated
official history page. Its receipt is in `cell30_official_receipt.json`.
The modest historical pooled gains did not transfer one-for-one to Saturday.
This motivated using an actually scored Grid273 parent as the estimate anchor,
keeping residual changes bounded, and checking the incumbent before export.

## Experiments and selection

Plans were saved before each fit. Trial01 fit six coefficients against R70;
although pooled metrics improved against R70, it lost MAE and RMSE to GPU1 in
all three historical windows. It was rejected. Its evidence remains in the
top-level `validation.json` and `frozen_coefficients.json`.

Trial02 starts with the exact scored GPU1 forecast. Seven coefficients combine
bounded low-flow downward correction, empirical conditional-mask corrections,
causally trained mean/median heads, and small signed flow-level biases. It
fits only origins 861 and 1150, with separate non-degradation constraints for
each of the five metrics on each fitting window. Parameters were frozen before
the new candidate at origin 1439 was scored. The parent baseline metrics and
weekday labels were already read; 1439 was also exposed in earlier studies and
Trial01. This is a reused historical check, not a blind holdout.

Against GPU1, Trial02's descriptive three-window pooled reductions are MAE
0.081475%, RMSE 0.091548%, MAPE 4.738824%, masked >=1e4 **-0.005686%**, and
masked >=1e5 0.340010%. In the two fitting windows some absolute-metric
constraints bind at numerical equality; these are ties, not substantive gains.
Origin1439 masked >=1e4 regresses 0.233879%; the other four metrics improve.
No coefficients were tuned after observing this result. The candidate is kept
only as a small-RMSE-gain research test, not a promise of five new records.

## Labels and reproducibility

Only the existing 1438-row Monday-Friday `weekday_train.csv` is parsed for
labels. No new Sunday label read or evaluation is performed. The legacy R70,
GPU1 and cached experts inherit earlier protocol exposure; this is not a fully
Sunday-clean model trained from scratch. TimeGPT is excluded. Existing peak
heads' training metadata has maximum label timestamps strictly before each
forecast origin. Seed1903 and environment versions are recorded with hashes
in the frozen coefficients and validation reports.

The three 289-row windows are consecutive and disjoint. The pooled summary
includes fitting windows and does not establish Saturday transfer. The official
template starts 2024-12-06 23:50 and ends 2024-12-07 23:50. Grid273 ordinary
MAPE uses y>0; masked thresholds are y>=10000 and y>=100000.

For a fresh reproduction directory with source caches at the recorded paths:

```powershell
py -3.13 -X utf8 run.py
py -3.13 -X utf8 run.py --trial02
```

The script refuses to overwrite already frozen coefficient files. To audit
the existing output, use frozen predictions and source hashes instead of
rerunning fitting. CSV export uses the bundled spreadsheet artifact tool and
the official template; `record_result.py` verifies the saved CSV against the
frozen1728 array exactly. Estimates and official comparison values are kept in
`DELIVERY.json`, never in the submission CSV. The estimate is the scored GPU1
metric multiplied by the new/GPU1 pooled weekday ratio. Its sensitivity across
the three windows is not a confidence interval and is not an official score.

The live official history contained16 scored Grid273 submissions on2026-11-12.
The best MAE and RMSE come from different R70 submissions, the best ordinary
MAPE from the standalone LSTM, and both masked records from R75. Comparing a
new CSV with those five records does not compare it with a single existing CSV.
