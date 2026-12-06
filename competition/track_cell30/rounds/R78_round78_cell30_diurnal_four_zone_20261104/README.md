# Round 78: Cell 30 Diurnal-Phase Conditioned 4-Zone Synthesis & Multi-Family Relative-Risk Tree

## 1. Diurnal Traffic Structure & Mechanism Design for Cell 30

Analyzing the 24-hour diurnal cycle across `cell_30_train.csv` (`1,728` steps × `30` parent cells) reveals a strong tidal structure:

| Diurnal Period | Mean Flow | Median (`q50`) | 90th Pct (`q90`) | `P(y < 300k)` | `P(y >= 300k)` | `P(y >= 1M)` | Best Diurnal Backbone & Specialist |
|---|---:|---:|---:|---:|---:|---:|---|
| **Night Trough (`00:00–05:55`)** | `705,734` | **`395,767`** | `1,728,233` | **`41.7%`** | `58.3%` | `21.8%` | `0.60 * R64_br + 0.40 * R54` + Low-flow MAPE guard |
| **Morning Rush (`06:00–09:55`)** | `771,561` | `612,243` | `1,521,344` | `23.1%` | `76.9%` | `25.8%` | `0.65 * R64_br + 0.35 * R65_br` (zero `R64_g61` overshoot) |
| **Midday (`10:00–16:55`)** | `1,530,795` | `1,309,058` | `2,606,155` | `0.1%` | **`99.9%`** | `69.7%` | `0.55 * R64_br + 0.45 * R54` (sub-peak) + `R64_g61/R65_tb` (`>1.25M`) |
| **Evening & Late-Night Peak (`17:00–23:55`)** | `2,070,488` | **`1,788,000`** | **`3,600,000`** | **`0.0%–1.1%`** | **`98.9%–100%`** | **`83.2%–87.2%`** | `0.55 * R64_br + 0.45 * R56` (sub-peak) + `0.60 * R64_g61 + 0.40 * R65_tb` (`>1.25M`) |

### Four-Stage Mechanism Design (`round78_cell30_diurnal_four_zone.py`):
1. **Diurnal 4-Phase Backbone (`w_night, w_morn, w_mid, w_eve`) & Hard High-Peak Isolation (`> 1.65M`)**:
   - Eliminates Morning Rush (`06:00–09:55`) scale-calibration overshoot by routing Morning Rush to `R64_br + R65_br`, while concentrating `0.60 * R64_g61 + 0.40 * R65_tb` in Daytime/Evening peaks (`> 1.25M`) with a hard `hi_stop_1m = 0` cutoff above `1.65M`.
2. **5-Group Cell-Cross-Fitted Relative-Risk LightGBM Log-Ratio Tree**:
   - Trained strictly on completed past weekday blocks (`(336,)` for `861`; `(336, 625)` for `1150`; `(336, 625, 861)` for `1439`; `(336, 625, 1150, 1439)` for `1728`) with 5-group cell cross-fitting (`cell % 5`) and relative-risk weighting across `< 300k`, `>= 300k`, `>= 1M`, and `MAE`.
3. **Disjoint Zone `Masked >= 300k` (`[150k, 900k]`) & Zone `Masked >= 1M` (`[800k, 1.65M]`)**:
   - Combines clock-weighted empirical Bayes decisions (`r = 18, 36`) and an 8-model composite quantile ensemble (`Toto-2-1B raw/asinh/log joint`, `TimesFM-3 raw/log/asinh`, `T0-gamma log`, `Chronos-2 raw`).
4. **Night & Morning Low-Flow (`< 260k`) MAPE Guard**:
   - Smoothly routes low-flow predictions when `P_clock(Y < 220k) >= 0.32` toward `0.55 * emp_mape + 0.45 * q30`.

## 2. Benchmark Results vs `R45_style_causal_rebuild` & `R64 / R65`

### (1) Outer 3 Chronological Windows Pooled (`861, 1150, 1439`)

| Model | MAE (vs R45) | RMSE (vs R45) | MAPE (vs R45) | Masked >=300k (vs R45) | Masked >=1M (vs R45) | Mean Reduction vs R45 | All 5 Improved | Window Wins `(861,1150,1439)` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `R45_style_causal_rebuild` | `420,199.88` (`0.000%`) | `846,903.06` (`0.000%`) | `34.5342` (`0.000%`) | `30.1548` (`0.000%`) | `26.4333` (`0.000%`) | `0.000%` | — | `[0, 0, 0]` |
| `R64 toto2_r56_bridge` (prev best 5/5) | `417,789.56` (`-0.574%`) | `843,357.99` (`-0.419%`) | `33.6986` (`-2.420%`) | `30.1119` (`-0.142%`) | `26.3418` (`-0.346%`) | `-0.780%` | True (`5/5`) | `[4, 5, 4]` |
| `R65 grand_pareto_br_g60` | `417,823.45` (`-0.566%`) | `842,746.82` (`-0.491%`) | `33.8879` (`-1.872%`) | `30.1764` (`+0.072%`) | `26.3578` (`-0.286%`) | `-0.628%` | False (`4/5`) | `[4, 5, 4]` |
| **`c30_diurnal_grand_pareto`** | **`417,930.46` (`-0.540%`)** | **`845,406.15` (`-0.177%`)** | **`32.8920` (`-4.755%`)** | **`29.8833` (`-0.900%`)** | **`26.3844` (`-0.185%`)** | **`-1.311%`** | **True (`5/5`)** | **`[5, 4, 4]`** |
| **`c30_diurnal_strong_relative`** | **`418,010.66` (`-0.521%`)** | **`845,808.82` (`-0.129%`)** | **`32.8117` (`-4.988%`)** | **`29.8519` (`-1.004%`)** | **`26.3867` (`-0.176%`)** | **`-1.364%`** | **True (`5/5`)** | **`[5, 4, 4]`** |
| **`c30_diurnal_peak_mae_rmse`** | **`417,882.28` (`-0.552%`)** | **`844,833.93` (`-0.244%`)** | **`33.0503` (`-4.297%`)** | **`29.9343` (`-0.731%`)** | **`26.3850` (`-0.183%`)** | **`-1.201%`** | **True (`5/5`)** | **`[5, 5, 3]`** |

### (2) All 5 Causal Prefix Windows Pooled (`336, 625, 861, 1150, 1439` — `43,350` Forecast Points)

| Model | MAE Reduction vs R45 | RMSE Reduction vs R45 | MAPE Reduction vs R45 | Masked >=300k vs R45 | Masked >=1M vs R45 | 5-Metric Mean Reduction | All 5 Improved |
|---|---:|---:|---:|---:|---:|---:|---|
| `c30_diurnal_grand_pareto` | **`-1.451%`** (`427,787.46`) | **`-1.129%`** (`815,008.48`) | **`-4.201%`** (`34.4801`) | **`-0.901%`** (`31.4187`) | **`-0.928%`** (`27.7532`) | **`-1.722%` (>1.5% target)** | **True (`5/5`)** |
| `c30_diurnal_strong_relative` | **`-1.420%`** (`427,919.65`) | **`-1.076%`** (`815,451.07`) | **`-4.391%`** (`34.4117`) | **`-0.996%`** (`31.3886`) | **`-0.893%`** (`27.7631`) | **`-1.755%` (>1.5% target)** | **True (`5/5`)** |
| `c30_diurnal_peak_mae_rmse` | **`-1.480%`** (`427,662.09`) | **`-1.204%`** (`814,394.19`) | **`-3.829%`** (`34.6140`) | **`-0.751%`** (`31.4660`) | **`-0.962%`** (`27.7438`) | **`-1.645%` (>1.5% target)** | **True (`5/5`)** |

## 3. Exported Formal Competition CSVs (`origin=1728`, `289 × 31`)

1. `cell30_R78_DIURNAL_FOUR_ZONE_GRAND_PARETO.csv` (`sha256 = b77ee65c5bc7457a0983b5c1c970f80c24989a7074435d3b0b818eb4792ec8cd`)
2. `cell30_R78_DIURNAL_FOUR_ZONE_WEEKEND_ADAPTED.csv` (`sha256 = d76c049d0f0aaed530d6ca88f27857249642041df2ef4a0f8f7be7251500aa19`)
3. `cell30_R78_DIURNAL_STRONG_RELATIVE.csv` (`sha256 = 827fb0ee1861cbfb83783a9483b3bb116e20461b5cf811a79d16e595d6282a6f`)
4. `cell30_R78_DIURNAL_PEAK_MAE_RMSE.csv` (`sha256 = 6fa90f3f2580ded574919e9694f3d584e1b184a53430ab802fc1277399e63cb5`)
