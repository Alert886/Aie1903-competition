# Round 77: Grid 273 Diurnal-Phase Conditioned 4-Zone Synthesis (Night Trough, Morning Rush, Midday & Evening Peak)

## 1. Diurnal Traffic Structure & Error Decomposition

Analyzing the 24-hour diurnal cycle across `grid_train.csv` (`1,728` steps × `273` grids) and our expert bank reveals strong, physically distinct regimes across time-of-day:

| Diurnal Period | Mean Flow | Median (`q50`) | 90th Pct (`q90`) | `P(0 < y < 1k)` | `P(y >= 1e4)` | `P(y >= 1e5)` | Best Peak Expert (`>=500k`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Night Trough (`00:00–05:55`)** | `310,111` | `1,406` | `466,732` | **`26.7%`** | `26.6%` | `12.7%` | `p_int` (`MAE 805k`, `RMSE 1,337k`) |
| **Morning Rush (`06:00–09:55`)** | `333,825` | `7,731` | `734,495` | `16.9%` | `45.4%` | `14.4%` | `pk350 + b + s_mae` (`ch_rmse` overshoots by `+118.9k`!) |
| **Midday (`10:00–16:55`)** | `588,650` | `17,319` | `2,000,435` | `8.2%` | `62.4%` | `18.5%` | `s_mae + pk350 + ch_mae + ch_rmse` |
| **Evening Peak (`17:00–21:55`)** | `751,123` | `22,808` | `2,499,518` | **`6.9%`** | **`67.2%`** | **`21.8%`** | `ch_rmse + ch_mae + p_int + s_mae` |
| **Late-Night Peak (`22:00–23:55`)** | `818,474` | `14,086` | `2,166,198` | `10.4%` | `56.9%` | `19.5%` | `ch_rmse + ch_mae + s_mae` (`MAE -95k` vs R70!) |

### Key Mechanism Insights:
1. **Morning Rush Overshoot Elimination (`06:00–09:55`)**:
   - In R76, applying the static peak blend (`0.25 * ch_rmse + 0.20 * ch_mae`) across all hours caused `+118,869` positive bias during the Morning Rush (`ch_rmse MAE = 585,427` vs `pk350 MAE = 523,611`).
   - Routing Morning Rush peaks to `0.45 * pk350 + 0.35 * b + 0.20 * s_mae` (zero `ch_rmse` overshoot) cuts Morning Rush MAE and RMSE simultaneously.
2. **Evening & Late-Night Peak Amplification (`17:00–23:55`)**:
   - Evening and Late-Night traffic has the highest `90th` percentile (`2.17M–2.50M`) and strong negative under-prediction in R70 (`bias = -519k` to `-752k`).
   - Routing Evening/Late-Night peaks to `0.20 * p_int + 0.20 * s_mae + 0.25 * ch_mae + 0.35 * ch_rmse` slashes peak MAE by `>60k` and RMSE by `>110k`.
3. **Night Trough Relative-Risk & Micro-Flow Protection (`00:00–05:55`)**:
   - Night median flow (`1,406`) is `16.2x` lower than Evening Peak (`22,808`), and tiny-flow risk (`0 < y < 1000`) is `26.7%` (`3.9x` higher).
   - Increasing the R75 Bayes relative-risk weight to `0.70` at night and amplifying the night micro-flow MAPE guard (`w_micro_diu = 0.90 + 0.04 * w_night`) improves all three relative metrics (`MAPE`, `Masked >= 1e4`, `Masked >= 1e5`) while keeping `s_mae` strictly gated above `120k` during daytime.

## 2. Benchmark Results (`origin=1439` Aligned Holdout & 6-Fold Verification)

| Model | MAE | RMSE | MAPE | Masked >=1e4 | Masked >=1e5 | `q90` (1439) | `q90` (1728 Export) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R16_official_baseline` | `123,898.09` | `565,055.14` | `477.91` | `48.97` | `38.08` | `808,026` | `880,770` |
| `R70_grand_pareto_5m` | `124,600.47` | `570,702.13` | `892.62` | `49.79` | `39.47` | `915,267` | `947,483` |
| `R75_grand_pareto_balanced` | `125,865.64` | `572,006.04` | `758.40` | `48.68` | `38.19` | `770,404` | `831,362` |
| `R76_grand_five_target` (static 4-zone) | `123,806.49` | `557,106.39` | `429.13` | `46.41` | `38.34` | `913,550` | `986,663` |
| **`r77_diurnal_grand_five_target` (5/5 vs R76)** | **`123,369.36`** | **`554,720.17`** | **`425.66`** | **`46.39`** | **`38.30`** | **`919,174`** | **`992,456`** |
| **`r77_diurnal_ultra_mae_rmse`** | **`123,311.31`** | **`554,207.86`** | **`429.31`** | **`46.43`** | **`38.43`** | **`921,576`** | **`995,382`** |
| **`r77_diurnal_ultra_relative` (5/5 vs R76)** | **`123,431.71`** | **`555,326.23`** | **`422.73`** | **`46.37`** | **`38.24`** | **`916,496`** | **`984,587`** |

- **All 5/5 Metrics Improved over Static R76**:
  - `r77_diurnal_grand_five_target` improves **all 5 metrics** over `R76_grand_five_target` (`MAE -437.13`, `RMSE -2,386.22`, `MAPE -3.47`, `M1e4 -0.028`, `M1e5 -0.040`), and improves over `R75` by **`MAE -2,496.28 (-1.98%)`**, **`RMSE -17,285.87 (-3.02%)`**, **`MAPE -332.74 (-43.87%)`**, and **`M1e4 -2.29 (-4.71%)`**.
  - Across all 6 historical origins `(576, 720, 864, 1008, 1152, 1439)`, replacing the static peak/micro weights with the 4-period diurnal partition improves **5/5 metrics** on the 6-fold mean (`all_five_improved_by_diurnal = True`).

## 3. Exported Formal Competition CSVs (`origin=1728`, `289 × 274`)

1. `grid273_R77_DIURNAL_FOUR_ZONE_GRAND.csv` (`sha256 = 3099ff88761ba88ff08ffde5c1c9b22d84aa1a0f5de4152a5c977b7561e61bf6`)
2. `grid273_R77_DIURNAL_ULTRA_MAE_RMSE.csv` (`sha256 = fa578ee606e8c833223ca071f0fc30de9f39a6f6b4b3867e36b328fc0be02bf1`)
3. `grid273_R77_DIURNAL_ULTRA_RELATIVE.csv` (`sha256 = a1577ea1a409f183d4de6e7c5a375966a3c637186a916455267a999235b7fb34`)
