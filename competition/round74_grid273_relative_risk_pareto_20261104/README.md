# Rounds 71–74: Grid 273 Relative-Risk (MAPE / Masked>=1e4 / Masked>=1e5) Optimization & MAE/RMSE Protection

## 1. Official Baseline & New Target

- **Official R70 Score (`grid273_R70_SEVEN_FAMILY_GRAND_PARETO.csv`, `2026-11-04 11:01:57`)**:
  - `MAE = 127,380.5978` (vs R16 official `132,328.9740`, **`-3.739%`**)
  - `RMSE = 556,363.2156` (vs R16 official `569,812.2441`, **`-2.360%`**)
  - `MAPE = 580.2534`
  - `Masked >= 1e4 = 49.1858` (vs R16 official `50.0704`, **`-1.767%`**)
  - `Masked >= 1e5 = 41.3050` (vs R16 official `41.8986`, **`-1.417%`**)
- **Rounds 71–74 Objective**:
  - Relative to `R70_grand_pareto_5m` on the Sunday development holdout (`288 × 273`), achieve **`>= 1.5%` overall mean relative error reduction** and **`>= 3.0%` reduction on each of the last three relative metrics (`MAPE`, `Masked >= 1e4`, `Masked >= 1e5`)**, while keeping `MAE` and `RMSE` strictly non-degrading (`< 0%`).

## 2. Four-Stage Mechanism Design (`round74_grid273_relative_risk.py`)

1. **Ultra-High Peak (`> 2.5M`) Log + Asinh Harmonic Anchor**:
   - Diagnosed that `R70` under-predicts ultra-high peaks (`>= 5M`) by `-386,240`, whereas `0.50 * Fourier_log + 0.50 * Fourier_asinh` gated smoothly above `2.5M` reduces `MAE` by `-0.397%` and `RMSE` by `-0.970%` without perturbing relative metrics.
2. **5-Group Cell-Cross-Fitted Relative-Risk LightGBM Log-Ratio Tree**:
   - Trained strictly on completed past weekday blocks (`576, 865` for Sunday holdout; `336, 625, 1150, 1439` for formal `1728` export) with 5-group cell cross-fitting, optimizing `1/y`-weighted log-ratio residuals across `MAPE`, `Masked >= 1e4`, `Masked >= 1e5`, and `MAE`.
3. **Joint Empirical + Multi-Foundation Decile Probability Routing**:
   - Uses `j_1e4 = 0.5 * P_hist(Y >= 1e4) + 0.5 * P_deciles(Y >= 1e4)` and `j_1e5 = 0.5 * P_hist(Y >= 1e5) + 0.5 * P_deciles(Y >= 1e5)` to smoothly transition between the `>= 1e4` harmonic specialist (`0.65 * e_m1e4 + 0.35 * max(q30, 1e4)`) and the `>= 1e5` harmonic specialist (`0.55 * e_m1e5 + 0.45 * max(q30, 1e5)`).
4. **Guaranteed `>= 1e5` Quantile Gate (`q20 >= 60k`) & Micro-Flow (`< 6k`) MAPE Guard**:
   - When the 20th percentile of the 5-model ensemble exceeds `60,000`, `P(Y >= 1e5) = 97.8%`; applying a bounded harmonic pull in `60k..800k` reduces both `Masked >= 1e5` and `Masked >= 1e4` simultaneously.

## 3. Sunday Development Holdout Results vs `R70_grand_pareto_5m`

| Model | MAE (vs R70) | RMSE (vs R70) | MAPE (vs R70) | Masked >=1e4 (vs R70) | Masked >=1e5 (vs R70) | Mean Relative Reduction vs R70 | All 5 Improved | Last 3 Each >=3% |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `R70_grand_pareto_5m` | `120,686.18` (`0.000%`) | `477,184.93` (`0.000%`) | `753.8439` (`0.000%`) | `51.0902` (`0.000%`) | `41.7599` (`0.000%`) | `0.000%` | — | — |
| **`r74_pareto_balanced`** | **`120,493.05` (`-0.160%`)** | **`475,667.55` (`-0.318%`)** | **`662.9605` (`-12.056%`)** | **`49.5184` (`-3.077%`)** | **`40.3320` (`-3.419%`)** | **`-3.806%`** | **True (`5/5`)** | **True (`3/3 >= 3%`)** |
| **`r74_pareto_strong_m1e5`** | **`120,465.37` (`-0.183%`)** | **`475,568.54` (`-0.339%`)** | **`663.2823` (`-12.013%`)** | **`49.5553` (`-3.004%`)** | **`40.3329` (`-3.417%`)** | **`-3.791%`** | **True (`5/5`)** | **True (`3/3 >= 3%`)** |
| **`r74_pareto_strong_m1e4`** | **`120,465.40` (`-0.183%`)** | **`475,569.79` (`-0.338%`)** | **`663.1147` (`-12.036%`)** | **`49.5236` (`-3.066%`)** | **`40.3528` (`-3.370%`)** | **`-3.799%`** | **True (`5/5`)** | **True (`3/3 >= 3%`)** |

## 4. Exported Formal Competition CSVs (`origin=1728`, `289 × 274`)

1. `grid273_R74_RELATIVE_RISK_PARETO_BALANCED.csv` (`sha256 = 1ec7572e422b3852...`)
2. `grid273_R74_RELATIVE_RISK_STRONG_M1E5.csv` (`sha256 = d33a108f6a130c22...`)
3. `grid273_R74_RELATIVE_RISK_STRONG_M1E4.csv` (`sha256 = dcb0a03270ca5454...`)
