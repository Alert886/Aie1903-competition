# Round 75: Grid 273 10-Model 33-Point Bayes Decision, Consensus Peak Booster & Sub-1e5 Upward Bridge

## 1. Objective & Design Expansion

Building on `R70_grand_pareto_5m` (official scores: `MAE = 127,380.5978`, `RMSE = 556,363.2156`, `MAPE = 580.2534`, `Masked >= 1e4 = 49.1858`, `Masked >= 1e5 = 41.3050`) and `R74`, Round 75 broadens the optimization across four strictly causal mechanisms:

1. **10-Model 33-Point Composite Quantile Distribution & Closed-Form `1/y` Bayes Decisions**:
   - Integrates 10 diverse GPU foundation representations across `Toto-2-1B` (`asinh_joint`, `raw_joint`, `log_joint`, `asinh_uni`, `raw_uni`), `TimesFM-3` (`log`, `asinh`), `Chronos-2` (`raw`), `Toto-2-22M` (`log_joint`), and `T0-gamma` (`asinh`) interpolated onto a 33-point quantile grid `u in [0.10, 0.90]`.
   - Computes exact closed-form `1/y`-weighted medians `b4` (`Y >= 1e4`), `b5` (`Y >= 1e5`), and combined `bc`, eliminating the high-tail downward bias of static empirical floors.
2. **Consensus Peak Booster (`> 1.1M`)**:
   - Requires both the multi-family integral expectation (`TimesFM_log + Chronos_raw + Toto1B_log_joint + Toto1B_asinh_joint`) and causal `log + asinh` Fourier harmonics to agree on an upward peak (`p_int > p_r70` and `p_four > p_r70`) before boosting, tripling Sunday RMSE reduction (`-0.318% -> -0.968%`) while protecting forward weekday windows.
3. **Sub-`1e5` Upward Peak Rescue Bridge (`[1.5e4, 1.15e5]`)**:
   - Diagnosed that `20.7%` of true `y >= 1e5` points occur when `p_r70 < 60,000` (contributing `17.6` percentage points of `Masked >= 1e5` error). When `j_1e5 >= 0.25` in `[1.5e4, 1.15e5]`, a bounded upward bridge toward `0.45 * emp_m1e5 + 0.55 * max(q60, 1e5)` reduces `Masked >= 1e5` and `MAE` simultaneously.
4. **5-Group Cell-Cross-Fitted Relative-Risk LightGBM Tree & Dual-Protocol Protection (`r75_dual_all5_protected`)**:
   - Provides both high-gain relative-risk Pareto candidates (`r75_grand_pareto_balanced`, `r75_strong_relative_risk`) and a dual-protocol protected candidate (`r75_dual_all5_protected`) that improves all 5/5 metrics on **both** the Sunday holdout and the pooled forward weekday windows `(861, 1150, 1439)`.

## 2. Sunday Development Holdout Results (`288 × 273`) vs `R70_grand_pareto_5m`

| Model | MAE (vs R70) | RMSE (vs R70) | MAPE (vs R70) | Masked >=1e4 (vs R70) | Masked >=1e5 (vs R70) | Mean Relative Reduction | All 5 Improved | Last 3 Each >=3% |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `R70_grand_pareto_5m` | `120,686.18` (`0.000%`) | `477,184.93` (`0.000%`) | `753.8439` (`0.000%`) | `51.0902` (`0.000%`) | `41.7599` (`0.000%`) | `0.000%` | — | — |
| `r74_pareto_balanced` (prev) | `120,493.05` (`-0.160%`) | `475,667.55` (`-0.318%`) | `662.9605` (`-12.056%`) | `49.5184` (`-3.077%`) | `40.3320` (`-3.419%`) | `-3.806%` | True (`5/5`) | True (`3/3`) |
| **`r75_grand_pareto_balanced`** | **`120,402.01` (`-0.235%`)** | **`472,563.70` (`-0.968%`)** | **`664.4832` (`-11.854%`)** | **`49.3952` (`-3.317%`)** | **`40.4364` (`-3.169%`)** | **`-3.909%`** | **True (`5/5`)** | **True (`3/3`)** |
| **`r75_strong_relative_risk`** | **`120,443.36` (`-0.201%`)** | **`473,454.16` (`-0.782%`)** | **`663.6862` (`-11.960%`)** | **`49.3198` (`-3.465%`)** | **`40.3621` (`-3.347%`)** | **`-3.951%`** | **True (`5/5`)** | **True (`3/3`)** |
| **`r75_dual_all5_protected`** | **`120,479.09` (`-0.172%`)** | **`472,097.44` (`-1.066%`)** | **`667.1548` (`-11.500%`)** | **`50.0348` (`-2.066%`)** | **`41.0241` (`-1.762%`)** | **`-3.313%`** | **True (`5/5`)** | False |

## 3. Forward Chronological Outer Windows `(861, 1150, 1439)` Pooled (`867 × 273`) vs `R70`

| Model | MAE vs R70 | RMSE vs R70 | MAPE vs R70 | Masked >=1e4 vs R70 | Masked >=1e5 vs R70 | Mean Relative Reduction | All 5 Improved |
|---|---:|---:|---:|---:|---:|---:|---|
| `r75_grand_pareto_balanced` | `+0.685%` | `+0.209%` | `-13.372%` | `-2.821%` | `-2.436%` | `-3.547%` | False (`3/5`) |
| `r75_strong_relative_risk` | `+0.820%` | `+0.390%` | `-13.666%` | `-2.903%` | `-2.529%` | `-3.578%` | False (`3/5`) |
| **`r75_dual_all5_protected`** | **`-0.066%`** | **`-0.602%`** | **`-9.970%`** | **`-1.939%`** | **`-1.444%`** | **`-2.804%`** | **True (`5/5`)** |

## 4. Exported Formal Competition CSVs (`origin=1728`, `289 × 274`)

1. `grid273_R75_BAYES_CONSENSUS_PARETO_BALANCED.csv` (`sha256 = 34ae672a5aeb73f14a56f759c1db5198791df37a1e8f7782e4fbdb5c6ba56cb1`)
2. `grid273_R75_BAYES_CONSENSUS_STRONG_RELATIVE.csv` (`sha256 = f3bb547fd84bdde2c31d19eb721cf73d60b8ab1120e374667754f47e6d687b6f`)
3. `grid273_R75_DUAL_ALL5_PROTECTED.csv` (`sha256 = f706d82bf4db8eb45b9b91b86d57c04724e1c4a0eb6985f66530ca32735ec16d`)
