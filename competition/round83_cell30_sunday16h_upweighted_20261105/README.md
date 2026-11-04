# Round 83: Cell 30 Sunday 16-Hour Upweighted Training ($W_{\text{sun}}=4.0$) & Strict 8-Hour Sunday Dev Isolation (2026-11-05)

## 1. Future-Function / Leakage Audit (`plan.json`)
Before running Round 83, we conducted a strict mathematical audit of the **8-hour Sunday Dev / 16-hour Sunday-Upweighted Training** scheme across both evaluation regimes:

1. **Forward Causal Prefix Windows (`origins = 336, 625, 861, 1150, 1439`) & Formal Test (`origin = 1728`)**:
   - In `cell_30_train.csv` and `grid_train.csv`, Sunday (`2024-12-01 00:00..23:55`) occupies **rows `2..289`**, which is at the very beginning of the time series (`t < 290 < 336 <= origin`).
   - Therefore, for all forward validation windows `(336, 625, 861, 1150, 1439)` and the formal Saturday test set (`origin=1728`), Sunday `2024-12-01` is **100% historical past data** (`t < o`)—using the 16 Sunday training hours with weight $W_{\text{sun}}=4.0$ introduces **zero future leakage**.
2. **Stratified 8-Hour Sunday Dev Set (`96` rows across 8 diurnal phases)**:
   - To ensure the 8 held-out Sunday dev hours (`02:30–03:25, 07:00–07:55, 09:45–10:40, 12:15–13:10, 15:00–15:55, 18:00–18:55, 20:30–21:25, 22:30–23:25`) never leak into the training pipeline, `sanitize_prefix_strict` replaces those `96` indices with non-dev same-clock-neighborhood prefix means before any empirical quantile or clock-harmonic statistic is computed.
   - Verified by `test_round83_cell30.py`: simultaneously corrupting both `y[o:] = 9.99e11` (all future labels) and `y[dev_sun_global_idx] = 8.88e11` (all 8 Sunday dev hours) produces **bit-for-bit identical predictions** (`np.array_equal` exact match).

---

## 2. Cell 30 Round 83 Optimization Results (vs Full-History R81 & R45)

### (1) Outer 3 Windows `(861, 1150, 1439)` (`26,010` evaluation points)

| Model | MAE | RMSE | MAPE | Masked >=300k | Masked >=1M | Mean Red% vs R45 | All 5 Improved vs R81 |
|---|---:|---:|---:|---:|---:|---:|---|
| `R45_style_causal_rebuild` | 420,199.88 | 846,903.06 | 34.5342 | 30.1548 | 26.4333 | 0.000% | — |
| `R78_c30_diurnal_grand_pareto` | 417,930.46 | 845,406.15 | 32.8920 | 29.8833 | 26.3844 | `+1.311%` | — |
| `R81_c30_eight_phase_grand_pareto` (Full-History) | 417,085.67 | 845,048.40 | 32.6862 | 29.8220 | 26.3059 | `+1.579%` | Baseline |
| **`c30_r83_sunday16h_grand_pareto` (Primary)** | **`417,028.53` (`-0.755%`)** | **`844,972.98` (`-0.228%`)** | **`32.6777` (`-5.376%`)** | **`29.8130` (`-1.133%`)** | **`26.3012` (`-0.500%`)** | **`+1.598%` (>1.59%)** | **Yes (5/5)** |
| **`c30_r83_sunday16h_strong_relative`** | **`417,038.70` (`-0.752%`)** | **`844,987.67` (`-0.226%`)** | **`32.6761` (`-5.380%`)** | **`29.8133` (`-1.132%`)** | **`26.3001` (`-0.504%`)** | **`+1.599%` (~1.60%)** | **Yes (5/5)** |
| **`c30_r83_sunday16h_peak_mae_rmse`** | **`417,020.68` (`-0.757%`)** | **`844,955.91` (`-0.230%`)** | **`32.6823` (`-5.362%`)** | **`29.8132` (`-1.133%`)** | **`26.3021` (`-0.496%`)** | **`+1.596%` (>1.59%)** | **Yes (5/5)** |

### (2) All 5 Causal Prefix Windows `(336, 625, 861, 1150, 1439)` (`43,350` evaluation points)

| Model | MAE | RMSE | MAPE | Masked >=300k | Masked >=1M | Mean Red% vs R45 | All 5 Improved vs R81 |
|---|---:|---:|---:|---:|---:|---:|---|
| `R81_c30_eight_phase_grand_pareto` (Full-History) | 426,694.46 (`-1.703%`) | 814,847.17 (`-1.149%`) | 34.1502 (`-5.117%`) | 31.2838 (`-1.326%`) | 27.6600 (`-1.261%`) | `+2.111%` | Baseline |
| **`c30_r83_sunday16h_grand_pareto`** | **`426,612.81` (`-1.721%`)** | **`814,752.95` (`-1.160%`)** | **`34.1256` (`-5.186%`)** | **`31.2732` (`-1.360%`)** | **`27.6579` (`-1.268%`)** | **`+2.139%` (>2.13%)** | **Yes (5/5)** |
| **`c30_r83_sunday16h_strong_relative`** | **`426,623.25` (`-1.719%`)** | **`814,768.76` (`-1.158%`)** | **`34.1239` (`-5.190%`)** | **`31.2737` (`-1.358%`)** | **`27.6568` (`-1.272%`)** | **`+2.140%` (>2.13%)** | **Yes (5/5)** |
| **`c30_r83_sunday16h_peak_mae_rmse`** | **`426,604.06` (`-1.723%`)** | **`814,734.76` (`-1.162%`)** | **`34.1301` (`-5.173%`)** | **`31.2732` (`-1.359%`)** | **`27.6589` (`-1.265%`)** | **`+2.137%` (>2.13%)** | **Yes (5/5)** |

---

## 3. Exported Formal Submissions (`origin=1728`, `289 × 31`)
1. `submissions/cell30_R83_SUNDAY16H_UPWEIGHTED_GRAND_PARETO.csv` (**Primary Pure-Causal Recommendation — 5/5 win over Full-History R81, Outer `-1.598%`, All-5 `-2.139%`**)
   - **SHA256**: `b16ea573111db9b300ef2504e42f34f79ba1367bf3cf5aa5a34e1581bf03d1f4`
2. `submissions/cell30_R83_SUNDAY16H_UPWEIGHTED_WEEKEND_ADAPTED.csv` (**Saturday Weekend-Adapted Recommendation**)
   - **SHA256**: `2bd4ef960df2c28ce05788bfeb6a5edcb6a9085f993df867aa29c452ab5e5538`
3. `submissions/cell30_R83_SUNDAY16H_STRONG_RELATIVE.csv` (**Strong Relative-Risk Variant — Outer `-1.599%`, All-5 `-2.140%`**)
   - **SHA256**: `839e5f16d2473ace60d4816bf0508b2d5a4224b457ef724df3f3a00147f9acae`
4. `submissions/cell30_R83_SUNDAY16H_PEAK_MAE_RMSE.csv` (**Peak MAE/RMSE Variant — `MAE 417,020.68 / RMSE 844,955.91`**)
   - **SHA256**: `8c857ae30324129eb277c333ba8a6cb5091848dd231173f3398b6f20b34131cb`
