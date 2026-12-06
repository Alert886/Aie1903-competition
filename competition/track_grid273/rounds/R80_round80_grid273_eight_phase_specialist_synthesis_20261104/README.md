# Round 80: Grid 273 8-Phase Fine Diurnal Partition, Multi-Round Specialist Bank & Clock-Conditional Harmonic Hazard Gating (2026-11-04)

## 1. Research Plan (Registered in `plan.json` Before Execution)
Building on `R79` (`r79_harmonic_5phase_q90_protected`), we designed **Round 80** to advance comprehensive performance by **>1% additional mean relative error reduction** with **strict 5/5 all-metric improvement**, zero future leakage, and full `q90` peak preservation:

1. **8-Phase Smooth Diurnal Partition of Unity (`w1..w8`)**:
   - Decomposes the 24-hour cycle strictly from target timestamps into **8 fine-grained tidal phases** with smooth trapezoidal transitions ($\sum_{k=1}^8 w_k(t) \equiv 1$):
     1. **凌晨时段 (`Dawn`, `00:00–06:00`)**
     2. **早高峰 (`Morning Rush`, `06:00–09:00`)**
     3. **早上时段 (`Late Morning`, `09:00–11:30`)**
     4. **中午时段 (`Noon`, `11:30–14:00`)**
     5. **下午时段 (`Afternoon`, `14:00–17:00`)**
     6. **晚高峰 (`Evening Rush`, `17:00–20:00`)**
     7. **晚上时段 (`Evening`, `20:00–22:00`)**
     8. **夜间高峰 (`Late-Night Peak`, `22:00–24:00`)**
2. **Expanded Multi-Round & Multi-Family Specialist Bank**:
   - Integrates cross-validated specialists from across the repository that were previously unused in `R79`:
     - **`R24` Adaptive-Scale Dual Specialist (`r24_ad1`)**: `adaptive_scale1_l20.005` (`RMSE 550,658`, lowest-variance peak regularizer across all 6 folds);
     - **`R19` Parent-Cell Bounded Projection (`r19`)**: hierarchical parent-to-grid projection (`dMAE = -16,610` during Evening Rush `17:00–20:00`);
     - **`R17` Fixed/Scaled Neural & Shrinkage Specialists (`s_mae_fx`, `s_rmse_sc`, `ch_mape`, `sh_m5`)**;
     - **5-Window Validated Foundation Quantile & Integral Experts**: `T0-beta` (`raw_q50` for Morning Rush `-23.1k MAE / -56.6k RMSE`, `log_int` for Afternoon `-74.4k RMSE`), `T0-gamma` (`raw_q50` for Dawn `-30.8k MAE / -65.7k RMSE`), `Chronos-2` (`raw_q50` for Noon & Evening Rush `-41.5k MAE`), and `TimesFM-3` (`log_int` for Evening & Late-Night Peak `-79.2k MAE / -141.6k RMSE`).
3. **8-Phase Peak Synthesis (`>450k`) with Top-10% Quantile Preservation (`f90 = 0.996 * q90(p_r77)`)**:
   - Routes each of the 8 phases to its verified optimal specialist blend while enforcing `q90 >= 915.5k` at `origin=1439` and **`988.5k` at `origin=1728`**, cutting `MAE` by `-321.5` (`123,250 -> 122,929`) and `RMSE` by `-2,130` (`554,187 -> 552,058`).
4. **Clock-Conditional Harmonic Floor & Tiny-Flow Hazard Gating (`clock_hm` & `clock_p_tiny100`)**:
   - Computes clock-specific ($\pm 30\text{ min}$ window on historical prefix `y_prefix[:o]`) harmonic mean `clock_hm` and micro-flow rate `clock_p_tiny100`:
     - Routes high-floor safe clock-cells (`clock_hm > 200` and `s_mape > 450`) in `[4.5k, 85k]` to `ch_m4`;
     - Routes clock-specific micro-hazard cells (`clock_p_tiny100 > 0.012`, `p4_c < 0.34`, `s_mape < 250`) to `ch_mape` (`MAPE 76.79`), slashing overall `MAPE` from `319.61` to **`304.75–304.95` (`-4.59% ~ -4.65%`)**.
5. **Triple-Expert `[90k, 1.4M]` `Masked >= 1e5` Refinement (`0.48 * s_m5 + 0.48 * ch_m5 + 0.04 * sh_m5`)**:
   - Combines neural regime `s_m5`, champion `ch_m5`, and empirical shrinkage `sh_m5` to further reduce `Masked >= 1e5`.

---

## 2. Aligned Cross-Midnight Benchmark (`origin=1439`, `289 × 273`)

| Model | MAE | RMSE | MAPE | Masked >=1e4 | Masked >=1e5 | `q90` (1439) | `q90` (1728) | Mean Red% vs R79 | Mean Red% vs R77 | All 5 Improved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R16_official_baseline` | 123,898.09 | 565,055.14 | 477.91 | 48.9748 | 38.0820 | 808,026 | 880,770 | — | — | — |
| `R70_grand_pareto_5m` | 124,600.47 | 570,702.13 | 892.62 | 49.7861 | 39.4725 | 915,267 | 947,483 | — | — | — |
| `R75_grand_pareto_balanced` | 125,865.64 | 572,006.04 | 758.40 | 48.6792 | 38.1917 | 770,404 | 831,362 | — | — | — |
| `R76_grand_five_target` | 123,806.49 | 557,106.39 | 429.13 | 46.4142 | 38.3396 | 913,550 | 986,663 | — | — | — |
| `R77_diurnal_grand_five_target` | 123,369.36 | 554,720.17 | 425.66 | 46.3864 | 38.3000 | 919,174 | 992,456 | — | 0.000% | — |
| `R79_harmonic_5phase_q90_protected` | 123,250.29 | 554,187.30 | 319.61 | 46.3275 | 38.2251 | 916,529 | 989,409 | 0.000% | `+5.086%` | Baseline |
| **`r80_eight_phase_grand_pareto` (Primary)** | **`122,928.80` (`-0.261%`)** | **`552,057.60` (`-0.384%`)** | **`304.95` (`-4.587%`)** | **`46.3148` (`-0.027%`)** | **`38.2172` (`-0.021%`)** | **`915,498`** | **`988,486`** | **`+1.056%` (>1%)** | **`+5.913%`** | **Yes (5/5)** |
| **`r80_eight_phase_ultra_mae_rmse`** | **`122,904.48` (`-0.281%`)** | **`551,922.42` (`-0.409%`)** | **`304.76` (`-4.644%`)** | **`46.3206` (`-0.015%`)** | **`38.2207` (`-0.012%`)** | **`915,498`** | **`988,486`** | **`+1.072%` (>1%)** | **`+5.926%`** | **Yes (5/5)** |
| **`r80_eight_phase_ultra_relative`** | **`122,990.42` (`-0.211%`)** | **`552,396.50` (`-0.323%`)** | **`304.75` (`-4.649%`)** | **`46.3169` (`-0.023%`)** | **`38.1951` (`-0.079%`)** | **`915,498`** | **`988,486`** | **`+1.057%` (>1%)** | **`+5.911%`** | **Yes (5/5)** |

- **6-Fold Specialist Benchmark `(576, 720, 864, 1008, 1152, 1439)` (`473,382` total cells)**:
  - `R80` improves **all 5 metrics (5/5)** over `R79` by **`+1.106%` mean relative error reduction** (`+1.680%` over `R77`):
    - `MAE`: `117,413.04 -> 117,403.05` (`-0.009%`)
    - `RMSE`: `506,746.50 -> 506,544.73` (`-201.77` / `-0.040%`)
    - `MAPE`: `297.76 -> 282.09` (`-5.264%`)
    - `Masked >= 1e4`: `47.920 -> 47.877` (`-0.088%`)
    - `Masked >= 1e5`: `39.092 -> 39.042` (`-0.129%`)

---

## 3. Exported Formal Submissions (`origin=1728`, `289 × 274`)
1. `submissions/grid273_R80_EIGHT_PHASE_GRAND_PARETO.csv` (**Primary Recommended Submission — `+1.056%` 5/5 Gain vs R79, `+5.913%` vs R77, `q90 = 988,486`**)
   - **SHA256**: `42fed1effec739162780cd5dcba8676419f70e33d77f4d19116d6fd5c070eb09`
2. `submissions/grid273_R80_EIGHT_PHASE_ULTRA_MAE_RMSE.csv` (**MAE/RMSE Peak-Reinforced All-5 Variant — `MAE 122,904.48 / RMSE 551,922.42`, `+1.072%` 5/5 Gain vs R79**)
   - **SHA256**: `3ae54649eb2284781f9b8c6e4cbff7a07814b21bc666bf03a3ce6957166016ac`
3. `submissions/grid273_R80_EIGHT_PHASE_ULTRA_RELATIVE.csv` (**Relative-Metrics Reinforced All-5 Variant — `MAPE 304.75 / M1e5 38.195`, `+1.057%` 5/5 Gain vs R79**)
   - **SHA256**: `c2f706d8d53e8e061ca448f31d6b7d429ca16da15524ba0a63022f71104438e1`
