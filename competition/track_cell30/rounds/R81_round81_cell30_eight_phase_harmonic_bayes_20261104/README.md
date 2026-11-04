# Round 81: Cell 30 8-Phase Fine Diurnal Partition, 14-Model 33-Quantile Bayes Decision & Clock-Conditional Harmonic Hazard Gating (2026-11-04)

## 1. Research Plan (Registered in `plan.json` Before Execution)
Transferring the 8-phase diurnal partition, expanded specialist bank, 33-quantile Bayes decision, and clock-conditional harmonic gating from Grid 273 (`R79–R80`) to **Cell 30 (`30` parent cells)**:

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
2. **Dual-Regime 8-Phase Multi-Specialist Routing**:
   - **Sub-`1.15M` Backbone (`p_sub`)**: routes each of the 8 phases to its verified low-relative-error specialist blend (`Toto-2-1B log_joint_q50` at Dawn, `Toto-2-1B asinh_joint_q50` in Morning Rush & Late Morning, `R45_ref + TimesFM-3 raw_q50` at Noon, `R56 Fourier bridge + Timestral raw_q50` in Afternoon, `R56` in Evening Rush, `R64 Toto-2 bridge` in Evening, and `R56 + R60 GPU Pareto` in Late-Night Peak);
   - **Peak (`>=1.15M`) Specialist (`p_pk8`)**: routes each phase to its verified lowest-MAE/RMSE peak integral and cell-scale calibrated specialists (`Toto-2-1B log/asinh_joint_int` at Dawn `-25.8k RMSE`, `T0-gamma raw_q50 + Toto-2-1B raw_joint_int` in Morning Rush `-24.5k RMSE`, `Toto-2-1B raw_joint q50/int` in Late Morning `-15.3k RMSE`, `TimesFM-3 raw q50/int` at Noon `-16.3k RMSE`, `R61 cell-scale calibrated Pareto + R56` in Afternoon `-7.2k RMSE`, `R61 + TimesFM-3 log_int` in Evening Rush & Late-Night Peak `-15.9k to -19.1k RMSE`, and `R61 + R65_g61` in Evening).
3. **14-Model 33-Quantile Analytical $1/y$ Bayes Decision (`b_mape, b_300, b_1m`)**:
   - Integrates **14 representations across all 7 foundation families** (`Toto-2-1B` 4 reps, `Toto-2-22M` 2 reps, `T0-beta` 2 reps, `TimesFM-3` 3 reps, `Chronos-2`, `Timestral`, `T0-gamma`) on a dense 33-point quantile grid $u \in [0.10, 0.90]$ to compute the exact $1/y$-weighted conditional median for `MAPE`, `Masked >= 300k`, and `Masked >= 1M`.
4. **Clock-Conditional Harmonic Floor & Asymmetric `M300k / M1M / MAPE` Gating (`clock_hm`)**:
   - Computes clock-specific ($\pm 30\text{ min}$ window on historical prefix `y_prefix[:o]`) harmonic mean `clock_hm`:
     - Enforces an asymmetric upward cap (`up3_allow`) on `g_300_pure` so predictions are only pulled upward toward `>=300k` when both 20th-percentile `q33[4] >= 240k` and `clock_hm >= 220k` (preventing false-positive upward pulls on `<300k` cells);
     - Routes low-floor clocks (`clock_hm < 250k` and `p_low >= 0.24`) to `0.65 * b_mape + 0.35 * emp_mape`.

---

## 2. Benchmark Results (Outer 3 Windows `(861, 1150, 1439)` & All 5 Windows `(336..1439)`)

### (1) Outer 3 Windows `(861, 1150, 1439)` (`26,010` evaluation points)

| Model | MAE | RMSE | MAPE | Masked >=300k | Masked >=1M | Mean Red% vs R45 | Mean Red% vs R78 | All 5 Improved vs R78 | Win Counts |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `R45_style_causal_rebuild` | 420,199.88 | 846,903.06 | 34.5342 | 30.1548 | 26.4333 | 0.000% | — | — | `[0, 0, 0]` |
| `R78_c30_diurnal_grand_pareto` | 417,930.46 | 845,406.15 | 32.8920 | 29.8833 | 26.3844 | `+1.311%` | 0.000% | Baseline | `[5, 4, 4]` |
| **`c30_r81_eight_phase_grand_pareto` (Primary)** | **`417,085.67` (`-0.741%`)** | **`845,048.40` (`-0.219%`)** | **`32.6862` (`-5.351%`)** | **`29.8220` (`-1.103%`)** | **`26.3059` (`-0.482%`)** | **`+1.579%` (>1.5%)** | **`+0.275%`** | **Yes (5/5)** | **`[5, 4, 5]`** |
| **`c30_r81_eight_phase_ultra_relative`** | **`417,206.64` (`-0.712%`)** | **`845,190.17` (`-0.202%`)** | **`32.6721` (`-5.392%`)** | **`29.8263` (`-1.089%`)** | **`26.3008` (`-0.501%`)** | **`+1.579%` (>1.5%)** | **`+0.275%`** | **Yes (5/5)** | **`[5, 4, 5]`** |
| **`c30_r81_eight_phase_ultra_mae_rmse`** | **`416,967.47` (`-0.769%`)** | **`844,862.79` (`-0.241%`)** | **`32.7052` (`-5.296%`)** | **`29.8195` (`-1.112%`)** | **`26.3154` (`-0.446%`)** | **`+1.573%` (>1.5%)** | **`+0.267%`** | **Yes (5/5)** | **`[5, 5, 5]` (15/15)** |

### (2) All 5 Causal Prefix Windows `(336, 625, 861, 1150, 1439)` (`43,350` evaluation points)

| Model | MAE | RMSE | MAPE | Masked >=300k | Masked >=1M | Mean Red% vs R45 | Mean Red% vs R78 | All 5 Improved vs R78 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `R78_c30_diurnal_grand_pareto` | 427,787.46 (`-1.451%`) | 815,008.48 (`-1.129%`) | 34.4801 (`-4.201%`) | 31.4187 (`-0.901%`) | 27.7532 (`-0.928%`) | `+1.722%` | 0.000% | Baseline |
| **`c30_r81_eight_phase_grand_pareto`** | **`426,694.46` (`-1.703%`)** | **`814,847.17` (`-1.149%`)** | **`34.1502` (`-5.117%`)** | **`31.2838` (`-1.326%`)** | **`27.6600` (`-1.261%`)** | **`+2.111%` (>2.1%)** | **`+0.399%`** | **Yes (5/5)** |
| **`c30_r81_eight_phase_ultra_relative`** | **`426,827.20` (`-1.672%`)** | **`814,994.39` (`-1.131%`)** | **`34.1370` (`-5.154%`)** | **`31.2918` (`-1.301%`)** | **`27.6556` (`-1.277%`)** | **`+2.107%` (>2.1%)** | **`+0.395%`** | **Yes (5/5)** |
| **`c30_r81_eight_phase_ultra_mae_rmse`** | **`426,573.07` (`-1.730%`)** | **`814,653.12` (`-1.172%`)** | **`34.1702` (`-5.062%`)** | **`31.2795` (`-1.340%`)** | **`27.6705` (`-1.223%`)** | **`+2.106%` (>2.1%)** | **`+0.393%`** | **Yes (5/5)** |

---

## 3. Exported Formal Submissions (`origin=1728`, `289 × 31`)
1. `submissions/cell30_R81_EIGHT_PHASE_GRAND_PARETO.csv` (**Primary Pure-Causal Recommendation — Outer `+1.579%` vs R45 (`+0.275%` 5/5 vs R78), All-5 `+2.111%` vs R45**)
   - **SHA256**: `5ef29da2fc889069a3ffdf7141f250082068c324a460b47a4406e9fa0baaa12a`
2. `submissions/cell30_R81_EIGHT_PHASE_WEEKEND_ADAPTED.csv` (**Saturday Weekend-Adapted Recommendation — overlays R45 Saturday consensus delta**)
   - **SHA256**: `da614e414c71495dfd263bb06d6eb520810f30f4c45c50427f08e16bbbf3e26c`
3. `submissions/cell30_R81_EIGHT_PHASE_ULTRA_MAE_RMSE.csv` (**15/15 Every-Window-Every-Metric Winner (`[5, 5, 5]`) — `MAE 416,967.47 / RMSE 844,862.79`**)
   - **SHA256**: `8310454541099eacc540ba199c8044fb26825537c24e67969e3aa29873d7d156`
4. `submissions/cell30_R81_EIGHT_PHASE_ULTRA_RELATIVE.csv` (**Relative-Metrics Reinforced Variant — `MAPE 32.672 / M1M 26.301`**)
   - **SHA256**: `98862f5b219942d8b41a1dd20c0ecbdff2f76c74da35c2a659283795651ed52d`
