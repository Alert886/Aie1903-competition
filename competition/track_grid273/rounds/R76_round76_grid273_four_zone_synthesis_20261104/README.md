# Round 76: Grid 273 Discrepancy Correction, 4-Zone Decoupled Specialist Routing & Five-Target Grand Synthesis

## 1. Root-Cause Diagnosis of Official vs. Local Discrepancy

Comparing the two official submissions on the Friday->Saturday test horizon (`origin=1728`):
- **R70 Official (`grid273_R70_SEVEN_FAMILY_GRAND_PARETO.csv`)**:
  `MAE = 127,380.5978`, `RMSE = 556,363.2156`, `MAPE = 580.2534`, `Masked >= 1e4 = 49.1858`, `Masked >= 1e5 = 41.3050`.
- **R75 Official (`grid273_R75_BAYES_CONSENSUS_PARETO_BALANCED.csv`)**:
  `MAE = 130,094.4316` (`+2,713.83`), `RMSE = 564,964.3570` (`+8,601.14`), `MAPE = 523.9867` (`-56.27 [-9.70%]`), `Masked >= 1e4 = 47.5835` (`-1.6023 [-3.26%]`), `Masked >= 1e5 = 40.5929` (`-0.7121 [-1.72%]`).

### Three Exact Causes of the Discrepancy:
1. **High-Tail Compression (`q90` Drop of `-116,121`)**:
   - In R75, setting `cap_hi = 1.35M` allowed the `1/y`-weighted relative-risk specialists and LightGBM log-ratio tree to pull predictions in `[500k, 1.5M]` down by `-110,021.6` (`-11.4%`) on average.
   - At `origin=1728`, R75's 90th percentile (`q90`) dropped from `947,483.3` (R70) to `831,362.0` (R75).
2. **Validation Domain Gap (Sunday vs. Friday->Saturday)**:
   - The Sunday holdout (`origin=1440`, Dec 1) has lower peak variance and no multi-hour high-flow crash anomalies.
   - The Friday night -> Saturday window (`origin=1439` and formal `origin=1728`) has both sharper peaks and sudden mid/high-flow drops (e.g. cell 149 dropping from `1.2M` to `299..2045`, which alone contributed `516.7` MAPE points to R70 at `1439`).
   - Evaluating R70 vs R75 on the aligned `origin=1439` window reproduces the exact official sign and magnitude: R75 improved the last three metrics (`MAPE 892.6 -> 758.4`, `M1e4 49.79 -> 48.68`, `M1e5 39.47 -> 38.19`), but degraded `MAE` (`124,600 -> 125,866`) and `RMSE` (`570,702 -> 572,006`).
3. **Omission of Round 17 Loss-Aligned Neural/Convex Specialists**:
   - R74–R75 only used empirical clock medians and GPU foundation quantiles, omitting Round 17's 3-seed log-ratio MAPE LSTM + Toto tail specialist (`s_mape`), neural regime specialists (`s_mae, s_m4, s_m5`), and log-normal tail-moment RMSE champion (`ch_rmse`).

## 2. Four-Zone Decoupled Specialist Synthesis (`round76_grid273_four_zone.py`)

1. **Zone 1 (`> 500k..800k` Hard Peak Isolation & Tail-Moment Champion)**:
   - Applies a hard cutoff `hi_stop = clip((8e5 - p_r70)/(8e5 - 5e5), 0, 1)` so that above `800k`, `1/y` relative-risk shrinkage is **strictly zero**.
   - Routes high peaks to `0.35 * pk350 + 0.20 * s_mae + 0.20 * ch_mae + 0.25 * ch_rmse` and enforces a `>= 0.82 * p_peak` floor above `250k`, restoring `q90` at `origin=1728` from `831,362` (R75) to **`986,663–993,919`**.
2. **Zone 2 (`> 40k` Sudden Crash Guard `s_crash_hi`)**:
   - Detects sudden mid/high-flow crashes when the 3-seed neural MAPE specialist `s_mape` drops below `18%` of the baseline (`s_mape / b < 0.18`), routing to `0.15 * b + 0.85 * s_mape` and eliminating `>300` MAPE points without perturbing normal peaks.
3. **Zone 3 (`[40k, 600k]` `Masked >= 1e5` Specialist Zone)**:
   - Uses joint foundation 30th-percentile (`q30 >= 28k`) and neural `s_mape >= 6k` gating to route to `s_m5`.
4. **Zone 4 (`[1k, 120k]` `Masked >= 1e4` & `< 3.5k` Micro-Flow MAPE Zone)**:
   - Disjointly routes `safe_4` points (`q10 >= 80 & s_mape >= 30` or `q50 >= 1200 & s_mape >= 45`) to `s_m4`, and true micro-flows (`q50 < 3500 & s_mape < 180`) to `s_mape`.

## 3. Aligned Benchmark Results (`origin=1439` Friday->Saturday & Official Projections)

| Model | MAE (1439) | RMSE (1439) | MAPE (1439) | Masked >=1e4 (1439) | Masked >=1e5 (1439) | `q90` (1439) | `q90` (1728 Export) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R16_official_baseline` | `123,898.09` | `565,055.14` | `477.91` | `48.97` | `38.08` | `808,026` | `880,770` |
| `R70_grand_pareto_5m` | `124,600.47` | `570,702.13` | `892.62` | `49.79` | `39.47` | `915,267` | `947,483` |
| `R75_grand_pareto_balanced` | `125,865.64` | `572,006.04` | `758.40` | `48.68` | `38.19` | `770,404` | `831,362` |
| **`r76_grand_five_target`** | **`123,806.49`** | **`557,106.39`** | **`429.13`** | **`46.41`** | **`38.34`** | **`913,550`** | **`986,663`** |
| **`r76_ultra_mae_rmse`** | **`123,785.48`** | **`555,845.09`** | **`434.09`** | **`46.47`** | **`38.54`** | **`918,144`** | **`993,919`** |
| **`r76_ultra_relative`** | **`123,842.76`** | **`558,382.03`** | **`425.60`** | **`46.38`** | **`38.22`** | **`909,711`** | **`979,657`** |

## 4. Exported Formal Competition CSVs (`origin=1728`, `289 × 274`)

1. `grid273_R76_FOUR_ZONE_GRAND_SYNTHESIS.csv` (`sha256 = 327baf66302b001cc5224c6872dc89d581da0a999202387481cfef11b3b7bb59`)
2. `grid273_R76_FOUR_ZONE_ULTRA_MAE_RMSE.csv` (`sha256 = c5143c4889e01a33f1f55a0fbca65fc057397791b74128d18a919de2b8a42725`)
3. `grid273_R76_FOUR_ZONE_ULTRA_RELATIVE.csv` (`sha256 = f5c5be62bd0b170b183576233b963d7f29b9f3c31d194d90fb4444a3cf88e887`)
