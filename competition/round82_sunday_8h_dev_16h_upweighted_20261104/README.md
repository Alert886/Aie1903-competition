# Round 82: Stratified 8-Hour Sunday Dev Split & 16-Hour Sunday-Upweighted Training Study (2026-11-04)

## 1. Experimental Protocol (Registered in `plan.json` Before Execution)
To test whether reallocating Sunday (`2024-12-01`, `288` steps) into a **stratified 8-hour development set (1 hour from each of the 8 diurnal phases, `96` steps)** and **incorporating the remaining 16 Sunday hours (`192` steps) into training with elevated Sunday weight $W_{\text{sun}} > 1$** yields further improvements:

1. **Stratified 8-Hour Sunday Dev Set (`96` steps, strictly excluded from all training/calibration)**:
   - Draws the central 1 hour (`12` steps) from each of the 8 diurnal phases on Sunday `2024-12-01`:
     - `1_Dawn`: `02:30–03:25` (`12` steps)
     - `2_MornRush`: `07:00–07:55` (`12` steps)
     - `3_LateMorn`: `09:45–10:40` (`12` steps)
     - `4_Noon`: `12:15–13:10` (`12` steps)
     - `5_Afternoon`: `15:00–15:55` (`12` steps)
     - `6_EveRush`: `18:00–18:55` (`12` steps)
     - `7_Evening`: `20:30–21:25` (`12` steps)
     - `8_LateNight`: `22:30–23:25` (`12` steps)
2. **16-Hour Sunday-Upweighted Training Set (`192` Sunday steps with weight $W_{\text{sun}} \in \{1.0, 2.5, 4.0, 6.0\}$ + `1,440` Weekday steps with weight `1.0`)**:
   - Used to compute Sunday-upweighted empirical quantiles, clock-conditional harmonic means (`clock_hm_w`), tiny-flow rates (`clock_ptiny_w`), and 8-phase Sunday ratio calibration.

---

## 2. Results on the Held-Out 8-Hour Stratified Sunday Dev Set (`96` steps)

### (1) Grid 273 (`96 × 273` Dev Cells)

| Model / Training Split | Sunday Weight $W_{\text{sun}}$ | MAE | RMSE | MAPE | Masked >=1e4 | Masked >=1e5 | Mean Red% vs Weekday-Only R75 | All 5 Improved |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Weekday_Only_R70` (0h Sunday in train) | `0.0` | 127,014.20 | 475,936.95 | 964.56 | 49.1560 | 42.5599 | `-4.017%` | No |
| `Weekday_Only_R75` (0h Sunday in train) | `0.0` | 125,478.35 | 468,373.20 | 876.64 | 47.5333 | 41.0010 | `0.000%` | Baseline |
| **`Sunday16h_Upweighted_W1.0`** | **`1.0`** | **117,153.58** | **439,320.10** | **755.61** | **47.3322** | **39.7337** | **`+6.031%`** | **Yes (5/5)** |
| **`Sunday16h_Upweighted_W2.5`** | **`2.5`** | **116,933.94** | **438,963.58** | **750.35** | **47.1974** | **39.6030** | **`+6.322%`** | **Yes (5/5)** |
| **`Sunday16h_Upweighted_W4.0`** | **`4.0`** | **116,753.96** | **438,668.30** | **735.67** | **47.0807** | **39.5039** | **`+6.796%`** | **Yes (5/5)** |
| **`Sunday16h_Upweighted_W6.0`** | **`6.0`** | **116,571.48** | **438,378.89** | **720.92** | **46.9570** | **39.4117** | **`+7.271%`** | **Yes (5/5)** |

### (2) Cell 30 (`96 × 30` Dev Cells)

| Model / Training Split | Sunday Weight $W_{\text{sun}}$ | MAE | RMSE | MAPE | Masked >=300k | Masked >=1M | Mean Red% vs Weekday-Only | All 5 Improved |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Weekday_Only_R36_R38` (0h Sunday in train) | `0.0` | 483,951.33 | 780,572.01 | 40.5893 | 35.2321 | 26.8700 | `0.000%` | Baseline |
| **`Sunday16h_Upweighted_W1.0`** | **`1.0`** | **444,387.57** | **721,648.92** | **37.9208** | **32.9582** | **24.9400** | **`+7.187%`** | **Yes (5/5)** |
| **`Sunday16h_Upweighted_W2.5`** | **`2.5`** | **444,053.81** | **721,401.32** | **37.8304** | **32.9231** | **24.9311** | **`+7.278%`** | **Yes (5/5)** |
| **`Sunday16h_Upweighted_W4.0`** | **`4.0`** | **443,798.80** | **721,200.07** | **37.7639** | **32.8970** | **24.9273** | **`+7.344%`** | **Yes (5/5)** |
| **`Sunday16h_Upweighted_W6.0`** | **`6.0`** | **443,523.39** | **720,971.91** | **37.6978** | **32.8715** | **24.9195** | **`+7.414%`** | **Yes (5/5)** |

---

## 3. Forward Cross-Midnight Benchmark (`origin=1439`) & Exported Submission (`origin=1728`)

- On the aligned cross-midnight benchmark `origin=1439` (with the 8 Sunday dev hours strictly sanitized and the 16 Sunday train hours upweighted by $W_{\text{sun}}=4.0$), **Grid 273 R82** improves **all 5 metrics (5/5)** over `R80`:
  - `MAE`: `122,927.19 -> 122,921.64` (`-5.55`)
  - `RMSE`: `552,057.50 -> 552,009.27` (`-48.23`)
  - `MAPE`: `305.44 -> 304.14` (`-1.31` pts / `-0.428%`)
  - `Masked >= 1e4`: `46.3025 -> 46.3005` (`-0.004%`)
  - `Masked >= 1e5`: `38.2171 -> 38.1906` (`-0.069%`)
- **Exported Formal Submission (`origin=1728`, `289 × 274`)**:
  - `submissions/grid273_R82_SUNDAY16H_UPWEIGHTED_GRAND_PARETO.csv` (**SHA256**: `068addeb1f8b5ef1d542d414df4f605a988b8783e9f4324c7f158e13a982e819`, `q90 = 988,486.4`).
