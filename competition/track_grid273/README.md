# Track 2: Grid 273 (`track_grid273`) — Round Index & Submission Directory

## 1. Directory Structure
- `submissions/`: All formal `origin=1728` (`289 × 274`) competition CSVs for Grid 273.
- `rounds/`: Chronological round summaries (`R07` through `R77`), including `plan.json`, `evaluation.json`, `README.md`, and metrics.
- `scripts/`: All Grid 273 training, GPU inference, evaluation, and verification scripts.

## 2. Recommended Formal Submissions (`origin=1728`, `289 × 274`)

1. **`submissions/grid273_R77_DIURNAL_FOUR_ZONE_GRAND.csv`** (**Primary Diurnal 4-Zone Recommendation**)
   - **SHA256**: `3099ff88761ba88ff08ffde5c1c9b22d84aa1a0f5de4152a5c977b7561e61bf6`
   - **Aligned `origin=1439` Benchmark**: `MAE = 123,369.36` (`-2,496.28` vs R75), `RMSE = 554,720.17` (`-17,285.87` vs R75), `MAPE = 425.66` (`-43.87%` vs R75), `Masked>=1e4 = 46.39` (`-4.71%` vs R75), `Masked>=1e5 = 38.30`, `q90 = 992,456` at `1728`.
2. **`submissions/grid273_R77_DIURNAL_ULTRA_MAE_RMSE.csv`** (**MAE + RMSE Peak-Reinforced Variant**)
   - **SHA256**: `fa578ee606e8c833223ca071f0fc30de9f39a6f6b4b3867e36b328fc0be02bf1`
   - **Aligned `origin=1439` Benchmark**: `MAE = 123,311.31`, `RMSE = 554,207.86`, `MAPE = 429.31`, `Masked>=1e4 = 46.43`, `Masked>=1e5 = 38.43`, `q90 = 995,382` at `1728`.
3. **`submissions/grid273_R77_DIURNAL_ULTRA_RELATIVE.csv`** (**Relative-Metrics Reinforced Variant**)
   - **SHA256**: `a1577ea1a409f183d4de6e7c5a375966a3c637186a916455267a999235b7fb34`
   - **Aligned `origin=1439` Benchmark**: `MAE = 123,431.71`, `RMSE = 555,326.23`, `MAPE = 422.73`, `Masked>=1e4 = 46.37`, `Masked>=1e5 = 38.24`.

## 3. Grid 273 Round Progression (`R07` -> `R77`)
- **`R07–R10`**: State LSTM, 3-seed direct MAPE LSTM (`R08`), Toto 2.5B risk gate (`R09`), and loss-aligned log-ratio LSTM + Toto tail decoder (`R10`).
- **`R15–R16`**: 5-metric minimax state support (`grid273_FULL_FUSION_ROUND16.csv`, official `MAE 132,328.97 / RMSE 569,812.24 / MAPE 362.31 / M1e4 50.07 / M1e5 41.90`).
- **`R17`**: 5-loss independent neural/empirical/tail-moment specialists (`s_mae`, `s_rmse`, `s_mape`, `s_m4`, `s_m5`, `ch_mae`, `ch_rmse`).
- **`R18–R24`**: Zero-sum shape gate (`R18`), parent-cell projection (`R19`), official feedback audit (`R20`), and MAE/RMSE dual specialist blend (`R24`).
- **`R66–R70`**: Sealed Sunday holdout protocol + 234 RTX 5090 7-family foundation runs (`grid273_R70_SEVEN_FAMILY_GRAND_PARETO.csv`, official `MAE 127,380.60 / RMSE 556,363.22 / M1e4 49.19 / M1e5 41.31`).
- **`R71–R75`**: Relative-risk LightGBM + 10-model 33-point Bayes decision (`grid273_R75_BAYES_CONSENSUS_PARETO_BALANCED.csv`, official `MAPE 523.99 / M1e4 47.58 / M1e5 40.59`).
- **`R76–R77` (`rounds/R77_round77_grid273_diurnal_four_zone_20261104`)**: Discrepancy root-cause correction (`q90` restored from `831k` to `992k`) + Diurnal-Phase Conditioned 4-Zone Decoupled Synthesis (**5/5 improvement over R76**).
