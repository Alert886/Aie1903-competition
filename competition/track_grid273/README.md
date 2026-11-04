# Track 2: Grid 273 (`track_grid273`) — Round Index & Submission Directory

## 1. Directory Structure
- `submissions/`: All formal `origin=1728` (`289 × 274`) competition CSVs for Grid 273.
- `rounds/`: Chronological round summaries (`R07` through `R80`), including `plan.json`, `evaluation.json`, `README.md`, and metrics.
- `scripts/`: All Grid 273 training, GPU inference, evaluation, and verification scripts.

## 2. Recommended Formal Submissions (`origin=1728`, `289 × 274`)

1. **`submissions/grid273_R80_EIGHT_PHASE_GRAND_PARETO.csv`** (**Primary R80 Recommendation — `+1.056%` 5/5 Gain vs R79 (`+5.913%` vs R77) + `q90 = 988,486` Protected**)
   - **SHA256**: `42fed1effec739162780cd5dcba8676419f70e33d77f4d19116d6fd5c070eb09`
   - **Aligned `origin=1439` Benchmark**: `MAE = 122,928.80` (`-0.261%` vs R79), `RMSE = 552,057.60` (`-0.384%` vs R79), `MAPE = 304.95` (`-4.587%` vs R79), `Masked>=1e4 = 46.31` (`-0.027%` vs R79), `Masked>=1e5 = 38.22` (`-0.021%` vs R79), `q90 = 988,486` at `1728`.
2. **`submissions/grid273_R80_EIGHT_PHASE_ULTRA_MAE_RMSE.csv`** (**R80 MAE/RMSE Peak-Reinforced All-5 Variant — `+1.072%` 5/5 Gain vs R79**)
   - **SHA256**: `3ae54649eb2284781f9b8c6e4cbff7a07814b21bc666bf03a3ce6957166016ac`
   - **Aligned `origin=1439` Benchmark**: `MAE = 122,904.48`, `RMSE = 551,922.42`, `MAPE = 304.76`, `Masked>=1e4 = 46.32`, `Masked>=1e5 = 38.22`.
3. **`submissions/grid273_R80_EIGHT_PHASE_ULTRA_RELATIVE.csv`** (**R80 Relative-Metrics Reinforced All-5 Variant — `+1.057%` 5/5 Gain vs R79**)
   - **SHA256**: `c2f706d8d53e8e061ca448f31d6b7d429ca16da15524ba0a63022f71104438e1`
   - **Aligned `origin=1439` Benchmark**: `MAE = 122,990.42`, `RMSE = 552,396.50`, `MAPE = 304.75`, `Masked>=1e4 = 46.32`, `Masked>=1e5 = 38.20`.
4. **`submissions/grid273_R79_HARMONIC_5PHASE_Q90_PROTECTED.csv`** (**Previous Best R79 Harmonic 5-Phase Anchor**)
   - **SHA256**: `f73a8939ae364883fa2d1c3d9dc95e02579964f95958a14aa38b4df89291e640`

## 3. Grid 273 Round Progression (`R07` -> `R80`)
- **`R07–R10`**: State LSTM, 3-seed direct MAPE LSTM (`R08`), Toto 2.5B risk gate (`R09`), and loss-aligned log-ratio LSTM + Toto tail decoder (`R10`).
- **`R15–R16`**: 5-metric minimax state support (`grid273_FULL_FUSION_ROUND16.csv`, official `MAE 132,328.97 / RMSE 569,812.24 / MAPE 362.31 / M1e4 50.07 / M1e5 41.90`).
- **`R17`**: 5-loss independent neural/empirical/tail-moment specialists (`s_mae`, `s_rmse`, `s_mape`, `s_m4`, `s_m5`, `ch_mae`, `ch_rmse`).
- **`R18–R24`**: Zero-sum shape gate (`R18`), parent-cell projection (`R19`), official feedback audit (`R20`), and MAE/RMSE dual specialist blend (`R24`).
- **`R66–R70`**: Sealed Sunday holdout protocol + 234 RTX 5090 7-family foundation runs (`grid273_R70_SEVEN_FAMILY_GRAND_PARETO.csv`, official `MAE 127,380.60 / RMSE 556,363.22 / M1e4 49.19 / M1e5 41.31`).
- **`R71–R75`**: Relative-risk LightGBM + 10-model 33-point Bayes decision (`grid273_R75_BAYES_CONSENSUS_PARETO_BALANCED.csv`, official `MAPE 523.99 / M1e4 47.58 / M1e5 40.59`).
- **`R76–R77` (`rounds/R77_round77_grid273_diurnal_four_zone_20261104`)**: Discrepancy root-cause correction (`q90` restored from `831k` to `992k`) + Diurnal-Phase Conditioned 4-Zone Decoupled Synthesis (**5/5 improvement over R76**).
- **`R79` (`rounds/R79_round79_grid273_harmonic_hazard_5phase_20261104`)**: Causal Cell-Harmonic Hazard Gating (`cell_hm` & `cell_p_tiny100`), 5-Phase Diurnal Synthesis, Deep Crash Secondary Gate (**`+5.086%` 5/5 improvement over R77**).
- **`R80` (`rounds/R80_round80_grid273_eight_phase_specialist_synthesis_20261104`)**: 8-Phase Fine Diurnal Partition (`Dawn / Morning Rush / Late Morning / Noon / Afternoon / Evening Rush / Evening / Late-Night Peak`), Multi-Round Specialist Bank (`R24 ad1`, `R19`, `s_mae_fx`, `s_rmse_sc`, `ch_mape`, `sh_m5`, `T0-beta/gamma`, `Chronos-2`, `TimesFM-3`), and Clock-Conditional Harmonic Hazard Gating (**`+1.056% ~ +1.072%` additional 5/5 improvement over R79 on `1439` and `+1.106%` 5/5 improvement on 6-Fold**).
