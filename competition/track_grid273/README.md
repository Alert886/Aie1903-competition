# Track 2: Grid 273 (`track_grid273`) — Round Index & Submission Directory

## 1. Directory Structure
- `submissions/`: All formal `origin=1728` (`289 × 274`) competition CSVs for Grid 273.
- `rounds/`: Chronological round summaries (`R07` through `R79`), including `plan.json`, `evaluation.json`, `README.md`, and metrics.
- `scripts/`: All Grid 273 training, GPU inference, evaluation, and verification scripts.

## 2. Recommended Formal Submissions (`origin=1728`, `289 × 274`)

1. **`submissions/grid273_R79_HARMONIC_5PHASE_Q90_PROTECTED.csv`** (**Primary R79 Recommendation — `+5.086%` 5/5 Gain vs R77 + `q90 = 989,409` Protected**)
   - **SHA256**: `f73a8939ae364883fa2d1c3d9dc95e02579964f95958a14aa38b4df89291e640`
   - **Aligned `origin=1439` Benchmark**: `MAE = 123,250.29` (`-0.097%` vs R77), `RMSE = 554,187.30` (`-0.096%` vs R77), `MAPE = 319.61` (`-24.915%` vs R77), `Masked>=1e4 = 46.33` (`-0.127%` vs R77), `Masked>=1e5 = 38.23` (`-0.196%` vs R77), `q90 = 989,409` at `1728`.
2. **`submissions/grid273_R79_HARMONIC_5PHASE_GRAND_PARETO.csv`** (**R79 Unconstrained Mid-High Specialist Variant — `+5.045%` 5/5 Gain vs R77**)
   - **SHA256**: `66f9fe1b776eeceff9d6104107b4cf1c8da95e9c39e6a1cf6137cac121028c80`
   - **Aligned `origin=1439` Benchmark**: `MAE = 123,306.83`, `RMSE = 554,263.01`, `MAPE = 319.56`, `Masked>=1e4 = 46.35`, `Masked>=1e5 = 38.26`.
3. **`submissions/grid273_R79_HARMONIC_5PHASE_STRONG_MAPE.csv`** (**R79 Ultra-Low MAPE Variant — `+5.090%` 5/5 Gain vs R77**)
   - **SHA256**: `0319dc86398f2e84536588d93e05b4871f9f4ad8934d235e2add9b4f66d2d169`
   - **Aligned `origin=1439` Benchmark**: `MAE = 123,310.17`, `RMSE = 554,263.28`, `MAPE = 318.36` (`-25.208%` vs R77), `Masked>=1e4 = 46.38`, `Masked>=1e5 = 38.26`.
4. **`submissions/grid273_R77_DIURNAL_FOUR_ZONE_GRAND.csv`** (**Previous Best R77 Diurnal 4-Zone Anchor**)
   - **SHA256**: `3099ff88761ba88ff08ffde5c1c9b22d84aa1a0f5de4152a5c977b7561e61bf6`

## 3. Grid 273 Round Progression (`R07` -> `R79`)
- **`R07–R10`**: State LSTM, 3-seed direct MAPE LSTM (`R08`), Toto 2.5B risk gate (`R09`), and loss-aligned log-ratio LSTM + Toto tail decoder (`R10`).
- **`R15–R16`**: 5-metric minimax state support (`grid273_FULL_FUSION_ROUND16.csv`, official `MAE 132,328.97 / RMSE 569,812.24 / MAPE 362.31 / M1e4 50.07 / M1e5 41.90`).
- **`R17`**: 5-loss independent neural/empirical/tail-moment specialists (`s_mae`, `s_rmse`, `s_mape`, `s_m4`, `s_m5`, `ch_mae`, `ch_rmse`).
- **`R18–R24`**: Zero-sum shape gate (`R18`), parent-cell projection (`R19`), official feedback audit (`R20`), and MAE/RMSE dual specialist blend (`R24`).
- **`R66–R70`**: Sealed Sunday holdout protocol + 234 RTX 5090 7-family foundation runs (`grid273_R70_SEVEN_FAMILY_GRAND_PARETO.csv`, official `MAE 127,380.60 / RMSE 556,363.22 / M1e4 49.19 / M1e5 41.31`).
- **`R71–R75`**: Relative-risk LightGBM + 10-model 33-point Bayes decision (`grid273_R75_BAYES_CONSENSUS_PARETO_BALANCED.csv`, official `MAPE 523.99 / M1e4 47.58 / M1e5 40.59`).
- **`R76–R77` (`rounds/R77_round77_grid273_diurnal_four_zone_20261104`)**: Discrepancy root-cause correction (`q90` restored from `831k` to `992k`) + Diurnal-Phase Conditioned 4-Zone Decoupled Synthesis (**5/5 improvement over R76**).
- **`R79` (`rounds/R79_round79_grid273_harmonic_hazard_5phase_20261104`)**: Causal Cell-Harmonic Hazard Gating (`cell_hm` & `cell_p_tiny100`), 5-Phase Diurnal Synthesis, Deep Crash Secondary Gate, and Triple-Guarded Micro/Transition MAPE Shield (**`+5.086%` mean relative error reduction & 5/5 all-metric improvement over R77**).
