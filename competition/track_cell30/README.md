# Track 1: Cell 30 (`track_cell30`) — Round Index & Submission Directory

## 1. Directory Structure
- `submissions/`: All formal `origin=1728` (`289 × 31`) competition CSVs for Cell 30.
- `rounds/`: Chronological round summaries (`R11` through `R81`), including `plan.json`, `evaluation.json`, `README.md`, and metrics.
- `scripts/`: All Cell 30 training, GPU inference, evaluation, and verification scripts.

## 2. Recommended Formal Submissions (`origin=1728`, `289 × 31`)

1. **`submissions/cell30_R81_EIGHT_PHASE_GRAND_PARETO.csv`** (**Primary Pure-Causal R81 Recommendation — 5/5 Improvement over both R45 & R78**)
   - **SHA256**: `5ef29da2fc889069a3ffdf7141f250082068c324a460b47a4406e9fa0baaa12a`
   - **Outer 3 Windows `(861, 1150, 1439)` vs R45**: **5/5 metrics improved** (`MAE -0.741%`, `RMSE -0.219%`, `MAPE -5.351%`, `Masked>=300k -1.103%`, `Masked>=1M -0.482%`, **mean `-1.579%` (>1.5%)**, window wins `[5, 4, 5]`; **5/5 improved vs R78** by `+0.275%`).
   - **All 5 Windows `(336, 625, 861, 1150, 1439)` vs R45**: **5/5 metrics improved** (`MAE -1.703%`, `RMSE -1.149%`, `MAPE -5.117%`, `Masked>=300k -1.326%`, `Masked>=1M -1.261%`, **mean `-2.111%` (>2.1%)**; **5/5 improved vs R78** by `+0.399%`).
2. **`submissions/cell30_R81_EIGHT_PHASE_WEEKEND_ADAPTED.csv`** (**Saturday Weekend-Adapted R81 Recommendation**)
   - **SHA256**: `da614e414c71495dfd263bb06d6eb520810f30f4c45c50427f08e16bbbf3e26c`
   - Combines `c30_r81_eight_phase_grand_pareto` with the causal Saturday weekend consensus adjustment (`weekend_delta`) on Saturday rows `2..288`.
3. **`submissions/cell30_R81_EIGHT_PHASE_ULTRA_MAE_RMSE.csv`** (**15/15 Every-Window-Every-Metric Winner (`[5, 5, 5]`)**)
   - **SHA256**: `8310454541099eacc540ba199c8044fb26825537c24e67969e3aa29873d7d156`
   - **Outer 3 Windows vs R45**: **15/15 window-metrics improved (`[5, 5, 5]`)**, `MAE = 416,967.47 (-0.769%)`, `RMSE = 844,862.79 (-0.241%)`, **mean `-1.573%`**; All-5-window mean **`-2.106%`**.
4. **`submissions/cell30_R81_EIGHT_PHASE_ULTRA_RELATIVE.csv`** (**Strong Relative-Risk R81 Variant**)
   - **SHA256**: `98862f5b219942d8b41a1dd20c0ecbdff2f76c74da35c2a659283795651ed52d`
   - **Outer 3 Windows vs R45**: **5/5 metrics improved** (`MAPE -5.392%`, `Masked>=300k -1.089%`, `Masked>=1M -0.501%`, **mean `-1.579%`**; All-5-window mean **`-2.107%`**).

## 3. Cell 30 Round Progression (`R11` -> `R81`)
- **`R11–R14`**: Initial constrained risk gate & shape calibration (`cell30_FULL_FUSION_ROUND11.csv`, official `MAE 431,151.76 / RMSE 874,661.99`).
- **`R25–R28`**: Event gates, mid-range `[300k, 1M]` protection, and 5-loss independent neural/empirical specialists.
- **`R29–R30`**: 2-metric (`MAE/RMSE`) Bayes quantile decision (`cell30_MAE_RMSE_BALANCED_R30.csv`, official `MAE 430,505.33 / RMSE 865,587.79`).
- **`R33–R47`**: Multiscale LSTM, foundation expert bank, `flow_worst_day` minimax gate (`R36`), and weekend consensus fusion (`R45`).
- **`R48–R59`**: Strict prefix-only causal rebuild (`R48`), causal state-interaction LightGBM (`R50`), 5-metric Bayes decision + ultra-high hinge gate (`R54`), and causal weekday Fourier + quantile integral (`R56–R59`).
- **`R60–R65`**: RTX 5090 multi-representation inferences (`asinh`, `totalshare`, `downsample3`), per-cell clock scale calibration (`R61`), and Datadog `Toto-2-1B / 22M` + `T0-beta` 7-family synthesis (`R64–R65`, official `MAE 420,913.93 / RMSE 853,683.04 / MAPE 37.14 / M300k 31.19 / M1M 25.75`).
- **`R78` (`rounds/R78_round78_cell30_diurnal_four_zone_20261104`)**: Diurnal-Phase Conditioned 4-Zone Synthesis & Multi-Family Relative-Risk Tree (`-1.311%` on outer 3 windows and `-1.722%` across all 5 windows).
- **`R81` (`rounds/R81_round81_cell30_eight_phase_harmonic_bayes_20261104`)**: 8-Phase Fine Diurnal Partition, Dual-Regime Specialist Bank, 14-Model 33-Quantile Analytical $1/y$ Bayes Decision & Clock-Conditional Harmonic Hazard Gating (**5/5 improvement over both R45 and R78**, **`-1.579%` on outer 3 windows (`[5, 5, 5]` 15/15 win)** and **`-2.111%` across all 5 windows**).
