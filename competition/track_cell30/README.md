# Track 1: Cell 30 (`track_cell30`) — Round Index & Submission Directory

## 1. Directory Structure
- `submissions/`: All formal `origin=1728` (`289 × 31`) competition CSVs for Cell 30.
- `rounds/`: Chronological round summaries (`R11` through `R78`), including `plan.json`, `evaluation.json`, `README.md`, and metrics.
- `scripts/`: All Cell 30 training, GPU inference, evaluation, and verification scripts.

## 2. Recommended Formal Submissions (`origin=1728`, `289 × 31`)

1. **`submissions/cell30_R78_DIURNAL_FOUR_ZONE_GRAND_PARETO.csv`** (**Primary All-5 Pareto Recommendation**)
   - **SHA256**: `b77ee65c5bc7457a0983b5c1c970f80c24989a7074435d3b0b818eb4792ec8cd`
   - **Outer 3 Windows `(861, 1150, 1439)` vs R45**: **5/5 metrics improved** (`MAE -0.540%`, `RMSE -0.177%`, `MAPE -4.755%`, `Masked>=300k -0.900%`, `Masked>=1M -0.185%`, **mean `-1.311%`**, window wins `[5, 4, 4]`).
   - **All 5 Windows `(336, 625, 861, 1150, 1439)` vs R45**: **5/5 metrics improved** (`MAE -1.451%`, `RMSE -1.129%`, `MAPE -4.201%`, `Masked>=300k -0.901%`, `Masked>=1M -0.928%`, **mean `-1.722%`**).
2. **`submissions/cell30_R78_DIURNAL_FOUR_ZONE_WEEKEND_ADAPTED.csv`** (**Saturday Weekend-Adapted Recommendation**)
   - **SHA256**: `d76c049d0f0aaed530d6ca88f27857249642041df2ef4a0f8f7be7251500aa19`
   - Combines `c30_diurnal_grand_pareto` with the causal Saturday weekend consensus adjustment (`weekend_delta`) on Saturday rows `2..288`.
3. **`submissions/cell30_R78_DIURNAL_STRONG_RELATIVE.csv`** (**Strong Relative-Risk Variant**)
   - **SHA256**: `827fb0ee1861cbfb83783a9483b3bb116e20461b5cf811a79d16e595d6282a6f`
   - **Outer 3 Windows vs R45**: **5/5 metrics improved** (`MAPE -4.988%`, `Masked>=300k -1.004%`, **mean `-1.364%`**; all-5-window mean **`-1.755%`**).
4. **`submissions/cell30_R78_DIURNAL_PEAK_MAE_RMSE.csv`** (**Peak MAE + RMSE Variant**)
   - **SHA256**: `6fa90f3f2580ded574919e9694f3d584e1b184a53430ab802fc1277399e63cb5`
   - **All 5 Windows vs R45**: **5/5 metrics improved** (`MAE -1.480%`, `RMSE -1.204%`, **mean `-1.645%`**).

## 3. Cell 30 Round Progression (`R11` -> `R78`)
- **`R11–R14`**: Initial constrained risk gate & shape calibration (`cell30_FULL_FUSION_ROUND11.csv`, official `MAE 431,151.76 / RMSE 874,661.99`).
- **`R25–R28`**: Event gates, mid-range `[300k, 1M]` protection, and 5-loss independent neural/empirical specialists.
- **`R29–R30`**: 2-metric (`MAE/RMSE`) Bayes quantile decision (`cell30_MAE_RMSE_BALANCED_R30.csv`, official `MAE 430,505.33 / RMSE 865,587.79`).
- **`R33–R47`**: Multiscale LSTM, foundation expert bank, `flow_worst_day` minimax gate (`R36`), and weekend consensus fusion (`R45`).
- **`R48–R59`**: Strict prefix-only causal rebuild (`R48`), causal state-interaction LightGBM (`R50`), 5-metric Bayes decision + ultra-high hinge gate (`R54`), and causal weekday Fourier + quantile integral (`R56–R59`).
- **`R60–R65`**: RTX 5090 multi-representation inferences (`asinh`, `totalshare`, `downsample3`), per-cell clock scale calibration (`R61`), and Datadog `Toto-2-1B / 22M` + `T0-beta` 7-family synthesis (`R64–R65`).
- **`R78` (`rounds/R78_round78_cell30_diurnal_four_zone_20261104`)**: Diurnal-Phase Conditioned 4-Zone Synthesis & Multi-Family Relative-Risk Tree (**5/5 metrics improved**, `-1.311%` to `-1.364%` on outer 3 windows and `-1.722%` to `-1.755%` across all 5 windows).
