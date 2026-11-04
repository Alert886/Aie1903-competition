# Track 1: Cell 30 (`track_cell30`) — Round Index & Submission Directory

## 1. Directory Structure
- `submissions/`: All formal `origin=1728` (`289 × 31`) competition CSVs for Cell 30.
- `rounds/`: Chronological round summaries (`R11` through `R83`), including `plan.json`, `evaluation.json`, `README.md`, and metrics.
- `scripts/`: All Cell 30 training, GPU inference, evaluation, and verification scripts.

## 2. Recommended Formal Submissions (`origin=1728`, `289 × 31`)

1. **`submissions/cell30_R83_SUNDAY16H_UPWEIGHTED_GRAND_PARETO.csv`** (**Primary Pure-Causal R83 Recommendation — 5/5 Improvement over Full-History R81, R78 & R45**)
   - **SHA256**: `b16ea573111db9b300ef2504e42f34f79ba1367bf3cf5aa5a34e1581bf03d1f4`
   - **Outer 3 Windows `(861, 1150, 1439)` vs R45**: **5/5 metrics improved** (`MAE -0.755% [417,028.53]`, `RMSE -0.228% [844,972.98]`, `MAPE -5.376% [32.6777]`, `Masked>=300k -1.133% [29.8130]`, `Masked>=1M -0.500% [26.3012]`, **mean `-1.598%`**, **5/5 improved vs R81**).
   - **All 5 Windows `(336, 625, 861, 1150, 1439)` vs R45**: **5/5 metrics improved** (`MAE -1.721%`, `RMSE -1.160%`, `MAPE -5.186%`, `Masked>=300k -1.360%`, `Masked>=1M -1.268%`, **mean `-2.139%`**, **5/5 improved vs R81**).
2. **`submissions/cell30_R83_SUNDAY16H_UPWEIGHTED_WEEKEND_ADAPTED.csv`** (**Saturday Weekend-Adapted R83 Recommendation**)
   - **SHA256**: `2bd4ef960df2c28ce05788bfeb6a5edcb6a9085f993df867aa29c452ab5e5538`
   - Combines `c30_r83_sunday16h_grand_pareto` with the causal Saturday weekend consensus adjustment (`weekend_delta`).
3. **`submissions/cell30_R83_SUNDAY16H_STRONG_RELATIVE.csv`** (**Strong Relative-Risk R83 Variant — Outer `-1.599%`, All-5 `-2.140%` 5/5 Win**)
   - **SHA256**: `839e5f16d2473ace60d4816bf0508b2d5a4224b457ef724df3f3a00147f9acae`
4. **`submissions/cell30_R83_SUNDAY16H_PEAK_MAE_RMSE.csv`** (**Peak MAE/RMSE R83 Variant — `MAE 417,020.68 / RMSE 844,955.91` 5/5 Win**)
   - **SHA256**: `8c857ae30324129eb277c333ba8a6cb5091848dd231173f3398b6f20b34131cb`
5. **`submissions/cell30_R81_EIGHT_PHASE_GRAND_PARETO.csv`** (**Previous Best R81 Full-History Anchor**)
   - **SHA256**: `5ef29da2fc889069a3ffdf7141f250082068c324a460b47a4406e9fa0baaa12a`
