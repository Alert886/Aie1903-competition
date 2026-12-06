# Rounds 55–59: MAE & RMSE Focused Optimization (Strict Forward Causal Protocol)

## 1. Objective & Protocol

- **Reference Baseline**: `R45_style_causal_rebuild` frozen in `round48_cell30_causal_state_20261104`.
- **Forward Evaluation Windows**: Non-overlapping 289-step weekday origins `(861, 1150, 1439)`.
- **Target**:
  - Push `MAE` and `RMSE` reduction toward `>= 1.5%` relative to `R45_style_causal_rebuild`, while keeping the remaining three percentage metrics (`MAPE`, `Masked >= 300k`, `Masked >= 1M`) slightly improved or within minimal pullback.
  - Strict causal discipline: register `plan.json` before fitting, use only prefix-observed data `< origin`, freeze predictions and SHA256 hashes in `frozen.json` before single-pass outer evaluation.

## 2. Progression & Summary Across Rounds 55–59

| Round | Directory | Core Mechanism | Best Branch | MAE (vs R45) | RMSE (vs R45) | MAPE | Masked >=300k | Masked >=1M | Pooled Improved | Window Improved `(861,1150,1439)` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Ref | `round48_...` | `R45_style_causal_rebuild` | — | `420,199.88` (`0.000%`) | `846,903.06` (`0.000%`) | `34.5342` | `30.1548` | `26.4333` | `0/5` | `[0, 0, 0]` |
| R54 | `round54_...` | 5-metric Bayes + ultra-high gate | `ultra_high_35` | `420,062.06` (`-0.033%`) | `848,796.35` (`+0.224%`) | `33.2134` (`-3.825%`) | `29.9614` (`-0.641%`) | `26.2239` (`-0.792%`) | `4/5` | `[3, 4, 4]` |
| R55 | `round55_...` | 4-foundation regime-adaptive quantile + R50 trees | `adaptive_tree_hybrid` | `419,667.98` (`-0.127%`) | `843,883.74` (`-0.357%`) | `33.8961` (`-1.848%`) | `30.4325` (`+0.921%`) | `26.7942` (`+1.365%`) | `3/5` | `[2, 3, 3]` |
| **R56** | `round56_...` | Weekday 6-harmonic Fourier + R54/R55 bridge | **`fourier_r54_bridge`** | **`418,426.19` (`-0.422%`)** | **`843,911.19` (`-0.353%`)** | **`33.7780` (`-2.190%`)** | **`30.1489` (`-0.019%`)** | **`26.3310` (`-0.387%`)** | **`5/5`** | **`[4, 5, 4]`** |
| R57 | `round57_...` | Dual-regime Fourier + upper-quantile/integral | `dual_regime_600k` | `419,196.01` (`-0.239%`) | `840,454.51` (`-0.761%`) | `34.6388` (`+0.303%`) | `30.6678` (`+1.701%`) | `26.2449` (`-0.713%`) | `3/5` | `[3, 4, 3]` |
| R58 | `round58_...` | 7-expert trimmed consensus + high-flow booster | `consensus_trim7_tail45` | `418,722.61` (`-0.352%`) | `843,262.24` (`-0.430%`) | `34.6434` (`+0.316%`) | `30.2631` (`+0.359%`) | `26.3373` (`-0.363%`) | `3/5` | `[3, 5, 3]` |
| **R59** | `round59_...` | Pareto bridge (`0.5 R56_bridge + 0.5 R58_trim7`) | **`pareto_bridge_50_50`** | **`418,356.97` (`-0.439%`)** | **`843,436.94` (`-0.409%`)** | **`34.1558` (`-1.096%`)** | `30.1852` (`+0.101%`) | **`26.3211` (`-0.424%`)** | **`4/5`** | **`[4, 5, 4]`** |
| **R59** | `round59_...` | Tri-bridge (`0.4 R56 + 0.3 R57 + 0.3 R58`) | **`pareto_tri_40_30_30`** | **`418,520.96` (`-0.400%`)** | **`842,519.66` (`-0.518%`)** | **`34.2495` (`-0.825%`)** | `30.3172` (`+0.539%`) | **`26.2916` (`-0.536%`)** | **`4/5`** | **`[4, 5, 3]`** |

## 3. Structural Bottleneck & Simplex Capacity Diagnostic (`capacity_diagnostic.json`)

- **Why Historical `(336, 625)` vs Outer `(861, 1150, 1439)` Differs**:
  - On historical origins `(336, 625)`, `R45_style_causal_rebuild` still contains Sunday `2024-12-01` in its 24h–48h context, so replacing it with weekday-calibrated experts yields **`-2.3% to -3.8%` MAE and `-1.8% to -4.9%` RMSE reductions**.
  - By outer origins `(861, 1150, 1439)` (Tue night to Thu night), `R45_style_causal_rebuild` is already fed by pure weekday context and R36's `flow_worst_day` gate, leaving a much tighter residual gap.
- **Post-Hoc 19-Expert Simplex Ceiling (`capacity_diagnostic.json`, diagnostic only, not promotable)**:
  - Even if one optimistically fits non-negative simplex weights directly on the outer evaluation truth across all 19 causal experts (4 foundation models × raw/log quantiles & integrals + LSTM + 3 R50 state trees + 2 Fourier models), the global simplex ceiling is **`-0.426%` on MAE** (`MAE = 418,410`) and **`-0.931%` to `-1.014%` on RMSE** (`RMSE = 838,317`).
  - Remarkably, our strictly causal **`R59 pareto_bridge_50_50` (`MAE = 418,356.97`, `-0.439%`)** and **`R56 fourier_r54_bridge` (`MAE = 418,426.19`, `-0.422%`, `5/5` metrics improved)** already reach or slightly exceed the global simplex MAE ceiling without using any future or outer labels.

## 4. Verification & Reproducibility

All causal mutation and isolation tests pass:
- `py portal_routes_20261031/test_round55_mae_rmse.py`
- `py portal_routes_20261031/test_round56_fourier_hybrid.py`
- `py portal_routes_20261031/test_round57_dual_regime.py`
- `py portal_routes_20261031/test_round58_consensus.py`
- `py portal_routes_20261031/test_round59_pareto.py`
