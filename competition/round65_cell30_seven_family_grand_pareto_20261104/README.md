# Rounds 60–65: RTX 5090 Multi-Representation & Multi-Family (Toto-2-1B, Toto-2-22M, T0-beta) Breakthrough

## 1. Objective & Protocol

- **Reference Baseline**: `R45_style_causal_rebuild` frozen in `round48_cell30_causal_state_20261104`.
- **Forward Evaluation Windows**: Non-overlapping 289-step weekday origins `(861, 1150, 1439)` (`2024-12-03 23:35` to `2024-12-06 23:45`).
- **RTX 5090 Server (`10.27.126.1:36281`) Execution**:
  - **Round 60 (`round60_cell30_gpu_representations_20261104`)**: Ran 55 fresh prefix-only foundation inferences across non-raw/non-log representations (`asinh`, `totalshare`, `seasonaldiff`, `downsample3`) for `TimesFM-3`, `Chronos-2`, `T0-gamma`, and `Timestral`, plus 30 peer-graph neural specialist runs (`42, 1903`).
  - **Round 61 (`round61_cell30_cell_scale_calibrated_gpu_pareto_20261104`)**: Added bounded (`0.92..1.12`), hinge-gated (`ref > 500k`) per-cell weekday same-clock amplitude calibration.
  - **Round 62 (`round62_cell30_sunday_purged_context_20261104`)**: Ran 60 fresh GPU inferences purging Sunday (`<290`) or truncating context (`576` steps); verified that causal selection automatically rejected truncated-context degradation (`fallback_r60`).
  - **Round 63 (`round63_cell30_per_cell_shrinkage_routing_20261104`)**: Evaluated per-cell softmin shrinkage routing across a 10-expert multi-representation pool on completed past blocks.
  - **Round 64 (`round64_cell30_toto2_t0beta_families_20261104`)**: Uploaded & verified official checkpoints for **Datadog Toto-2-1B**, **Datadog Toto-2-22M**, and **T0-beta** on the RTX 5090, running 75 fresh prefix-only inferences (`raw_joint`, `raw_uni`, `asinh_joint`, `asinh_uni`, `log_joint`, `log_uni`).
  - **Round 65 (`round65_cell30_seven_family_grand_pareto_20261104`)**: Combined the 7-family multi-representation Pareto branches and evaluated both 3-window outer and 5-window total metrics.

## 2. Progression Across Rounds 59–65 (Outer 3 Windows: `861, 1150, 1439`)

| Round | Branch | MAE (Progress vs R45) | RMSE (Progress vs R45) | MAPE | Masked >=300k | Masked >=1M | Mean Ratio | Pooled Improved | Window Improved `(861,1150,1439)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Ref | `R45_style_causal_rebuild` | `420,199.88` (`0.000%`) | `846,903.06` (`0.000%`) | `34.5342` | `30.1548` | `26.4333` | `1.000000` | `0/5` | `[0, 0, 0]` |
| R59 | `pareto_bridge_50_50` | `418,356.97` (`+1,842.90` / `-0.439%`) | `843,436.94` (`+3,466.12` / `-0.409%`) | `34.1558` | `30.1852` | `26.3211` | `0.995466` | `4/5` | `[4, 5, 4]` |
| R60 | `gpu_gated_pareto` | `418,466.27` (`+1,733.61` / `-0.413%`) | `841,890.55` (`+5,012.51` / `-0.592%`) | `34.3012` | `30.3538` | `26.3770` | `0.997536` | `4/5` | `[4, 4, 3]` |
| R61 | `cal_gpu_pareto_25` | `418,822.43` (`+1,377.45` / `-0.328%`) | **`840,515.88` (`+6,387.18` / `-0.754%`)** | `34.4737` | `30.5533` | `26.4355` | `1.000145` | `3/5` | `[3, 4, 3]` |
| R61 | `cal_pareto59_25` | `418,595.40` (`+1,604.47` / `-0.382%`) | `841,793.66` (`+5,109.39` / `-0.603%`) | `34.3352` | `30.3927` | `26.3758` | `0.998021` | `4/5` | `[3, 5, 3]` |
| R62 | `causal_selected` | `418,466.27` (`+1,733.61` / `-0.413%`) | `841,890.55` (`+5,012.51` / `-0.592%`) | `34.3012` | `30.3538` | `26.3770` | `0.997536` | `4/5` | `[4, 4, 3]` |
| R63 | `cell_shrink_20` | `418,960.57` (`+1,239.31` / `-0.295%`) | `842,303.40` (`+4,599.65` / `-0.543%`) | `34.8393` | `30.3861` | `26.2490` | `1.000230` | `3/5` | `[3, 3, 3]` |
| **R64** | **`toto2_r56_bridge`** | **`417,789.56` (`+2,410.32` / `-0.574%`)** | **`843,357.99` (`+3,545.07` / `-0.419%`)** | **`33.6986` (`-2.420%`)** | **`30.1119` (`-0.142%`)** | **`26.3418` (`-0.346%`)** | **`0.992200` (`-0.780%`)** | **`5/5`** | **`[4, 5, 4]`** |
| **R64** | **`toto2_gated_r61`** | `418,159.77` (`+2,040.11` / `-0.486%`) | **`841,129.21` (`+5,773.85` / `-0.682%`)** | `34.2203` (`-0.909%`) | `30.3940` (`+0.794%`) | **`26.4184` (`-0.056%`)** | `0.997322` | `4/5` | `[3, 5, 2]` |
| **R65** | **`grand_pareto_br_g60` (Primary)** | **`417,823.45` (`+2,376.42` / `-0.566%`)** | **`842,746.82` (`+4,156.24` / `-0.491%`)** | **`33.8879` (`-1.872%`)** | `30.1764` (`+0.072%`) | **`26.3578` (`-0.286%`)** | **`0.993717` (`-0.628%`)** | **`4/5`** | **`[4, 5, 4]`** |
| **R65** | **`causal_selected`** | **`417,746.02` (`+2,453.85` / `-0.584%`)** | **`842,329.75` (`+4,573.30` / `-0.540%`)** | **`33.9147` (`-1.794%`)** | `30.2075` (`+0.175%`) | **`26.3574` (`-0.287%`)** | **`0.993940` (`-0.606%`)** | **`4/5`** | **`[4, 5, 4]`** |

## 3. All 5 Generated Windows Pooled (`336, 625, 861, 1150, 1439`)

Across all 5 causal prefix windows (`43,350` forecast points), `R65 causal_selected` and `R64 toto2_r56_bridge` improve all 5 metrics simultaneously and approach `-1.4%` MAE reduction:

- **`R65 causal_selected` (5 windows pooled)**:
  - `MAE`: `434,084.8468 -> 428,082.6105` (**+6,002.2363** / **`-1.383%`**)
  - `RMSE`: `824,316.6200 -> 815,879.0592` (**+8,437.5608** / **`-1.024%`**)
  - `MAPE`: `35.9920 -> 35.1611` (**+0.8309** / **`-2.309%`**)
  - `Masked >= 300k`: `31.7042 -> 31.6936` (**+0.0106** / **`-0.033%`**)
  - `Masked >= 1M`: `28.0132 -> 27.6489` (**+0.3643** / **`-1.300%`**)
