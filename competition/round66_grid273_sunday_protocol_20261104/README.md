# Rounds 66–70: Grid 273 Sunday Development Holdout, 7-Family RTX 5090 Inference & Grand Pareto Optimization

## 1. Protocol & Data Split (`plan.json`)

- **Sunday Development Holdout (`sunday_development_LOCAL_ONLY.csv`)**:
  - `2024-12-01 00:00:00` to `23:55:00` (`288` rows × `273` grids) sealed locally on the client and never uploaded to the RTX 5090 server (`10.27.126.1:36281`).
  - `weekday_train.csv` contains only the `1,438` real weekday rows; `weekday_inference_input.csv` (`1,440` rows) bridges the two unobserved Friday night slots (`23:50, 23:55`) using the 4-weekday same-clock mean.
- **Forward Prefix Validation (`prefix_336/625/861/1150/1439/1728.csv`)**:
  - Physically truncated prefix CSVs for strict chronological forward verification and formal `origin=1728` export.
- **RTX 5090 Execution (`round66_grid273_gpu_worker.py`)**:
  - Completed **234 fresh GPU foundation quantile inferences** across 7 model families (`Chronos-2`, `TimesFM-3`, `Timestral`, `T0-gamma`, `T0-beta`, `Datadog Toto-2-1B`, `Datadog Toto-2-22M`) and multiple representations (`raw`, `log`, `asinh`, `raw_joint`, `raw_uni`, `asinh_joint`, `asinh_uni`, `log_joint`, `log_uni`).

## 2. Sunday Development Holdout Results (`288` steps × `273` grids)

| Model | MAE | RMSE | MAPE (%) | Masked >=1e4 (%) | Masked >=1e5 (%) | vs `early_dual` (MAE / RMSE / Mean) | vs `R30_refit` (MAE / RMSE / Mean) |
|---|---:|---:|---:|---:|---:|---|---|
| `early_dual_foundation` | `124,634.54` | `497,523.08` | `1086.1956` | `51.1190` | `41.8262` | `0.00% / 0.00% / 0.00%` | — |
| `R30_style_refit` | `123,489.21` | `488,847.67` | `1115.0408` | `51.4875` | `41.9592` | `-0.92% / -1.74% / +0.02%` | `0.00% / 0.00% / 0.00%` |
| **`grand_pareto_5m` (5/5 All-Win)** | **`120,686.18`** | **`477,184.93`** | **`753.8439`** | **`51.0902`** | **`41.7599`** | **`-3.168% / -4.088% / -7.613%` (5/5)** | **`-2.270% / -2.386% / -7.661%` (5/5)** |
| **`peak_boost_500k` (5/5 vs R30)** | **`120,689.12`** | **`475,211.60`** | **`753.9490`** | **`51.1744`** | **`41.9517`** | **`-3.166% / -4.485% / -7.613%` (3/5)** | **`-2.267% / -2.790% / -7.669%` (5/5)** |
| **`peak_boost_350k` (RMSE Best)** | **`120,790.35`** | **`474,412.35`** | **`754.3227`** | **`51.2861`** | `42.1120` | **`-3.084% / -4.645% / -7.535%` (3/5)** | **`-2.185% / -2.953% / -7.600%` (4/5)** |

## 3. Forward Chronological Prefix Results (`336, 625, 861, 1150, 1439`)

- **All 5 Forward Windows Pooled (`grand_pareto_5m`)**:
  - vs `early_dual_foundation`: **5/5 metrics improved** (`MAE -2.799%`, `RMSE -2.707%`, `MAPE -30.551%`, `Masked>=1e4 -0.752%`, `Masked>=1e5 -0.770%`, **5-metric mean reduction `-7.516%`**).
  - vs `R30_style_refit`: **5/5 metrics improved** (`MAE -1.011%`, `RMSE -0.708%`, `MAPE -32.142%`, `Masked>=1e4 -0.688%`, `Masked>=1e5 -0.502%`, **5-metric mean reduction `-7.010%`**).

## 4. Exported Formal Competition CSVs (`origin=1728`, `289` steps × `273` grids)

1. `grid273_R70_SEVEN_FAMILY_GRAND_PARETO.csv` (`sha256 = d21356a32bfbd049...`)
2. `grid273_R70_PEAK_BOOST_500K.csv` (`sha256 = 030ff077e0e0f6f4...`)
3. `grid273_R70_INCUMBENT_TOTO2_BRIDGE.csv` (`sha256 = 45655d4fad30037c...`)
