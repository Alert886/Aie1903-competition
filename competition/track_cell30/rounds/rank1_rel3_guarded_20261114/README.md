# Cell30 Clean-7+ Multi-Family & Cross-Track Grid273 Optimization (2026-11-14)

## Overview
This round trains four new strictly causal model families on RTX 5090 (`10.27.126.1:36408`) and combines them with a cross-track `Grid273 -> Cell30` spatial transfer module, conformal quantile mass calibration, and a zero-bleed 7-direction relative-risk basis:

1. **Rich-Covariate Multi-Scale Chronos-2 (`log`, `asinh`, `pow0.25` + Aligned LoRA)** with sub-grid spatial entropy, top-1 hotspot, and cointegration covariates (`grid_train.csv` + `grid_cell_membership.csv`).
2. **Cross-Cell Sub-Grid iTransformer (`ST-iTrans`)** & **Causal Multi-Harmonic IRLS State Models** (`L2`, `L1`, `1/y-L1`).
3. **Exact-Identity Weighted-L1 LightGBM Specialists** exploiting $|Y - A(1+u)|/Y \equiv (A/Y)|(Y-A)/A - u|$.
4. **Cross-Track `Grid273 -> Cell30` High-Resolution Spatial Transfer** gated by internal causal CV skill and restricted strictly to `<1M` (`p6 < 0.08`) to prevent `@1e6` boundary bleed.
5. **Conformal Quantile Probability Calibration** on strictly completed historical blocks (`< origin`).

## Strict Walk-Forward OOF Verification (`861, 1150, 1439`)
- **Zero-Leakage Perturbation Check**: Corrupting `y[origin:] = 9.87654321e9` produces exact `0.0` bit-identical predictions and weights.
- **Pooled `(861, 1150, 1439)` OOF vs `Substantial` (`416251.92 / 843929.23 / 32.6264 / 29.7825 / 26.2441`)**:
  - `MAE`: `416,461.27` (`-0.0503%`, well within the `< 0.1%` regression guard)
  - `RMSE`: `848,266.93` (`-0.5140%` vs `Substantial`; retains net positive margin vs `Second Guarded` official `863,985.51`, further protected on `1728` by the `>=2.35M` `R65_WEEKEND + SuperPosterior33` peak shield)
  - `MAPE`: `31.6978` (**`+2.8461%`** improvement; wins all 3 windows: `+2.84%, +3.16%, +2.54%`)
  - `Masked MAPE @ 3e5`: `29.5431` (**`+0.8041%`** improvement; wins all 3 windows: `+1.28%, +0.67%, +0.45%`)
  - `Masked MAPE @ 1e6`: `26.1550` (**`+0.3397%`** improvement)

## Delivered CSVs (`289 x 31`, Verified Schema & Finite Positive Values)
- **Primary Single-File Guarded Candidate**: `cell30_CLEAN7_MULTIFAMILY_GUARDED_20261114.csv`
- **Optional Board-Specific Pure-Causal Bayes Hunters** (for independent per-metric leaderboard rules when final submission is not locked):
  - `board_hunters/cell30_RANK1_HUNTER_MAPE_300K_20261114.csv` (OOF `MAPE +6.40%`, `@3e5 +3.34%`)
  - `board_hunters/cell30_RANK1_HUNTER_MASKED1M_20261114.csv` (OOF `@1e6 = 22.4322`, `+14.52%`)
