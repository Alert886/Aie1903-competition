# model_round_20261024

Residual / gated fusion **onto GitHub recommended** `matched_mean_exclude_M6` (not G).

## Protocol
1. Fit α / cal / gate / expert (and learnable mix weights) on **DEV only**
2. Blind-check the DEV-selected recipe on **CONFIRM**
3. Report **ALL_SIX**; freeze only if DEV+CONFIRM+ALL_SIX pass preferred gates vs matched

## Run
```bash
python run_all.py
```
