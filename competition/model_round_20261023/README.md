# model_round_20261023

Log-space soft-peak × high-traffic seasonal fusion onto current G, plus tiny calibrate.

## Result
DEV + CONFIRM + ALL_SIX can pass `preferred_four/five`. New candidate is written under `runs/final/` only; **default G CSV is not overwritten**.

## Run
```bash
python run_all.py
```

## Method
1. Expert: seasonal geometric  
2. Gate: soft peak hours (centers 10h / 19h) × high traffic steps (above median of G mean level)  
3. Blend in `log1p` space with small α  
4. Global calibrate factor ≈ 0.9993–0.9998 to recover MAPE
