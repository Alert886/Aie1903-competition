"""Ratio of forecast to realized daily level in each backtest window, and the same statistic at 1728."""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
values = pd.read_csv(P / 'lstm_scratch/data/cell_217_train.csv', parse_dates=['timestamp']).iloc[:, 1:].to_numpy(float)
SYSTEMS = {'new_default': 'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/{o}.npy',
           'pure_bestpure': 'lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy'}
for name, pattern in SYSTEMS.items():
    print(name)
    for o in [576, 720, 864, 1008, 1152, 1439, 1728]:
        f = np.load(P / pattern.format(o=o), allow_pickle=False)[:288]
        last = values[o - 288:o]
        line = f'  {o}: forecast/previous-day total {f.sum() / last.sum():.3f}, median cell {np.exp(np.median(np.log(f.mean(0)) - np.log(last.mean(0)))):.3f}'
        if o + 288 <= 1728:
            y = values[o:o + 288]
            line += (f'; forecast/actual total {f.sum() / y.sum():.3f}, median cell {np.exp(np.median(np.log(f.mean(0)) - np.log(y.mean(0)))):.3f}'
                     f'; actual/previous-day total {y.sum() / last.sum():.3f}')
        print(line)
