"""Label-free: does the frozen 1728 forecast already lift the Saturday level above recent weekdays?"""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
train = pd.read_csv(P / 'lstm_scratch/data/cell_217_train.csv', parse_dates=['timestamp']).set_index('timestamp')
values = train.to_numpy(float)
FORECASTS = {
    'new_default': 'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/1728.npy',
    'fixed_target': 'accuracy_seed_next/runs/objective_blend/equal_average/1728.npy',
    'pure_bestpure': 'lstm_refine_20261018/runs/cache_final/head09_alpha0p25/1728.npy',
}
# Same-clock weekday windows: 23:00 of day d to 23:00 of day d+1, for Mon-Thu nights (origins 576, 864, 1152, 1440).
windows = [values[o:o + 288] for o in [576, 864, 1152, 1440]]
weekday = np.exp(np.mean([np.log(w) for w in windows], axis=0))
for name, path in FORECASTS.items():
    f = np.load(P / path, allow_pickle=False)[:288]
    level = np.log(f.mean(0)) - np.log(weekday.mean(0))
    bands = [np.exp(np.median(np.log(f[a:b].mean(0)) - np.log(weekday[a:b].mean(0)))) for a, b in [(0, 96), (96, 192), (192, 288)]]
    print(f'{name}: forecast/weekday daily level median {np.exp(np.median(level)):.3f}; 23-07h {bands[0]:.3f}, 07-15h {bands[1]:.3f}, 15-23h {bands[2]:.3f}')
sunday = values[288 - 0 + 12 - 12 + 0:0] if False else None
sun = values[(train.index >= '2024-11-30 23:00') & (train.index < '2024-12-01 23:00')]
bands = [np.exp(np.median(np.log(sun[a:b].mean(0)) - np.log(weekday[a:b].mean(0)))) for a, b in [(0, 96), (96, 192), (192, 288)]]
level = np.log(sun.mean(0)) - np.log(weekday.mean(0))
print(f'observed Sat23:00->Sun23:00 / weekday: daily {np.exp(np.median(level)):.3f}; 23-07h {bands[0]:.3f}, 07-15h {bands[1]:.3f}, 15-23h {bands[2]:.3f}')
