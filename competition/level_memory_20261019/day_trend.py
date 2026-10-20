"""Daily level of each 23:00-to-23:00 day relative to the Mon-Thu mean, plus the frozen Saturday forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
values = pd.read_csv(P / 'lstm_scratch/data/cell_217_train.csv', parse_dates=['timestamp']).iloc[:, 1:].to_numpy(float)
starts = {'Sat23->Sun23': 0, 'Sun23->Mon23': 288, 'Mon23->Tue23': 576, 'Tue23->Wed23': 864, 'Wed23->Thu23': 1152, 'Thu23->Fri23': 1440}
days = {k: values[o:o + 288] for k, o in starts.items()}
reference = np.exp(np.mean([np.log(days[k].mean(0)) for k in ['Mon23->Tue23', 'Tue23->Wed23', 'Wed23->Thu23']], axis=0))
for name, d in days.items():
    level = np.log(d.mean(0)) - np.log(reference)
    night = np.log(d[:96].mean(0)) - np.log(np.exp(np.mean([np.log(days[k][:96].mean(0)) for k in ['Mon23->Tue23', 'Tue23->Wed23', 'Wed23->Thu23']], axis=0)))
    print(f'{name}: daily {np.exp(np.median(level)):.3f} (IQR {np.exp(np.percentile(level, 25)):.3f}-{np.exp(np.percentile(level, 75)):.3f}), night {np.exp(np.median(night)):.3f}, total {d.sum() / 1e9:.1f}e9')
for name, path in {'new_default': 'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/1728.npy',
                   'pure_bestpure': 'lstm_refine_20261018/runs/cache_final/head09_alpha0p25/1728.npy'}.items():
    f = np.load(P / path, allow_pickle=False)[:288]
    level = np.log(f.mean(0)) - np.log(reference)
    print(f'forecast Fri23->Sat23 {name}: daily {np.exp(np.median(level)):.3f}, total {f.sum() / 1e9:.1f}e9')
