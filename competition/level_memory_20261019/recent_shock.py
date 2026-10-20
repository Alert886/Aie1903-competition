"""Is the current default's per-cell error predicted by the last few hours versus yesterday?"""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path('/ai/aiaiai/aie1903-next-20261013')
values = pd.read_csv(P / 'lstm_scratch/data/cell_217_train.csv').iloc[:, 1:].to_numpy(float)
forecasts = {o: np.load(P / f'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/{o}.npy') for o in [720, 864, 1008]}


def shock(origin, hours):
    n = hours * 12
    recent = values[origin - n:origin]
    yesterday = values[origin - 288 - n:origin - 288]
    return np.log(recent.mean(0)) - np.log(yesterday.mean(0))


def error(origin):
    y = values[origin:origin + 288]
    f = forecasts[origin][:288]
    return np.log(y.mean(0)) - np.log(f.mean(0))


def ranks(x):
    order = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


for hours in [1, 3, 6]:
    rhos = [spearman(shock(o, hours), error(o)) for o in forecasts]
    print(f'last {hours}h vs yesterday, spearman with next-day log level error:', [round(r, 3) for r in rhos], 'mean', round(float(np.mean(rhos)), 3))

# One fixed correction: multiply the forecast by exp(0.5 * 3h shock), clipped, and score five metrics.
import sys
sys.path.insert(0, str(P / 'lstm_scratch'))
from lstm_lab.core import metrics, METRICS
clip = np.log(1.5)
rows = []
for o, f in forecasts.items():
    y = values[o:o + 289]
    factor = np.exp(np.clip(0.5 * shock(o, 3), -clip, clip))
    pred = f * factor[None, :]
    a, b = metrics(y, pred), metrics(y, f)
    rows.append([a[k] / b[k] for k in METRICS])
r = np.array(rows)
print('fixed 0.5 * 3h shock: mean gain %.4f%% wins %d' % (100 * (1 - r.mean()), int((r.mean(0) < 1).sum())))
print({k: round(float(v), 3) for k, v in zip(METRICS, 100 * (1 - r.mean(0)))})
print('fold gains', [round(float(100 * (1 - x.mean())), 3) for x in r])
