"""Two untried corrections on the current fusion default. DEV only, fixed coefficients, no search."""
from pathlib import Path
import sys
import numpy as np
P = Path('/ai/aiaiai/aie1903-next-20261013')
sys.path.insert(0, str(P / 'lstm_scratch'))
from lstm_lab.core import metrics, METRICS
values = np.loadtxt(P / 'lstm_scratch/data/cell_217_train.csv', delimiter=',', skiprows=1, usecols=range(1, 218))
folder = P / 'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE'
forecast = {o: np.load(folder / f'{o}.npy') for o in [576, 720, 864, 1008]}
clip = np.log(1.5)


def show(name, rows):
    r = np.array(rows)
    print(name, 'gain %.4f%%' % (100 * (1 - r.mean())), 'wins', int((r.mean(0) < 1 - 1e-8).sum()),
          {k: round(float(v), 3) for k, v in zip(METRICS, 100 * (1 - r.mean(0)))},
          'folds', [round(float(100 * (1 - x.mean())), 3) for x in r])


def shock(origin):
    recent = values[origin - 36:origin]
    yesterday = values[origin - 288 - 36:origin - 288]
    return np.log(recent.mean(0)) - np.log(yesterday.mean(0))


rows = {lam: [] for lam in [-0.05, -0.1, -0.2]}
for o in [720, 864, 1008]:
    y = values[o:o + 289]
    base = forecast[o]
    for lam in rows:
        pred = base * np.exp(np.clip(lam * shock(o), -clip, clip))
        a, b = metrics(y, pred), metrics(y, base)
        rows[lam].append([a[k] / b[k] for k in METRICS])
for lam, item in rows.items():
    show(f'reversal {lam}', item)

clock_rows = []
for o, prev in [(864, 576), (1008, 720)]:
    y = values[o:o + 289]
    base = forecast[o]
    old = forecast[prev]
    actual = values[prev:prev + 289]
    # One curve for every cell: half the average log residual at each future step.
    curve = 0.5 * np.log(actual / np.maximum(old, 1.0)).mean(1)
    pred = base * np.exp(np.clip(curve, -clip, clip))[:, None]
    a, b = metrics(y, pred), metrics(y, base)
    clock_rows.append([a[k] / b[k] for k in METRICS])
show('shared clock from previous day', clock_rows)
