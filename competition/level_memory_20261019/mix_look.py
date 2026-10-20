"""DEV-only look at mixing the fusion default with the pure champion. Not a registered candidate."""
from pathlib import Path
import sys
import numpy as np
P = Path('/ai/aiaiai/aie1903-next-20261013')
sys.path.insert(0, str(P / 'lstm_scratch'))
from lstm_lab.core import metrics, METRICS
origins = [720, 864, 1008]
fusion = {o: np.load(P / f'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/{o}.npy') for o in origins}
pure = {o: np.load(P / f'volatility_subsets_20261019/runs/final/pure/gated_t300000_cell_block_exclude_M3/{o}.npy') for o in origins}
target = {o: np.load(P / f'accuracy_seed_next/runs/objective_blend/equal_average/{o}.npy') for o in origins}
values = np.loadtxt(P / 'lstm_scratch/data/cell_217_train.csv', delimiter=',', skiprows=1, usecols=range(1, 218))
for w in [0.02, 0.05, 0.1, 0.2]:
    rows_c, rows_t = [], []
    for o in origins:
        y = values[o:o + 289]
        pred = (1 - w) * fusion[o] + w * pure[o]
        a, b, c = metrics(y, pred), metrics(y, fusion[o]), metrics(y, target[o])
        rows_c.append([a[k] / b[k] for k in METRICS])
        rows_t.append([a[k] / c[k] for k in METRICS])
    rc, rt = np.array(rows_c), np.array(rows_t)
    print('w', w, 'vs current %.4f%% %d/5' % (100 * (1 - rc.mean()), int((rc.mean(0) < 1).sum())),
          {k: round(float(v), 3) for k, v in zip(METRICS, 100 * (1 - rc.mean(0)))},
          '| vs target %.4f%% %d/5' % (100 * (1 - rt.mean()), int((rt.mean(0) < 1).sum())))
