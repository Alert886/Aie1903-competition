"""Read only known weekday truth and frozen legacy forecasts for this batch."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROADMAP = HERE.parent
ROOT = ROADMAP.parents[2]
ORIGINS = (861, 1150, 1439)
METRICS = ('MAE', 'RMSE', 'MAPE', 'MAPE_ge_300000', 'MAPE_ge_1000000')

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all() or (y <= 0).any() or (p < 0).any():
        raise ValueError('Invalid Cell30 scoring arrays')
    e = abs(y-p)
    if not (y >= 1e6).any():
        raise ValueError('The batch requires both masked populations')
    return np.array([e.mean(), np.sqrt(np.mean(e*e)),
                     *[100*np.mean(e[m]/y[m]) for m in (y > 0, y >= 3e5, y >= 1e6)]])

def keyed(row):
    return dict(zip(METRICS, map(float, row)))

def truth_cases():
    folder = ROADMAP.parent / 'second_guarded_residual_20261111'
    info = read(folder / 'weekday_proxies.json')
    path = folder / 'weekday_proxies.npz'
    assert info['sunday_labels'] == 'not_present'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256']
    with np.load(path, allow_pickle=False) as data:
        cases = {o: {k: data[f'{o}_{k}'].copy() for k in ('p', 'y', 'minutes')} for o in ORIGINS}
    for o, case in cases.items():
        assert case['y'].shape == (289, 30)
        np.testing.assert_allclose(scores(case['y'], case['p']), info['source_metrics'][str(o)], rtol=1e-12)
    return cases

def prediction(directory, origin, name):
    p = np.load(ROOT / directory / 'predictions' / str(origin) / (name+'.npy'), allow_pickle=False)
    assert p.shape == (289,30) and np.isfinite(p).all() and (p >= 0).all()
    return p

def comparison(cases, old, new):
    rows = {}
    for o in ORIGINS:
        a, b = scores(cases[o]['y'], old[o]), scores(cases[o]['y'], new[o])
        rows[str(o)] = {'old':keyed(a), 'new':keyed(b), 'gain_pct':keyed(100*(1-b/a))}
    y = np.concatenate([cases[o]['y'] for o in ORIGINS])
    a = scores(y, np.concatenate([old[o] for o in ORIGINS]))
    b = scores(y, np.concatenate([new[o] for o in ORIGINS]))
    return {'windows':rows, 'pooled':{'old':keyed(a), 'new':keyed(b), 'gain_pct':keyed(100*(1-b/a))},
            'original_per_window_001pct_gate':bool(all(min(v['gain_pct'].values()) >= .01 for v in rows.values()))}
