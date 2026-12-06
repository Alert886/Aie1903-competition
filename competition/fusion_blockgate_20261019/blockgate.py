"""Zero-fit gate: apply the cached 30-minute Toto block ratio only where the current forecast is already high."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'lstm_scratch'))
from lstm_lab.core import Data, metrics, METRICS, sha, write_json, read_json

DEV = [720, 864, 1008]
H, K = 289, 6
TOL = 1e-8
ALPHA = 0.02
THRESHOLD = 1e6
CLIP = (0.5, 1.5)
SEED = 0
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
CURRENT = 'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/{o}.npy'
COARSE = 'foundation_temporal_20261018/runs/forecasts/raw_k6/{o}.npy'


def gate(g):
    return g ** 4 / (g ** 4 + THRESHOLD ** 4)


def ratio(g, q):
    fine = g[:288].reshape(-1, K, 217)
    mean = fine.mean(1)
    r = np.ones_like(mean)
    np.divide(q, mean, out=r, where=mean > 0)
    return np.clip(r, *CLIP)


def apply(g, r, scale):
    """scale is per fine step; point 289 is left unchanged."""
    out = g.copy()
    out[:288] = g[:288] * (1 + scale[:288] * (np.repeat(r, K, axis=0) - 1))
    return out


def summary(rows):
    r = np.array(rows)
    mean = r.mean(0)
    wins = [k for k, x in zip(METRICS, mean) if x < 1 - TOL]
    return dict(ratios=r.tolist(), mean_gain_percent=float(100 * (1 - r.mean())),
                metric_gain_percent=dict(zip(METRICS, (100 * (1 - mean)).tolist())),
                metric_wins=len(wins), wins=wins, fold_wins=int((r.mean(1) < 1 - TOL).sum()))


def register():
    if (ROOT / 'protocol.json').exists():
        raise SystemExit('already registered')
    files = {}
    for o in DEV:
        for pattern in (CURRENT, COARSE):
            files[pattern.format(o=o)] = sha(P / pattern.format(o=o))
    write_json(ROOT / 'protocol.json', dict(
        created_unix=time.time(), status='registered_before_diagnostic', origins=DEV, alpha=ALPHA, threshold=THRESHOLD,
        formula='r = clip(q / block_mean(g), 0.5, 1.5) on origin-anchored blocks of 6; s = g^4/(g^4+1e6^4); p = g*(1+alpha*s*(r-1)) on the first 288 points, point 289 unchanged.',
        probes=dict(main='s and r', shuffled=f'r permuted across cells inside each time block, seed {SEED}, s unchanged',
                    level='exp(beta*s), beta matched to the main probe mean log change on points with g >= 1e6'),
        gate='Continue only if the main probe wins >=4 metrics including MAPE and at least two of RMSE/M3/M6, the shuffled probe mean gain is not positive, and the level probe does not improve both MAPE and RMSE. Otherwise stop; no fit and no confirmation.',
        sources={'blockgate.py': sha(ROOT / 'blockgate.py'), 'train_csv': TRAIN_SHA}, input_sha256=files))
    print('registered')


def run():
    p = read_json(ROOT / 'protocol.json')
    if p['sources']['blockgate.py'] != sha(ROOT / 'blockgate.py'):
        raise SystemExit('source changed after registration')
    for name, h in p['input_sha256'].items():
        if sha(P / name) != h:
            raise SystemExit('input changed: ' + name)
    if (ROOT / 'diagnostic.json').exists():
        raise SystemExit('already run')
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    rng = np.random.default_rng(SEED)
    rows = {k: [] for k in ['main', 'shuffled', 'level']}
    for o in DEV:
        g = np.load(P / CURRENT.format(o=o), allow_pickle=False).astype(np.float64)
        q = np.load(P / COARSE.format(o=o), allow_pickle=False).astype(np.float64)
        if q.shape != (288 // K, 217) or g.shape != (H, 217):
            raise SystemExit(f'unexpected shape at {o}')
        y = data.values[o:o + H]
        base = metrics(y, g)
        s = gate(g)
        r = ratio(g, q)
        main = apply(g, r, ALPHA * s)
        shuffled = r.copy()
        for block in range(r.shape[0]):
            shuffled[block] = r[block, rng.permutation(217)]
        shuffled_p = apply(g, shuffled, ALPHA * s)
        mask = g[:288] >= THRESHOLD
        change = np.log(np.maximum(main[:288], 1.0) / np.maximum(g[:288], 1.0))
        beta = float(change[mask].mean() / s[:288][mask].mean()) if mask.any() and s[:288][mask].mean() > 0 else 0.0
        level = g * np.exp(beta * s)
        level[288] = g[288]
        for key, pred in [('main', main), ('shuffled', shuffled_p), ('level', level)]:
            m = metrics(y, pred)
            rows[key].append([m[k] / base[k] for k in METRICS])
    report = {k: summary(v) for k, v in rows.items()}
    main = report['main']
    passed = (main['metric_wins'] >= 4 and 'MAPE' in main['wins'] and len({'RMSE', 'M3', 'M6'} & set(main['wins'])) >= 2
              and report['shuffled']['mean_gain_percent'] <= 0
              and not ('MAPE' in report['level']['wins'] and 'RMSE' in report['level']['wins']))
    write_json(ROOT / 'diagnostic.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'), probes=report, passed=bool(passed)))
    for key, row in report.items():
        print(key, round(row['mean_gain_percent'], 4), row['metric_wins'], row['wins'],
              {k: round(v, 3) for k, v in row['metric_gain_percent'].items()})
    print('PASS' if passed else 'STOP')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'run'])
    {'register': register, 'run': run}[ap.parse_args().mode]()
