"""One causal scale probe for the pure champion. No training and no new coefficient."""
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
PREVIOUS = {864: 576, 1008: 720}
H = 289
SCALES = np.exp(np.linspace(np.log(0.8), np.log(1.25), 25))
FACTOR = 0.5
CLIP = np.log(1.5)
TOL = 1e-8
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
CHAMPION = 'volatility_subsets_20261019/runs/final/pure/gated_t300000_cell_block_exclude_M3/{o}.npy'


def contributions(y, p, reference):
    err = np.abs(p - y)
    out = err.sum(0) / reference['abs'] + (err ** 2).sum(0) / reference['sq'] + (err / y).sum(0) / reference['ape']
    for key, threshold in (('m3', 3e5), ('m6', 1e6)):
        mask = y >= threshold
        out = out + (err / y * mask).sum(0) / reference[key]
    return out


def best_scale(y, base):
    err = np.abs(base - y)
    reference = dict(abs=err.sum(), sq=(err ** 2).sum(), ape=(err / y).sum(),
                     m3=(err / y * (y >= 3e5)).sum(), m6=(err / y * (y >= 1e6)).sum())
    losses = np.stack([contributions(y, base * s, reference) for s in SCALES])
    return SCALES[losses.argmin(0)]


def ranks(x):
    order = np.argsort(x, kind='mergesort')
    out = np.empty(len(x))
    out[order] = np.arange(len(x))
    for value in np.unique(x):
        tie = x == value
        out[tie] = out[tie].mean()
    return out


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def register():
    if (ROOT / 'protocol.json').exists():
        raise SystemExit('already registered')
    files = {CHAMPION.format(o=o): sha(P / CHAMPION.format(o=o)) for o in [576, 720, 864, 1008]}
    write_json(ROOT / 'protocol.json', dict(
        created_unix=time.time(), status='registered_before_diagnostic', origins=DEV, previous=PREVIOUS,
        champion=CHAMPION, scales=SCALES.tolist(), factor=FACTOR, clip=CLIP,
        scale_rule='On a completed previous window only, pick one of 25 multipliers per cell by the summed normalised five-metric contributions. Apply exp(0.5*clip(log s, +-log 1.5)) to the current champion. Origin 720 has no complete previous champion forecast and stays unchanged.',
        same_signal='Pooled Spearman of log s against the previous window mean log(actual/forecast). At least 0.85 means this is the already rejected level-memory signal; stop and do not interpret the score.',
        gate='Otherwise pass only if DEV mean gain is at least 0.15%, at least four metrics improve including MAPE and at least two of RMSE/M3/M6, both 864 and 1008 improve, and no single fold-metric deteriorates by more than 2%.',
        sources={'scale.py': sha(ROOT / 'scale.py'), 'train_csv': TRAIN_SHA}, input_sha256=files))
    print('registered')


def run():
    p = read_json(ROOT / 'protocol.json')
    if p['sources']['scale.py'] != sha(ROOT / 'scale.py'):
        raise SystemExit('source changed after registration')
    for name, h in p['input_sha256'].items():
        if sha(P / name) != h:
            raise SystemExit('input changed: ' + name)
    if (ROOT / 'diagnostic.json').exists():
        raise SystemExit('already run')
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    logs, errors, rows, folds = [], [], [], []
    for o in DEV:
        current = np.load(P / CHAMPION.format(o=o), allow_pickle=False).astype(np.float64)
        y = data.values[o:o + H]
        if o not in PREVIOUS:
            pred = current
            folds.append(dict(origin=o, corrected=False))
        else:
            prev = PREVIOUS[o]
            old = np.load(P / CHAMPION.format(o=prev), allow_pickle=False).astype(np.float64)
            actual = data.values[prev:prev + H]
            s = best_scale(actual, old)
            pred = current * np.exp(FACTOR * np.clip(np.log(s), -CLIP, CLIP))[None, :]
            logs.append(np.log(s))
            errors.append((np.log(actual) - np.log(np.maximum(old, 1.0))).mean(0))
            folds.append(dict(origin=o, previous=prev, corrected=True))
        a, b = metrics(y, pred), metrics(y, current)
        rows.append([a[k] / b[k] for k in METRICS])
        folds[-1]['gain_percent'] = float(100 * (1 - np.mean(rows[-1])))
    r = np.array(rows)
    mean = r.mean(0)
    wins = [k for k, x in zip(METRICS, mean) if x < 1 - TOL]
    rho = spearman(np.concatenate(logs), np.concatenate(errors))
    same_signal = rho >= 0.85
    passed = (not same_signal and 100 * (1 - r.mean()) >= 0.15 and len(wins) >= 4 and 'MAPE' in wins
              and len({'RMSE', 'M3', 'M6'} & set(wins)) >= 2
              and all(f['gain_percent'] > 0 for f in folds if f['corrected'])
              and 100 * (r.max() - 1) <= 2)
    write_json(ROOT / 'diagnostic.json', dict(
        protocol_sha256=sha(ROOT / 'protocol.json'), pooled_spearman=rho, same_signal=bool(same_signal),
        mean_gain_percent=float(100 * (1 - r.mean())), metric_gain_percent=dict(zip(METRICS, (100 * (1 - mean)).tolist())),
        metric_wins=len(wins), wins=wins, folds=folds, ratios=r.tolist(),
        worst_single_deterioration_percent=float(max(0.0, 100 * (r.max() - 1))), passed=bool(passed)))
    print('spearman', round(rho, 4), 'same_signal' if same_signal else 'distinct',
          'gain', round(100 * (1 - r.mean()), 4), wins, [round(f['gain_percent'], 4) for f in folds],
          'PASS' if passed else 'STOP')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'run'])
    {'register': register, 'run': run}[ap.parse_args().mode]()
