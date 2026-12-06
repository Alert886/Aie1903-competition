"""Zero-GPU gate for an empirical-Bayes amplitude anchor in the normal member. No training here."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'lstm_pure_next'))
sys.path.insert(0, str(P / 'volatility_decision_20261019'))
sys.path.insert(0, str(P / 'volatility_gate_20261019'))
from pure_lstm import seasonal, smooth
import decision as vd
import gated as vg
from lstm_lab.core import Data, metrics, METRICS, sha, write_json, read_json

DEV = [720, 864, 1008]
H, DAY = 289, 288
TOL = 1e-8
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
BESTPURE = 'lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy'
NORMAL = 'lstm_accuracy_next/runs/final/member2/equal_average/{o}.npy'
NORMAL_WEIGHT = 0.525
LAYER = dict(structure='cell_block', threshold=3e5, kappa=0.1, cal=0.0045)
STRETCH = [1.05, 1.10, 1.15, 1.20, 1.30]
GATE = dict(shape_slope_min=1.03, stretch_min_gain_percent=0.30, stretch_min_metric_wins=4, stretch_min_fold_wins=2,
            stretch_max_single_percent=2.0, alpha_margin_min=0.10, alpha_min=0.6)


def shape(log_values):
    """Within-day shape: subtract the per-cell mean of the first 288 steps."""
    return log_values - log_values[:DAY].mean(0, keepdims=True)


def slope(x, y):
    return float((x * y).sum() / (x * x).sum())


def seasonal_shape(values, origin):
    base = smooth(np.log1p(seasonal(values, origin))[None])[0]
    return shape(base)


def alpha_hat(values, cutoff):
    """Pseudo-backtest inside the prefix: fully observed day blocks o_k = cutoff - 288k with o_k >= 288."""
    num = den = 0.0
    k = 1
    while cutoff - DAY * k >= DAY:
        o = cutoff - DAY * k
        predicted = seasonal_shape(values[:o], o)[:DAY]
        actual = shape(np.log1p(values[o:o + DAY]))
        num += (predicted * actual).sum()
        den += (predicted * predicted).sum()
        k += 1
    return float(np.clip(num / den, 0.5, 1.5)) if den > 0 else None


def layer(values, origin, p):
    v = vd.volatility(values[:origin], origin, LAYER['structure'])
    return p * vg.factor(v, p, LAYER['threshold'], LAYER['kappa'], LAYER['cal'])


def register():
    if (ROOT / 'gate_protocol.json').exists():
        raise SystemExit('already registered')
    write_json(ROOT / 'gate_protocol.json', dict(
        created_unix=time.time(), status='registered_before_diagnostic', origins=DEV,
        champion='bestpure + frozen volatility layer ' + str(LAYER),
        D1='Within-day slope of log1p actual shape on log1p bestpure shape (per-cell mean of first 288 steps removed), per DEV window.',
        D3='Effective amplitude a_eff of the normal member (member2) against the smoothed log1p seasonal shape at the same origin; alpha_hat from prefix-only pseudo-backtests on full day blocks o_k = origin - 288k >= 288, clipped to [0.5, 1.5].',
        D4='Upper bound using DEV truth: stretch the normal member as expm1(m + a d) for a in ' + str(STRETCH) + ', replace its 0.525 share inside bestpure, apply the frozen layer, compare with the champion. Never a candidate.',
        gate=GATE,
        gate_rule='G1: D1 >= 1.03 on all three DEV windows. G2: some a gives >=4 metric wins, mean gain >=0.30%, >=2/3 folds, worst single <=2%, and wins include MAPE plus at least two of RMSE/M3/M6. G3: every DEV fold has alpha_hat - a_eff >= 0.10 and alpha_hat >= 0.6. All three required; otherwise no training.',
        sources={'gate.py': sha(ROOT / 'gate.py'), 'train_csv': TRAIN_SHA,
                 **{pat.format(o=o): sha(P / pat.format(o=o)) for pat in [BESTPURE, NORMAL] for o in DEV}}))
    print('registered')


def run():
    p = read_json(ROOT / 'gate_protocol.json')
    if p['sources']['gate.py'] != sha(ROOT / 'gate.py'):
        raise SystemExit('gate.py changed after registration')
    for name, h in p['sources'].items():
        if name.endswith('.npy') and sha(P / name) != h:
            raise SystemExit('input changed: ' + name)
    if (ROOT / 'gate.json').exists():
        raise SystemExit('already run')
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    folds, stretch = [], {a: [] for a in STRETCH}
    for o in DEV:
        b = np.load(P / BESTPURE.format(o=o), allow_pickle=False).astype(np.float64)
        n = np.load(P / NORMAL.format(o=o), allow_pickle=False).astype(np.float64)
        y = data.values[o:o + H]
        d1 = slope(shape(np.log1p(b)), shape(np.log1p(y)))
        s_hat = seasonal_shape(data.values[:o], o)
        a_eff = slope(s_hat, shape(np.log1p(n)))
        a_hat = alpha_hat(data.values, o)
        champion = layer(data.values, o, b)
        ref = metrics(y, champion)
        ln = np.log1p(n)
        m = ln[:DAY].mean(0, keepdims=True)
        for a in STRETCH:
            stretched = np.expm1(m + a * (ln - m))
            candidate = layer(data.values, o, b + NORMAL_WEIGHT * (stretched - n))
            s = metrics(y, candidate)
            stretch[a].append([s[k] / ref[k] for k in METRICS])
        folds.append(dict(origin=o, shape_slope_bestpure=d1, shape_slope_normal=slope(shape(ln), shape(np.log1p(y))),
                          a_eff=a_eff, alpha_hat=a_hat))
    rows = {}
    for a, r in stretch.items():
        r = np.array(r)
        mean = r.mean(0)
        wins = [k for k, x in zip(METRICS, mean) if x < 1 - TOL]
        rows[str(a)] = dict(mean_gain_percent=float(100 * (1 - r.mean())), metric_gain_percent=dict(zip(METRICS, (100 * (1 - mean)).tolist())),
                            metric_wins=len(wins), fold_wins=int((r.mean(1) < 1 - TOL).sum()),
                            worst_single_deterioration_percent=float(max(0.0, 100 * (r.max() - 1))),
                            qualifies=bool(len(wins) >= GATE['stretch_min_metric_wins'] and 100 * (1 - r.mean()) >= GATE['stretch_min_gain_percent']
                                           and (r.mean(1) < 1 - TOL).sum() >= GATE['stretch_min_fold_wins']
                                           and 100 * (r.max() - 1) <= GATE['stretch_max_single_percent']
                                           and 'MAPE' in wins and len({'RMSE', 'M3', 'M6'} & set(wins)) >= 2))
    g1 = all(f['shape_slope_bestpure'] >= GATE['shape_slope_min'] for f in folds)
    g2 = any(r['qualifies'] for r in rows.values())
    g3 = all(f['alpha_hat'] is not None and f['alpha_hat'] - f['a_eff'] >= GATE['alpha_margin_min'] and f['alpha_hat'] >= GATE['alpha_min'] for f in folds)
    write_json(ROOT / 'gate.json', dict(protocol_sha256=sha(ROOT / 'gate_protocol.json'), folds=folds, stretch=rows,
                                        G1=g1, G2=g2, G3=g3, passed=bool(g1 and g2 and g3)))
    for f in folds:
        print(f)
    for a, r in rows.items():
        print('stretch', a, round(r['mean_gain_percent'], 4), r['metric_wins'], r['fold_wins'],
              {k: round(x, 3) for k, x in r['metric_gain_percent'].items()}, 'Q' if r['qualifies'] else '')
    print('G1', g1, 'G2', g2, 'G3', g3, 'PASS' if g1 and g2 and g3 else 'STOP')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'run'])
    {'register': register, 'run': run}[ap.parse_args().mode]()
