"""Pre-training gate for a causal phase-warp LSTM head. CPU only, no fitting of models."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / 'lstm_scratch'))
from lstm_lab.core import Data, metrics, METRICS, sha, write_json, read_json

DEV = [720, 864, 1008]
H = 289
P = 288
MAX_SHIFT = 12
SHIFTS = np.arange(-MAX_SHIFT, MAX_SHIFT + 1)
SCALES = np.exp(np.linspace(np.log(0.8), np.log(1.25), len(SHIFTS)))
PAST_FACTOR = 0.5
BESTPURE = PARENT / 'lstm_refine_20261018/runs/cache_final/head09_alpha0p25'
EXPECTED = {
    720: '6052724bda99c66e689139152b2cd3504dfb49aeddb4f8dec17c4db18599b779',
    864: '18c31a1257e5bdb74822fd842f86f3f7c0c65452b5b1f33c0782010e1b2dc2e5',
    1008: 'a4ac3bb5a69020245e94b717cee8223f292ea6379d359faa0fcd52212cd108ed',
}
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
GATE = dict(
    oracle_shift_min_gain_percent=1.5,
    oracle_shift_min_fraction_of_oracle_scale=0.5,
    past_shift_min_gain_percent=0.3,
    past_shift_min_metric_wins=3,
    past_shift_min_fold_wins=2,
    past_rank_correlation_min=0.3,
)


def shift(pred, s):
    """Positive s delays the forecast pattern by s steps; edge rows are clamped, never extrapolated."""
    index = np.clip(np.arange(H)[:, None] - s[None, :], 0, H - 1)
    return np.take_along_axis(pred, index, axis=0)


def contributions(y, p, reference):
    """Per-cell additive shares of the five metric numerators, each normalised by the reference total."""
    err = np.abs(p - y)
    out = err.sum(0) / reference['abs'] + (err ** 2).sum(0) / reference['sq'] + (err / y).sum(0) / reference['ape']
    for key, threshold in (('m3', 3e5), ('m6', 1e6)):
        mask = y >= threshold
        out = out + (err / y * mask).sum(0) / reference[key]
    return out


def totals(y, p):
    err = np.abs(p - y)
    return dict(abs=err.sum(), sq=(err ** 2).sum(), ape=(err / y).sum(),
                m3=(err / y * (y >= 3e5)).sum(), m6=(err / y * (y >= 1e6)).sum())


def best_per_cell(y, base, candidates):
    reference = totals(y, base)
    losses = np.stack([contributions(y, c, reference) for c in candidates])
    return losses.argmin(0)


def past_lag(history, origin):
    """Lag of the last visible day against the mean of earlier visible days, from rows strictly before origin."""
    last = np.log(history[origin - P:origin])
    earlier = [np.log(history[origin - P * (k + 1):origin - P * k]) for k in range(1, origin // P)]
    reference = np.mean(earlier, axis=0)
    inner = np.arange(MAX_SHIFT, P - MAX_SHIFT)
    errors = np.stack([((last[inner] - reference[inner - s]) ** 2).sum(0) for s in SHIFTS])
    return SHIFTS[errors.argmin(0)]


def ranks(x):
    order = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for value in np.unique(x):
        tie = x == value
        r[tie] = r[tie].mean()
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def score(y, p, base, rows):
    a, b = metrics(y[rows], p[rows]), metrics(y[rows], base[rows])
    return np.array([a[k] / b[k] for k in METRICS])


def summary(ratios):
    ratios = np.asarray(ratios)
    mean = ratios.mean(0)
    return dict(mean_gain_percent=float(100 * (1 - ratios.mean())),
                metric_gain_percent=dict(zip(METRICS, (100 * (1 - mean)).tolist())),
                metric_wins=int((mean < 1 - 1e-8).sum()),
                fold_wins=int((ratios.mean(1) < 1 - 1e-8).sum()),
                fold_gain_percent=(100 * (1 - ratios.mean(1))).tolist(),
                worst_single_deterioration_percent=float(max(0.0, 100 * (ratios.max() - 1))))


def register():
    target = ROOT / 'protocol.json'
    if target.exists():
        raise SystemExit('protocol.json already registered; refusing to overwrite')
    write_json(target, dict(
        created_unix=time.time(), status='registered_before_diagnostic',
        purpose='Decide whether a causal phase-warp normal head may be trained. No model is trained here.',
        origins=DEV, reference='lstm_refine_20261018/runs/cache_final/head09_alpha0p25 (bestpure)',
        shifts=SHIFTS.tolist(), scales=SCALES.tolist(), past_factor=PAST_FACTOR,
        oracle_note='Oracle shift and oracle scale pick one value per cell per window using future truth. Upper bounds only; never used as features, selection or weights.',
        past_definition='Per cell, integer lag minimising squared log error between the last visible day and the mean of earlier visible days, over phases 12..275. Forecast is shifted by round(0.5*lag), clamped at edges.',
        slices=dict(all=[0, H], first96=[0, 96]),
        gate=GATE,
        gate_rule='Pass only if oracle shift mean gain >= 1.5%, oracle shift gain >= 0.5 x oracle scale gain, and (past shift gain >= 0.3% with >=3/5 metric wins and >=2/3 fold wins, or pooled Spearman(past lag, oracle shift) >= 0.3). Evaluated on all 289 steps.',
        on_fail='Stop the pure LSTM phase-warp route; no GPU training, no added shifts, factors or slices.',
        sources={'gate.py': sha(ROOT / 'gate.py'), 'train_csv': TRAIN_SHA,
                 **{f'bestpure/{o}.npy': EXPECTED[o] for o in DEV}},
    ))
    print('registered')


def run():
    protocol = read_json(ROOT / 'protocol.json')
    if protocol['sources']['gate.py'] != sha(ROOT / 'gate.py'):
        raise SystemExit('gate.py changed after registration')
    target = ROOT / 'diagnostic.json'
    if target.exists():
        raise SystemExit('diagnostic.json already exists; refusing to overwrite')
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data hash mismatch')
    slices = {name: np.arange(*bounds) for name, bounds in protocol['slices'].items()}
    results = {name: dict(oracle_shift=[], oracle_scale=[], past_shift=[]) for name in slices}
    oracle_all, past_all, folds = [], [], []
    for origin in DEV:
        path = BESTPURE / f'{origin}.npy'
        if sha(path) != EXPECTED[origin]:
            raise SystemExit(f'bestpure {origin} hash mismatch')
        base = np.load(path, allow_pickle=False).astype(np.float64)
        y = data.values[origin:origin + H]
        history = data.values[:origin]
        shifted = [shift(base, np.full(base.shape[1], s)) for s in SHIFTS]
        scaled = [base * c for c in SCALES]
        oracle_s = SHIFTS[best_per_cell(y, base, shifted)]
        oracle_c = SCALES[best_per_cell(y, base, scaled)]
        lag = past_lag(history, origin)
        past = np.rint(PAST_FACTOR * lag).astype(int)
        predictions = dict(oracle_shift=shift(base, oracle_s), oracle_scale=base * oracle_c[None, :],
                           past_shift=shift(base, past))
        for name, rows in slices.items():
            for key, p in predictions.items():
                results[name][key].append(score(y, p, base, rows))
        oracle_all.append(oracle_s)
        past_all.append(lag)
        folds.append(dict(origin=origin, clock=str(data.timestamps[origin].time()),
                          oracle_shift_histogram={int(s): int((oracle_s == s).sum()) for s in SHIFTS},
                          past_lag_histogram={int(s): int((lag == s).sum()) for s in SHIFTS},
                          spearman=spearman(lag, oracle_s)))
    report = {name: {key: summary(v) for key, v in group.items()} for name, group in results.items()}
    rho = spearman(np.concatenate(past_all), np.concatenate(oracle_all))
    full = report['all']
    checks = dict(
        oracle_shift_gain=full['oracle_shift']['mean_gain_percent'] >= GATE['oracle_shift_min_gain_percent'],
        shift_not_dominated_by_scale=full['oracle_shift']['mean_gain_percent']
        >= GATE['oracle_shift_min_fraction_of_oracle_scale'] * full['oracle_scale']['mean_gain_percent'],
        past_shift_gain=full['past_shift']['mean_gain_percent'] >= GATE['past_shift_min_gain_percent']
        and full['past_shift']['metric_wins'] >= GATE['past_shift_min_metric_wins']
        and full['past_shift']['fold_wins'] >= GATE['past_shift_min_fold_wins'],
        past_rank_correlation=rho >= GATE['past_rank_correlation_min'],
    )
    passed = checks['oracle_shift_gain'] and checks['shift_not_dominated_by_scale'] and (
        checks['past_shift_gain'] or checks['past_rank_correlation'])
    write_json(target, dict(protocol_sha256=sha(ROOT / 'protocol.json'), report=report, folds=folds,
                            pooled_spearman=rho, checks=checks, passed=bool(passed)))
    print('passed' if passed else 'failed', rho)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['register', 'run'])
    args = parser.parse_args()
    register() if args.action == 'register' else run()
