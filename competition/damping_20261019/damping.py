"""Level-preserving intraday amplitude calibration: one parameter a, applied to a frozen forecast.

The pure gate in ../lstm_amplitude_20261019 measured a within-day slope of about 0.91 for bestpure, i.e. forecast peaks and
troughs swing more than the truth they predict. Per cell, with m the mean log forecast over the first 288 steps,
p_a = exp(m + a (log p - m)), then rescaled so the arithmetic mean over the first 288 steps equals that of p.
The daily level is unchanged; only the split between peak and trough moves.
"""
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
CONF = [576, 1152, 1439]
ALL = sorted(DEV + CONF)
FINAL = 1728
H, DAY = 289, 288
TOL = 1e-8
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
FIXED = 'accuracy_seed_next/runs/objective_blend/equal_average/{o}.npy'
SYSTEMS = {
    'pure': dict(base='volatility_subsets_20261019/runs/final/pure/gated_t300000_cell_block_exclude_M3/{o}.npy',
                 references=dict(current='volatility_subsets_20261019/runs/final/pure/gated_t300000_cell_block_exclude_M3/{o}.npy'),
                 mean_reference='current'),
    'fusion': dict(base='calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/{o}.npy',
                   references=dict(current='calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/{o}.npy',
                                   fixed_target=FIXED),
                   mean_reference='fixed_target'),
}
AMPLITUDE = np.round(np.linspace(0.70, 1.10, 41), 4)
CAL = np.round(np.linspace(-0.01, 0.01, 41), 6)
WIDTHS = list(range(1, 27, 2))
EXCLUDES = [None, 0, 1, 2, 3, 4]


def damp(p, a):
    lp = np.log(np.maximum(p, 1.0))
    m = lp[:DAY].mean(0, keepdims=True)
    q = np.exp(m + a * (lp - m))
    return q * (p[:DAY].mean(0, keepdims=True) / q[:DAY].mean(0, keepdims=True))


def smooth(p, w):
    if w == 1:
        return p
    pad = np.pad(p, ((w // 2, w // 2), (0, 0)), mode='edge')
    c = np.concatenate([np.zeros((1, p.shape[1])), pad.cumsum(0)])
    return (c[w:] - c[:-w]) / w


TRANSFORMS = {
    'damping': (AMPLITUDE, lambda p, a: damp(p, a), 1.0),
    'calibration_only': (CAL, lambda p, c: p * (1 + c), 0.0),
    'smoothing': (np.array(WIDTHS), lambda p, w: smooth(p, int(w)), 1),
}


def load(pattern, o):
    a = np.load(P / pattern.format(o=o), allow_pickle=False).astype(np.float64)
    if a.shape != (H, 217) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError(pattern.format(o=o))
    return a


def summary(r):
    r = np.asarray(r)
    mean = r.mean(0)
    return dict(ratios=r.tolist(), mean_gain_percent=float(100 * (1 - r.mean())),
                metric_gain_percent=dict(zip(METRICS, (100 * (1 - mean)).tolist())),
                metric_wins=int((mean < 1 - TOL).sum()), fold_wins=int((r.mean(1) < 1 - TOL).sum()),
                worst_single_deterioration_percent=float(max(0.0, 100 * (r.max() - 1))))


def register():
    if (ROOT / 'protocol.json').exists():
        raise SystemExit('already registered')
    files = {}
    for spec in SYSTEMS.values():
        for pattern in {spec['base'], *spec['references'].values()}:
            for o in ALL + [FINAL]:
                files[pattern.format(o=o)] = sha(P / pattern.format(o=o))
    write_json(ROOT / 'protocol.json', dict(
        created_unix=time.time(), status='registered_before_any_target_read_of_this_design',
        motivation='Follow-up to the pure amplitude gate (../lstm_amplitude_20261019): within-day slope of bestpure on DEV truth was 0.906/0.908/0.919 and the prefix-only amplitude estimate 0.885/0.888/0.914. That gate only tested stretching (a > 1). This design was written after seeing those DEV slopes.',
        formula='p_a = exp(m + a (log max(p,1) - m)) per cell, m = mean over the first 288 steps; rescaled per cell so the arithmetic mean of the first 288 steps is unchanged. Step 289 uses the same m and scale.',
        systems=SYSTEMS, grid=AMPLITUDE.tolist(),
        selection='For each of six protected subsets (all five, or each four-metric subset): grid point minimising the DEV mean-reference ratio subject to every DEV fold-metric <= 1.02 vs every reference and DEV metric means vs current <= 1 on the subset. Identity points (a = 1, cal = 0, width 1) are allowed but never eligible.',
        controls=dict(calibration_only=f'p (1 + c), c on {len(CAL)}-point grid in [-0.01, 0.01]',
                      smoothing=f'centred moving average along time, width in {WIDTHS}'),
        dev_gate='Non-identity; vs current: >= 4 strict metric wins, positive gain, >= 2/3 folds, worst single <= 2%; fusion also eligible vs fixed target. DEV mean-reference gain must exceed the best eligible-form row of each control (0 if none).',
        freeze='At most one per system: 5 current metric wins first, then DEV mean-reference gain, then subset order.',
        acceptance='Six windows vs every reference: >= 4 strict metric wins, positive gain, >= 4/6 folds, every fold-metric <= 1.02. No change after CONF.',
        limitations='Six overlapping, repeatedly exposed windows; exploratory backtest.',
        sources={'damping.py': sha(ROOT / 'damping.py'), 'train_csv': TRAIN_SHA}, input_sha256=files))
    print('registered')


def guard():
    p = read_json(ROOT / 'protocol.json')
    if p['sources']['damping.py'] != sha(ROOT / 'damping.py'):
        raise SystemExit('damping.py changed after registration')
    for name, h in p['input_sha256'].items():
        if sha(P / name) != h:
            raise SystemExit('input changed: ' + name)
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    return data


def surface(data, system, transform):
    spec = SYSTEMS[system]
    grid, fn, _ = TRANSFORMS[transform]
    out = {name: np.empty((len(grid), len(DEV), 5)) for name in spec['references']}
    for i, o in enumerate(DEV):
        p = load(spec['base'], o)
        y = data.values[o:o + H]
        refs = {name: metrics(y, load(pattern, o)) for name, pattern in spec['references'].items()}
        for g, value in enumerate(grid):
            m = metrics(y, fn(p, value))
            for name, r in refs.items():
                out[name][g, i] = [m[k] / r[k] for k in METRICS]
    return out


def select(data, system, transform):
    spec = SYSTEMS[system]
    grid, _, identity = TRANSFORMS[transform]
    s = surface(data, system, transform)
    rows = []
    caps = np.all([np.all(x <= 1.02 + TOL, axis=(1, 2)) for x in s.values()], axis=0)
    for excluded in EXCLUDES:
        protected = [i for i in range(5) if i != excluded]
        feasible = caps & np.all(s['current'].mean(axis=1)[:, protected] <= 1 + TOL, axis=-1)
        score = np.where(feasible, s[spec['mean_reference']].mean(axis=(1, 2)), np.inf)
        g = int(np.argmin(score))
        value = float(grid[g])
        rep = {name: summary(x[g]) for name, x in s.items()}
        c = rep['current']
        ok = (np.isfinite(score[g]) and abs(value - identity) > 1e-12 and c['metric_wins'] >= 4 and c['mean_gain_percent'] > 1e-6
              and c['fold_wins'] >= 2 and c['worst_single_deterioration_percent'] <= 2 + 1e-6)
        if system == 'fusion':
            f = rep['fixed_target']
            ok = ok and f['metric_wins'] >= 4 and f['fold_wins'] >= 2 and f['mean_gain_percent'] > 1e-6
        rows.append(dict(transform=transform, excluded=excluded, value=value, feasible=bool(np.isfinite(score[g])),
                         eligible_form=bool(ok), **rep))
    return rows


def develop():
    data = guard()
    if (ROOT / 'runs/development.json').exists():
        raise SystemExit('development already run')
    result, frozen = {}, {}
    for system, spec in SYSTEMS.items():
        mr = spec['mean_reference']
        rows = {t: select(data, system, t) for t in TRANSFORMS}
        best_control = {t: max([r[mr]['mean_gain_percent'] for r in rows[t] if r['eligible_form']], default=0.0)
                        for t in ['calibration_only', 'smoothing']}
        candidates = []
        for r in rows['damping']:
            r['eligible'] = bool(r['eligible_form'] and all(r[mr]['mean_gain_percent'] > v + 1e-6 for v in best_control.values()))
            if r['eligible']:
                candidates.append(r)
        candidates.sort(key=lambda r: (r['current']['metric_wins'] != 5, -r[mr]['mean_gain_percent'], EXCLUDES.index(r['excluded'])))
        frozen[system] = [dict(value=r['value'], excluded=r['excluded']) for r in candidates[:1]]
        result[system] = dict(rows=rows, best_control=best_control)
        for t, rr in rows.items():
            for r in rr:
                c = r['current']
                print(system, t, 'exclude', r['excluded'], 'value', r['value'], 'current', round(c['mean_gain_percent'], 4), c['metric_wins'],
                      c['fold_wins'], {k: round(v, 3) for k, v in c['metric_gain_percent'].items()}, mr, round(r[mr]['mean_gain_percent'], 4),
                      'ELIGIBLE' if r.get('eligible') else ('form' if r['eligible_form'] else ''))
        print(system, 'best controls', best_control, 'FROZEN', frozen[system])
    write_json(ROOT / 'runs/development.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'), systems=result))
    write_json(ROOT / 'runs/frozen.json', dict(created_unix=time.time(), development_sha256=sha(ROOT / 'runs/development.json'),
                                                selected=frozen, CONF_not_read=True))


def confirm():
    data = guard()
    frozen = read_json(ROOT / 'runs/frozen.json')
    if frozen['development_sha256'] != sha(ROOT / 'runs/development.json'):
        raise SystemExit('development changed after freeze')
    if (ROOT / 'runs/confirmation.json').exists():
        raise SystemExit('already confirmed')
    sys.path.insert(0, str(P / 'foundation_gate_20261018'))
    from predict_frozen import write_official
    out = {}
    for system, rows in frozen['selected'].items():
        spec = SYSTEMS[system]
        out[system] = []
        for r in rows:
            pred = {o: damp(load(spec['base'], o), r['value']) for o in ALL + [FINAL]}
            six = {}
            for name, pattern in spec['references'].items():
                fold = []
                for o in ALL:
                    y = data.values[o:o + H]
                    a, b = metrics(y, pred[o]), metrics(y, load(pattern, o))
                    fold.append([a[k] / b[k] for k in METRICS])
                six[name] = summary(fold)
            checks = {k: bool(s['metric_wins'] >= 4 and s['mean_gain_percent'] > 1e-6 and s['fold_wins'] >= 4
                              and s['worst_single_deterioration_percent'] <= 2 + 1e-6) for k, s in six.items()}
            folder = ROOT / 'runs/final' / system / f"a{r['value']:.2f}"
            folder.mkdir(parents=True, exist_ok=True)
            files = {}
            for o, p in pred.items():
                np.save(folder / f'{o}.npy', p)
                files[str(o)] = sha(folder / f'{o}.npy')
            csv = folder / 'candidate_official.csv'
            write_official(csv, pred[FINAL], data.timestamps[FINAL:].strftime('%Y-%m-%d %H:%M:%S').tolist(), data.columns)
            out[system].append(dict(**r, six_windows=six, checks=checks, accepted=bool(all(checks.values())),
                                    predictions=files, csv=dict(path=csv.relative_to(P).as_posix(), sha256=sha(csv))))
            for name, s in six.items():
                print(system, r, name, round(s['mean_gain_percent'], 4), s['metric_wins'], s['fold_wins'],
                      round(s['worst_single_deterioration_percent'], 3), {k: round(v, 3) for k, v in s['metric_gain_percent'].items()},
                      'ACCEPT' if checks[name] else 'fail')
    write_json(ROOT / 'runs/confirmation.json', dict(frozen_sha256=sha(ROOT / 'runs/frozen.json'), systems=out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'develop', 'confirm'])
    globals()[ap.parse_args().mode]()
