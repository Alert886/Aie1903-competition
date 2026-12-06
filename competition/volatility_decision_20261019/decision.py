"""Volatility-aware decision layer: redistribute the metric-optimal shrink across cells by past volatility.

For lognormal noise y = f exp(e), e ~ N(0, s^2), the MAPE-optimal point is f exp(-s^2) while MAE keeps f and RMSE
prefers f exp(s^2/2). A single global shrink cannot serve stable and volatile cells at once. Here
p' = p * exp(-kappa (v - mean(v))) * (1 + cal), with v estimated only from the visible prefix.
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
    'fusion': dict(base='calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/{o}.npy',
                   references=dict(current='calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/{o}.npy',
                                   fixed_target=FIXED),
                   mean_reference='fixed_target'),
    'pure': dict(base='lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy',
                 references=dict(current='lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy'),
                 mean_reference='current'),
}
STRUCTURES = ['cell', 'cell_block']
BLOCKS = 6
KAPPA = np.linspace(0.0, 2.0, 81)
CAL = np.linspace(-0.005, 0.005, 21)
CLIP_CHANGE = np.log(3.0)
CLIP_FACTOR = np.log(1.5)
VMAX = 1.0
PROTECTED_WEIGHT = 0.05
PERMUTATION_SEED = 0


def volatility(values, origin, structure):
    """Half the variance of day-over-day log changes over the last visible day, per cell (and clock block)."""
    rows = np.arange(origin - DAY, origin)
    change = np.clip(np.log(values[rows]) - np.log(values[rows - DAY]), -CLIP_CHANGE, CLIP_CHANGE)
    if structure == 'cell':
        v = np.minimum(0.5 * change.var(0), VMAX)
        return np.broadcast_to(v, (H, values.shape[1]))
    block_of_row = ((rows % DAY) * BLOCKS) // DAY
    per_block = np.stack([np.minimum(0.5 * change[block_of_row == b].var(0), VMAX) for b in range(BLOCKS)])
    step_block = (((origin + np.arange(H)) % DAY) * BLOCKS) // DAY
    return per_block[step_block]


def factor(v, kappa, cal):
    return np.exp(np.clip(-kappa * (v - v.mean(axis=1, keepdims=True)), -CLIP_FACTOR, CLIP_FACTOR)) * (1 + cal)


def load(pattern, o):
    a = np.load(P / pattern.format(o=o), allow_pickle=False).astype(np.float64)
    if a.shape != (H, 217) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError(pattern.format(o=o))
    return a


def ratios(pred, y, refs):
    out = {}
    for name, r in refs.items():
        a, b = metrics(y, pred), metrics(y, r)
        out[name] = [a[k] / b[k] for k in METRICS]
    return out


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
    for system in SYSTEMS.values():
        for pattern in {system['base'], *system['references'].values()}:
            for o in ALL + [FINAL]:
                files[pattern.format(o=o)] = sha(P / pattern.format(o=o))
    write_json(ROOT / 'protocol.json', dict(
        created_unix=time.time(), status='registered_before_any_target_read', development=DEV, confirmation=CONF,
        systems=SYSTEMS, structures=STRUCTURES, blocks=BLOCKS,
        volatility='v = min(0.5 * var_t clip(log y_t - log y_{t-288}, +-log3), 1) over rows [origin-288, origin); cell_block computes it per cell and per 4-hour clock block and maps blocks to forecast steps by clock.',
        formula="p' = p * exp(clip(-kappa (v - mean_cells(v)), +-log1.5)) * (1 + cal); the cross-cell mean is taken per origin (and per step for cell_block), so the network level is unchanged when cal = 0.",
        grid=dict(kappa=KAPPA.tolist(), cal=CAL.tolist()),
        objectives=dict(mean='DEV mean of 15 fold-metric ratios vs the system mean reference',
                        protected=f'max over 5 DEV metric-mean ratios vs current + {PROTECTED_WEIGHT} * mean vs mean reference'),
        feasibility='Every DEV fold-metric ratio <= 1.02 vs every reference of the system.',
        controls=['calibration only: best feasible kappa=0 grid point under the mean objective',
                  f'permuted volatility: v permuted across cells with seed {PERMUTATION_SEED} (same permutation every origin), same grid and mean objective'],
        dev_gate='Versus current on DEV: >=4 metric wins, positive mean gain, >=2/3 folds, worst single <=2%; fusion also eligible vs fixed target. DEV mean-reference gain must exceed both controls of the same structure.',
        freeze='At most one per system. Order: 5 current metric wins first, then DEV mean-reference gain, then name.',
        acceptance='Six windows vs every reference: >=4 metric wins, positive gain, >=4/6 folds, every fold-metric <= 1.02. No change after CONF.',
        pure_note='The pure branch uses only the pure LSTM forecast and competition history.',
        limitations='Six overlapping, repeatedly exposed windows; exploratory backtest, not blind validation.',
        sources={'decision.py': sha(ROOT / 'decision.py'), 'train_csv': TRAIN_SHA}, input_sha256=files))
    print('registered')


def guard():
    p = read_json(ROOT / 'protocol.json')
    if p['sources']['decision.py'] != sha(ROOT / 'decision.py'):
        raise SystemExit('decision.py changed after registration')
    for name, h in p['input_sha256'].items():
        if sha(P / name) != h:
            raise SystemExit('input changed: ' + name)
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    return data


def surfaces(data, system, structure, origins, permute=False):
    """Fold-metric ratio surfaces over the (kappa, cal) grid for every reference."""
    spec = SYSTEMS[system]
    perm = np.random.default_rng(PERMUTATION_SEED).permutation(217)
    out = {name: np.empty((len(KAPPA), len(CAL), len(origins), 5)) for name in spec['references']}
    for i, o in enumerate(origins):
        base = load(spec['base'], o)
        y = data.values[o:o + H]
        refs = {name: load(pattern, o) for name, pattern in spec['references'].items()}
        v = volatility(data.values[:o], o, structure)
        if permute:
            v = v[:, perm]
        ref_metrics = {name: metrics(y, r) for name, r in refs.items()}
        for a, kappa in enumerate(KAPPA):
            shape = base * factor(v, kappa, 0.0)
            for b, cal in enumerate(CAL):
                m = metrics(y, shape * (1 + cal))
                for name in refs:
                    out[name][a, b, i] = [m[k] / ref_metrics[name][k] for k in METRICS]
    return out


def choose(surface, system, objective, kappa_mask=None):
    spec = SYSTEMS[system]
    feasible = np.all([np.all(s <= 1.02 + TOL, axis=(2, 3)) for s in surface.values()], axis=0)
    if kappa_mask is not None:
        feasible &= kappa_mask[:, None]
    mean_ref = surface[spec['mean_reference']].mean(axis=(2, 3))
    if objective == 'mean':
        score = mean_ref
    else:
        score = surface['current'].mean(axis=2).max(axis=-1) + PROTECTED_WEIGHT * mean_ref
    score = np.where(feasible, score, np.inf)
    a, b = np.unravel_index(np.argmin(score), score.shape)
    return dict(kappa=float(KAPPA[a]), cal=float(CAL[b]), feasible=bool(np.isfinite(score[a, b])),
                **{name: summary(s[a, b]) for name, s in surface.items()})


def develop():
    data = guard()
    if (ROOT / 'runs/development.json').exists():
        raise SystemExit('development already run')
    result = {}
    for system in SYSTEMS:
        rows, controls = [], {}
        for structure in STRUCTURES:
            surface = surfaces(data, system, structure, DEV)
            for objective in ['mean', 'protected']:
                rows.append(dict(name=f'{structure}_{objective}', structure=structure, objective=objective,
                                 **choose(surface, system, objective)))
            controls[f'{structure}_calibration_only'] = choose(surface, system, 'mean', kappa_mask=KAPPA == 0)
            controls[f'{structure}_permuted'] = dict(structure=structure, **choose(
                surfaces(data, system, structure, DEV, permute=True), system, 'mean'))
        result[system] = dict(candidates=rows, controls=controls)
        mr = SYSTEMS[system]['mean_reference']
        for r in rows:
            c = r['current']
            print(system, r['name'], 'kappa', r['kappa'], 'cal', r['cal'], 'current', round(c['mean_gain_percent'], 4),
                  c['metric_wins'], c['fold_wins'], round(c['worst_single_deterioration_percent'], 3),
                  mr, round(r[mr]['mean_gain_percent'], 4), r[mr]['metric_wins'])
        for name, c in controls.items():
            print(system, 'control', name, 'kappa', c['kappa'], 'cal', c['cal'], mr, round(c[mr]['mean_gain_percent'], 4))
    write_json(ROOT / 'runs/development.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'), systems=result))


def freeze():
    guard()
    if (ROOT / 'runs/frozen.json').exists():
        raise SystemExit('already frozen')
    dev = read_json(ROOT / 'runs/development.json')
    selected = {}
    for system, block in dev['systems'].items():
        mr = SYSTEMS[system]['mean_reference']
        eligible = []
        for r in block['candidates']:
            c = r['current']
            ok = (r['feasible'] and r['kappa'] > 0 and c['metric_wins'] >= 4 and c['mean_gain_percent'] > 1e-6
                  and c['fold_wins'] >= 2 and c['worst_single_deterioration_percent'] <= 2 + 1e-6)
            if system == 'fusion':
                t = r['fixed_target']
                ok = ok and t['metric_wins'] >= 4 and t['fold_wins'] >= 2 and t['mean_gain_percent'] > 1e-6
            controls = [block['controls'][f"{r['structure']}_{k}"][mr]['mean_gain_percent'] for k in ['calibration_only', 'permuted']]
            ok = ok and r[mr]['mean_gain_percent'] > max(controls) + 1e-6
            if ok:
                eligible.append(r)
        eligible.sort(key=lambda r: (r['current']['metric_wins'] != 5, -r[mr]['mean_gain_percent'], r['name']))
        selected[system] = [dict(name=r['name'], structure=r['structure'], kappa=r['kappa'], cal=r['cal']) for r in eligible[:1]]
    write_json(ROOT / 'runs/frozen.json', dict(created_unix=time.time(), protocol_sha256=sha(ROOT / 'protocol.json'),
                                                development_sha256=sha(ROOT / 'runs/development.json'),
                                                selected=selected, CONF_not_read=True))
    print('FROZEN', {k: [r['name'] for r in v] for k, v in selected.items()})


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
            pred, fold = {}, {name: [] for name in spec['references']}
            for o in ALL + [FINAL]:
                base = load(spec['base'], o)
                pred[o] = base * factor(volatility(data.values[:o], o, r['structure']), r['kappa'], r['cal'])
                if not np.isfinite(pred[o]).all() or (pred[o] < 0).any():
                    raise ValueError('invalid prediction')
                if o != FINAL:
                    refs = {name: load(pattern, o) for name, pattern in spec['references'].items()}
                    for name, v in ratios(pred[o], data.values[o:o + H], refs).items():
                        fold[name].append(v)
            six = {name: summary(v) for name, v in fold.items()}
            checks = {name: bool(s['metric_wins'] >= 4 and s['mean_gain_percent'] > 1e-6 and s['fold_wins'] >= 4
                                 and s['worst_single_deterioration_percent'] <= 2 + 1e-6) for name, s in six.items()}
            folder = ROOT / 'runs/final' / system / r['name']
            folder.mkdir(parents=True, exist_ok=True)
            files = {}
            for o, p in pred.items():
                path = folder / f'{o}.npy'
                np.save(path, p)
                files[str(o)] = dict(path=path.relative_to(P).as_posix(), sha256=sha(path))
            csv = folder / 'candidate_official.csv'
            write_official(csv, pred[FINAL], data.timestamps[FINAL:].strftime('%Y-%m-%d %H:%M:%S').tolist(), data.columns)
            out[system].append(dict(**r, six_windows=six, checks=checks, accepted=bool(all(checks.values())),
                                    predictions=files, csv=dict(path=csv.relative_to(P).as_posix(), sha256=sha(csv))))
            for name, s in six.items():
                print(system, r['name'], name, round(s['mean_gain_percent'], 4), s['metric_wins'], s['fold_wins'],
                      round(s['worst_single_deterioration_percent'], 3), 'ACCEPT' if checks[name] else 'fail')
    write_json(ROOT / 'runs/confirmation.json', dict(frozen_sha256=sha(ROOT / 'runs/frozen.json'), systems=out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'develop', 'freeze', 'confirm'])
    globals()[ap.parse_args().mode]()
