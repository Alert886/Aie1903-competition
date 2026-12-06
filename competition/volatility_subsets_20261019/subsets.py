"""Repository-standard protected subsets applied to both volatility designs (centred and load-gated).

Registered after both designs failed the four-metric rule on DEV with only all-five protection. Objective is the DEV
mean-reference ratio; feasibility adds the usual 1.02 caps and requires the DEV metric means vs current to be <= 1 for
every protected metric (all five, or each four-metric subset). Controls are selected with the same subset and objective.
"""
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'volatility_decision_20261019'))
sys.path.insert(0, str(P / 'volatility_gate_20261019'))
import decision as centred
import gated
from decision import DEV, CONF, ALL, FINAL, H, TOL, SYSTEMS, STRUCTURES, CAL, summary, metrics, METRICS, sha, write_json, read_json

EXCLUDES = [None, 0, 1, 2, 3, 4]
DESIGNS = [('centred', None)] + [('gated', t) for t in gated.THRESHOLDS]


def kappa_grid(design):
    return centred.KAPPA if design == 'centred' else gated.KAPPA


def surface(data, system, design, t, structure, variant):
    if design == 'centred':
        return centred.surfaces(data, system, structure, DEV, permute=(variant == 'permuted'))
    return gated.surfaces(data, system, structure, t, variant, DEV)


def choose(s, system, excluded, kappa, kappa_mask=None):
    spec = SYSTEMS[system]
    protected = [i for i in range(5) if i != excluded]
    feasible = np.all([np.all(x <= 1.02 + TOL, axis=(2, 3)) for x in s.values()], axis=0)
    feasible &= np.all(s['current'].mean(axis=2)[..., protected] <= 1 + TOL, axis=-1)
    if kappa_mask is not None:
        feasible &= kappa_mask[:, None]
    score = np.where(feasible, s[spec['mean_reference']].mean(axis=(2, 3)), np.inf)
    a, b = np.unravel_index(np.argmin(score), score.shape)
    return dict(kappa=float(kappa[a]), cal=float(CAL[b]), feasible=bool(np.isfinite(score[a, b])),
                **{name: summary(x[a, b]) for name, x in s.items()})


def register():
    if (ROOT / 'protocol.json').exists():
        raise SystemExit('already registered')
    write_json(ROOT / 'protocol.json', dict(
        created_unix=time.time(), status='registered_before_this_selection_rule_was_evaluated',
        motivation='Both volatility designs were evaluated on DEV with all-five protection only; the repository standard uses six protected subsets. CONF has not been read by any volatility design.',
        designs=[dict(design=d, threshold=t) for d, t in DESIGNS], structures=STRUCTURES, excludes=EXCLUDES,
        selection_per_row='Grid point minimising DEV mean-reference ratio subject to every DEV fold-metric <= 1.02 vs every reference and DEV metric means vs current <= 1 on the protected subset.',
        controls='Same subset and objective on: kappa = 0 slice (calibration only); permuted v; and for gated designs constant v.',
        dev_gate='kappa > 0; vs current: >=4 strict metric wins, positive gain, >=2/3 folds, worst single <=2%; fusion also eligible vs fixed target; DEV mean-reference gain above every matched control of the same design, threshold, structure and subset.',
        freeze='At most one per system: 5 current metric wins first, then DEV mean-reference gain, then name.',
        acceptance='Six windows vs every reference: >=4 metric wins, positive gain, >=4/6 folds, every fold-metric <= 1.02. No change after CONF.',
        sources={'subsets.py': sha(ROOT / 'subsets.py'), 'decision.py': sha(P / 'volatility_decision_20261019/decision.py'),
                 'gated.py': sha(P / 'volatility_gate_20261019/gated.py')}))
    print('registered')


def guard():
    p = read_json(ROOT / 'protocol.json')
    for name, path in [('subsets.py', ROOT / 'subsets.py'), ('decision.py', P / 'volatility_decision_20261019/decision.py'),
                       ('gated.py', P / 'volatility_gate_20261019/gated.py')]:
        if p['sources'][name] != sha(path):
            raise SystemExit(name + ' changed after registration')
    return centred.guard()


def develop():
    data = guard()
    if (ROOT / 'runs/development.json').exists():
        raise SystemExit('development already run')
    result = {}
    for system in SYSTEMS:
        mr = SYSTEMS[system]['mean_reference']
        rows = []
        for design, t in DESIGNS:
            kappa = kappa_grid(design)
            for structure in STRUCTURES:
                main = surface(data, system, design, t, structure, 'volatility')
                controls = {'permuted': surface(data, system, design, t, structure, 'permuted')}
                if design == 'gated':
                    controls['constant'] = surface(data, system, design, t, structure, 'constant')
                for excluded in EXCLUDES:
                    row = choose(main, system, excluded, kappa)
                    ctl = {'calibration_only': choose(main, system, excluded, kappa, kappa_mask=kappa == 0)}
                    ctl.update({k: choose(v, system, excluded, kappa) for k, v in controls.items()})
                    tag = design if t is None else f'{design}_t{int(t)}'
                    name = f"{tag}_{structure}_exclude_{'none' if excluded is None else METRICS[excluded]}"
                    c = row['current']
                    ok = (row['feasible'] and row['kappa'] > 0 and c['metric_wins'] >= 4 and c['mean_gain_percent'] > 1e-6
                          and c['fold_wins'] >= 2 and c['worst_single_deterioration_percent'] <= 2 + 1e-6)
                    if system == 'fusion':
                        f = row['fixed_target']
                        ok = ok and f['metric_wins'] >= 4 and f['fold_wins'] >= 2 and f['mean_gain_percent'] > 1e-6
                    best = max(v[mr]['mean_gain_percent'] for v in ctl.values())
                    ok = ok and row[mr]['mean_gain_percent'] > best + 1e-6
                    rows.append(dict(name=name, design=design, threshold=t, structure=structure, excluded=excluded,
                                     **row, controls=ctl, eligible=bool(ok)))
                    print(system, name, 'kappa', row['kappa'], 'cal', row['cal'], 'current', round(c['mean_gain_percent'], 4),
                          c['metric_wins'], c['fold_wins'], mr, round(row[mr]['mean_gain_percent'], 4),
                          'best control', round(best, 4), 'ELIGIBLE' if ok else '')
        result[system] = rows
    write_json(ROOT / 'runs/development.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'), systems=result))


def freeze():
    guard()
    if (ROOT / 'runs/frozen.json').exists():
        raise SystemExit('already frozen')
    dev = read_json(ROOT / 'runs/development.json')
    selected = {}
    for system, rows in dev['systems'].items():
        mr = SYSTEMS[system]['mean_reference']
        eligible = sorted([r for r in rows if r['eligible']],
                          key=lambda r: (r['current']['metric_wins'] != 5, -r[mr]['mean_gain_percent'], r['name']))
        selected[system] = [{k: r[k] for k in ['name', 'design', 'threshold', 'structure', 'excluded', 'kappa', 'cal']} for r in eligible[:1]]
    write_json(ROOT / 'runs/frozen.json', dict(created_unix=time.time(), protocol_sha256=sha(ROOT / 'protocol.json'),
                                                development_sha256=sha(ROOT / 'runs/development.json'),
                                                selected=selected, CONF_not_read=True))
    print('FROZEN', {k: [r['name'] for r in v] for k, v in selected.items()})


def predict(data, system, r, o):
    p = centred.load(SYSTEMS[system]['base'], o)
    v = centred.volatility(data.values[:o], o, r['structure'])
    if r['design'] == 'centred':
        return p * centred.factor(v, r['kappa'], r['cal'])
    return p * gated.factor(v, p, r['threshold'], r['kappa'], r['cal'])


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
                pred[o] = predict(data, system, r, o)
                if not np.isfinite(pred[o]).all() or (pred[o] < 0).any():
                    raise ValueError('invalid prediction')
                if o != FINAL:
                    y = data.values[o:o + H]
                    m = metrics(y, pred[o])
                    for name, pattern in spec['references'].items():
                        b = metrics(y, centred.load(pattern, o))
                        fold[name].append([m[k] / b[k] for k in METRICS])
            six = {name: summary(v) for name, v in fold.items()}
            checks = {name: bool(s['metric_wins'] >= 4 and s['mean_gain_percent'] > 1e-6 and s['fold_wins'] >= 4
                                 and s['worst_single_deterioration_percent'] <= 2 + 1e-6) for name, s in six.items()}
            folder = ROOT / 'runs/final' / system / r['name']
            folder.mkdir(parents=True, exist_ok=True)
            files = {}
            for o, a in pred.items():
                path = folder / f'{o}.npy'
                np.save(path, a)
                files[str(o)] = dict(path=path.relative_to(P).as_posix(), sha256=sha(path))
            csv = folder / 'candidate_official.csv'
            write_official(csv, pred[FINAL], data.timestamps[FINAL:].strftime('%Y-%m-%d %H:%M:%S').tolist(), data.columns)
            out[system].append(dict(**r, six_windows=six, checks=checks, accepted=bool(all(checks.values())),
                                    predictions=files, csv=dict(path=csv.relative_to(P).as_posix(), sha256=sha(csv))))
            for name, s in six.items():
                print(system, r['name'], name, round(s['mean_gain_percent'], 4), s['metric_wins'], s['fold_wins'],
                      round(s['worst_single_deterioration_percent'], 3), {k: round(x, 3) for k, x in s['metric_gain_percent'].items()},
                      'ACCEPT' if checks[name] else 'fail')
    write_json(ROOT / 'runs/confirmation.json', dict(frozen_sha256=sha(ROOT / 'runs/frozen.json'), systems=out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'develop', 'freeze', 'confirm'])
    globals()[ap.parse_args().mode]()
