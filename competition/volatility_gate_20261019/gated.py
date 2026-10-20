"""Load-gated volatility shrink, registered after the centred layer in ../volatility_decision_20261019 failed on DEV.

A relative cut of size d at a point with forecast p costs MAE/RMSE in proportion to p, while its MAPE benefit does not
depend on p. So the volatility shrink is weighted by t/(p+t) with t taken from the official metric thresholds only:
p' = p * exp(-kappa * v * t/(p+t)) * (1 + cal). Nothing is raised by the volatility term.
"""
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'volatility_decision_20261019'))
import decision as base
from decision import (DEV, CONF, ALL, FINAL, H, TOL, TRAIN_SHA, SYSTEMS, STRUCTURES, CAL, CLIP_FACTOR,
                      PROTECTED_WEIGHT, PERMUTATION_SEED, volatility, load, summary, metrics, METRICS, sha,
                      write_json, read_json, Data)

THRESHOLDS = [3e5, 1e6]
KAPPA = np.linspace(0.0, 2.0, 81)
VARIANTS = ['volatility', 'constant', 'permuted']


def factor(v, p, t, kappa, cal):
    return np.exp(np.clip(-kappa * v * t / (p + t), -CLIP_FACTOR, 0.0)) * (1 + cal)


def signal(values, o, structure, variant):
    v = volatility(values, o, structure)
    if variant == 'constant':
        return np.full_like(v, v.mean())
    if variant == 'permuted':
        return v[:, np.random.default_rng(PERMUTATION_SEED).permutation(v.shape[1])]
    return v


def register():
    if (ROOT / 'protocol.json').exists():
        raise SystemExit('already registered')
    write_json(ROOT / 'protocol.json', dict(
        created_unix=time.time(), status='registered_before_any_target_read_of_this_design',
        motivation='Follow-up after ../volatility_decision_20261019 DEV: the centred volatility layer improved MAPE but raised stable high-flow cells and hurt M3/M6. This design was written after seeing that DEV result; CONF has not been read by either design.',
        formula="p' = p * exp(clip(-kappa * v * t/(p+t), -log1.5, 0)) * (1 + cal); v as in ../volatility_decision_20261019 (prefix only).",
        thresholds=THRESHOLDS, structures=STRUCTURES, grid=dict(kappa=KAPPA.tolist(), cal=CAL.tolist()),
        objectives=dict(mean='DEV mean of 15 fold-metric ratios vs the system mean reference',
                        protected=f'max over 5 DEV metric-mean ratios vs current + {PROTECTED_WEIGHT} * mean vs mean reference'),
        fits='2 thresholds x 2 structures x 2 objectives = 8 per system.',
        controls='Per threshold and structure, mean objective: constant v (cross-cell mean, i.e. pure load-gated shrink) and permuted v (seed 0). Calibration-only is kappa = 0 of any row.',
        dev_gate='Versus current on DEV: >=4 metric wins, positive gain, >=2/3 folds, worst single <=2%; fusion also eligible vs fixed target. DEV mean-reference gain must exceed constant, permuted and calibration-only controls of the same threshold and structure.',
        freeze='At most one per system: 5 current metric wins first, then DEV mean-reference gain, then name.',
        acceptance='Six windows vs every reference: >=4 metric wins, positive gain, >=4/6 folds, every fold-metric <= 1.02. No change after CONF.',
        sources={'gated.py': sha(ROOT / 'gated.py'), 'decision.py': sha(P / 'volatility_decision_20261019/decision.py'),
                 'base_protocol': sha(P / 'volatility_decision_20261019/protocol.json'), 'train_csv': TRAIN_SHA}))
    print('registered')


def guard():
    p = read_json(ROOT / 'protocol.json')
    if p['sources']['gated.py'] != sha(ROOT / 'gated.py') or p['sources']['decision.py'] != sha(P / 'volatility_decision_20261019/decision.py'):
        raise SystemExit('source changed after registration')
    return base.guard()


def surfaces(data, system, structure, t, variant, origins):
    spec = SYSTEMS[system]
    out = {name: np.empty((len(KAPPA), len(CAL), len(origins), 5)) for name in spec['references']}
    for i, o in enumerate(origins):
        p = load(spec['base'], o)
        y = data.values[o:o + H]
        refs = {name: metrics(y, load(pattern, o)) for name, pattern in spec['references'].items()}
        v = signal(data.values[:o], o, structure, variant)
        for a, kappa in enumerate(KAPPA):
            shaped = p * factor(v, p, t, kappa, 0.0)
            for b, cal in enumerate(CAL):
                m = metrics(y, shaped * (1 + cal))
                for name, r in refs.items():
                    out[name][a, b, i] = [m[k] / r[k] for k in METRICS]
    return out


def choose(surface, system, objective, kappa_mask=None):
    spec = SYSTEMS[system]
    feasible = np.all([np.all(s <= 1.02 + TOL, axis=(2, 3)) for s in surface.values()], axis=0)
    if kappa_mask is not None:
        feasible &= kappa_mask[:, None]
    mean_ref = surface[spec['mean_reference']].mean(axis=(2, 3))
    score = mean_ref if objective == 'mean' else surface['current'].mean(axis=2).max(axis=-1) + PROTECTED_WEIGHT * mean_ref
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
        mr = SYSTEMS[system]['mean_reference']
        rows, controls = [], {}
        for t in THRESHOLDS:
            for structure in STRUCTURES:
                tag = f'{structure}_t{int(t)}'
                surface = surfaces(data, system, structure, t, 'volatility', DEV)
                for objective in ['mean', 'protected']:
                    rows.append(dict(name=f'{tag}_{objective}', structure=structure, threshold=t, objective=objective,
                                     **choose(surface, system, objective)))
                controls[f'{tag}_calibration_only'] = choose(surface, system, 'mean', kappa_mask=KAPPA == 0)
                for variant in ['constant', 'permuted']:
                    controls[f'{tag}_{variant}'] = choose(surfaces(data, system, structure, t, variant, DEV), system, 'mean')
        result[system] = dict(candidates=rows, controls=controls)
        for r in rows:
            c = r['current']
            print(system, r['name'], 'kappa', r['kappa'], 'cal', r['cal'], 'current', round(c['mean_gain_percent'], 4),
                  c['metric_wins'], c['fold_wins'], round(c['worst_single_deterioration_percent'], 3),
                  {k: round(x, 3) for k, x in c['metric_gain_percent'].items()}, mr, round(r[mr]['mean_gain_percent'], 4))
        for name, c in controls.items():
            print(system, 'control', name, 'kappa', c['kappa'], 'cal', c['cal'], mr, round(c[mr]['mean_gain_percent'], 4),
                  'current wins', c['current']['metric_wins'])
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
                f = r['fixed_target']
                ok = ok and f['metric_wins'] >= 4 and f['fold_wins'] >= 2 and f['mean_gain_percent'] > 1e-6
            tag = f"{r['structure']}_t{int(r['threshold'])}"
            best = max(block['controls'][f'{tag}_{k}'][mr]['mean_gain_percent'] for k in ['calibration_only', 'constant', 'permuted'])
            if ok and r[mr]['mean_gain_percent'] > best + 1e-6:
                eligible.append(r)
        eligible.sort(key=lambda r: (r['current']['metric_wins'] != 5, -r[mr]['mean_gain_percent'], r['name']))
        selected[system] = [dict(name=r['name'], structure=r['structure'], threshold=r['threshold'], kappa=r['kappa'], cal=r['cal'])
                            for r in eligible[:1]]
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
                p = load(spec['base'], o)
                pred[o] = p * factor(volatility(data.values[:o], o, r['structure']), p, r['threshold'], r['kappa'], r['cal'])
                if not np.isfinite(pred[o]).all() or (pred[o] < 0).any():
                    raise ValueError('invalid prediction')
                if o != FINAL:
                    y = data.values[o:o + H]
                    m = metrics(y, pred[o])
                    for name, pattern in spec['references'].items():
                        b = metrics(y, load(pattern, o))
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
