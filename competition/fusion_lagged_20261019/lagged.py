"""Zero-fit lagged-origin Toto average substituted into the frozen chain (gate -> distribution -> load shape)."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'distribution_shape_20261018'))
sys.path.insert(0, str(P / 'lstm_scratch'))
import experiment as e
from lstm_lab.core import Data, metrics, METRICS, sha, write_json, read_json

DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
ALL = sorted(DEV + CONF)
FINAL = 1728
ORIGINS = ALL + [FINAL]
H = 289
TOL = 1e-8
SETS = {'J4': [0, 8, 16, 24], 'J8': [0, 4, 8, 12, 16, 20, 24, 28]}
FIXED = P / 'accuracy_seed_next/runs/objective_blend/equal_average'
DEFAULT = P / 'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE'
TOTO = P / 'foundation_toto_20261018/runs_v2/forecasts/raw_joint_c576'
GATE_MANIFEST = P / 'foundation_gate_20261018/replay_manifest.json'
TEMPORAL_MANIFEST = P / 'temporal_round_20261018/replay_manifest.json'
LOADSHAPE_FROZEN = P / 'calibration_loadshape_20261018/frozen.json'
LOADSHAPE_NAME = 'load_shape_balanced_exclude_MAE'
LOADSHAPE_MODES = ['ecdf_absolute', 'ecdf_anchored']
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
CHECKPOINT = {'config.json': 'c8aa025e7155b78e01e257f79ec1cf610205b720007bc7369f7fc6acf2328eed',
              'model.safetensors': 'eabb9dfae622fdb2f19744a46f1e9c4e5ed6ee0d3c6cba7c227865d39974658f'}
D0_TOLERANCE = 0.005
D1_MIN = 0.08
PERMUTATION_SEED = 0
SMOOTH_WIDTHS = list(range(1, 33, 2))
CAL_GRID = np.round(np.linspace(-0.01, 0.01, 41), 6)
EXCLUDES = [None, 0, 1, 2, 3, 4]


class Chain:
    """Frozen coefficients of the three layers above the fixed target; only the Toto median is replaceable."""

    def __init__(self):
        gate = read_json(GATE_MANIFEST)
        self.gate_weight, zero, self.gate_cal = gate['coefficients']
        if zero != 0.0 or gate['gate']['threshold'] != 1e6 or gate['gate']['positive_only']:
            raise ValueError('unexpected gate recipe')
        temporal = read_json(TEMPORAL_MANIFEST)
        self.t_dirs = [next(v for v in e.CONFIGS if v['name'] == n) for n in temporal['directions']]
        self.t_coef = np.array(temporal['coefficients'])
        row = next(r for r in read_json(LOADSHAPE_FROZEN)['selected'] if r['name'] == LOADSHAPE_NAME)
        if row['group'] != 'load_shape':
            raise ValueError('unexpected load-shape recipe')
        self.l_coef = np.array(row['coefficients'])
        self.a = e.values()

    def __call__(self, o, q, gate_cal=None):
        b = np.load(FIXED / f'{o}.npy', allow_pickle=False).astype(np.float64)
        cal = self.gate_cal if gate_cal is None else gate_cal
        g = b * (1 + cal) + self.gate_weight * ((q - b) * (b / (b + 1e6)))
        d = np.stack([e.delta_for(self.a, o, g, c) for c in self.t_dirs] + [g], -1) / 1e6
        g = (g / 1e6 + d @ self.t_coef) * 1e6
        s = 1 / (1 + (np.array([3e5, 1e6])[None, None, :] / np.maximum(g[..., None], 1e-30)) ** 4)
        w = np.stack([1 - s[..., 0], s[..., 0] - s[..., 1], s[..., 1]], -1)
        parts = []
        for mode in LOADSHAPE_MODES:
            delta = e.shape_delta(self.a[o - 288:o], g, mode)
            parts.extend(delta * w[..., i] for i in range(3))
        parts.extend(g * w[..., i] for i in range(3))
        p = (g / 1e6 + np.stack(parts, -1) / 1e6 @ self.l_coef) * 1e6
        if p.shape != (H, 217) or not np.isfinite(p).all() or (p < 0).any():
            raise ValueError('invalid chain output')
        return p


def cached_toto(o):
    raw = np.load(TOTO / f'{o}.npy', allow_pickle=False)
    meta = read_json(TOTO / f'{o}.json')
    return raw[:, meta['quantiles'].index(0.5), :].T.astype(np.float64)


def member(o, j):
    return np.load(ROOT / 'runs/members' / f'{o}_lag{j:02}.npy', allow_pickle=False)


def summary(rows):
    r = np.array(rows)
    mean = r.mean(0)
    return dict(ratios=r.tolist(), mean_gain_percent=float(100 * (1 - r.mean())),
                metric_gain_percent=dict(zip(METRICS, (100 * (1 - mean)).tolist())),
                metric_wins=int((mean < 1 - TOL).sum()), fold_wins=int((r.mean(1) < 1 - TOL).sum()),
                worst_single_deterioration_percent=float(max(0.0, 100 * (r.max() - 1))))


def compare(data, origins, pred, ref):
    rows = []
    for o in origins:
        y = data.values[o:o + H]
        a, b = metrics(y, pred[o]), metrics(y, ref[o])
        rows.append([a[k] / b[k] for k in METRICS])
    return summary(rows)


def register():
    if (ROOT / 'protocol.json').exists():
        raise SystemExit('already registered')
    inputs = {}
    for o in ORIGINS:
        for path in [FIXED / f'{o}.npy', DEFAULT / f'{o}.npy', TOTO / f'{o}.npy', TOTO / f'{o}.json']:
            inputs[path.relative_to(P).as_posix()] = sha(path)
    for path in [GATE_MANIFEST, TEMPORAL_MANIFEST, LOADSHAPE_FROZEN, P / 'distribution_shape_20261018/experiment.py']:
        inputs[path.relative_to(P).as_posix()] = sha(path)
    write_json(ROOT / 'protocol.json', dict(
        created_unix=time.time(), status='registered_before_generation_and_any_target_read',
        hypothesis='Toto median error has a component tied to where 32-point patch boundaries fall; averaging forecasts issued from slightly earlier origins reduces it. The gate confines Toto to high-flow points, so a better Toto median should move RMSE/M3/M6 without disturbing the MAPE shrink balance.',
        members='Toto-2 1B raw joint input, q0.5, issued from o - j with context 32*floor(min(576, o - j)/32) and horizon 289 + j; only target rows o..o+288 kept. Lags {0,4,...,28}.',
        sets=SETS, average='arithmetic mean of members in the set',
        chain='Fixed target b -> gate (frozen w, cal) with Toto median -> temporal distribution correction (frozen) recomputed on the new gate output -> load-shape correction (frozen) recomputed. Zero fitted parameters.',
        D0=f'Regenerated lag 0 vs cached Toto median: bitwise equal -> use cache for lag 0; median relative difference <= {D0_TOLERANCE} -> use regenerated lag 0 everywhere; otherwise stop.',
        D1=f'Label-free, b >= 3e5 points: R_o = ||qbar - q0|| / ||q0 - b||; median over the six windows must be >= {D1_MIN}. Level ratio sum(qbar)/sum(q0) reported.',
        D2='Toto alone on DEV truth: qbar vs q0. RMSE and M6 strictly lower in >= 2/3 DEV windows and mean of 15 ratios < 1. Among passing sets choose the lower mean ratio; tie -> J4. Only that set continues.',
        D3='Chain(qbar) on DEV vs current default and fixed target: >= 4 strict metric wins, positive gain, >= 2/3 folds, worst single <= 2%; DEV fixed-target gain above every control C2-C5.',
        controls=dict(C1='chain(q0); must reproduce the current default when the cache is used',
                      C2='single oldest member of the selected set',
                      C3=f'q0 + permuted(qbar - q0) within per-origin deciles of cell mean b, seed {PERMUTATION_SEED}',
                      C4=f'q0 centred moving average along time, one width from {SMOOTH_WIDTHS} matching the second-difference energy of qbar (label-free)',
                      C5='calibration only: q0, gate cal re-chosen on a 41-point grid in [-0.01, 0.01] under the six protected subsets; best subset reported'),
        freeze='At most one.', acceptance='Six windows vs both references: >= 4 strict metric wins, positive gain, >= 4/6 folds, every fold-metric <= 1.02. No change after CONF.',
        limitations='Six overlapping, repeatedly exposed windows; exploratory backtest. Origin 576 members with j > 0 use 544-point context.',
        sources={'generate.py': sha(ROOT / 'generate.py'), 'lagged.py': sha(ROOT / 'lagged.py'), 'train_csv': TRAIN_SHA},
        checkpoint=CHECKPOINT, input_sha256=inputs))
    print('registered')


def guard():
    p = read_json(ROOT / 'protocol.json')
    for name in ['generate.py', 'lagged.py']:
        if p['sources'][name] != sha(ROOT / name):
            raise SystemExit(name + ' changed after registration')
    for name, h in p['input_sha256'].items():
        if sha(P / name) != h:
            raise SystemExit('input changed: ' + name)
    for r in read_json(ROOT / 'runs/members.json')['records']:
        if sha(ROOT / 'runs/members' / f"{r['origin']}_lag{r['lag']:02}.npy") != r['sha256']:
            raise SystemExit('member changed')
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    return data


def base_toto(use_cache):
    return {o: cached_toto(o) if use_cache else member(o, 0) for o in ORIGINS}


def averaged(q0, lags, use_cache):
    return {o: np.mean([q0[o] if j == 0 else member(o, j) for j in lags], axis=0) for o in ORIGINS}


def diagnose():
    data = guard()
    if (ROOT / 'runs/diagnostic.json').exists():
        raise SystemExit('already diagnosed')
    chain = Chain()
    identity = {o: float(np.max(np.abs(chain(o, cached_toto(o)) - np.load(DEFAULT / f'{o}.npy')))) for o in ORIGINS}
    exact = all(np.array_equal(member(o, 0), cached_toto(o)) for o in ORIGINS)
    rel = float(np.median(np.concatenate([(np.abs(member(o, 0) - cached_toto(o)) / np.maximum(cached_toto(o), 1.0)).ravel() for o in ORIGINS])))
    d0 = 'cache' if exact else ('regenerated' if rel <= D0_TOLERANCE else 'stop')
    out = dict(chain_identity_max_abs=identity, D0=dict(bitwise_equal=bool(exact), median_relative_difference=rel, decision=d0))
    if d0 == 'stop':
        write_json(ROOT / 'runs/diagnostic.json', out)
        print('D0 STOP', rel)
        return
    q0 = base_toto(d0 == 'cache')
    d1, d2 = {}, {}
    for name, lags in SETS.items():
        qbar = averaged(q0, lags, d0 == 'cache')
        ratios, levels = {}, {}
        for o in ORIGINS:
            b = np.load(FIXED / f'{o}.npy')
            mask = b >= 3e5
            ratios[o] = float(np.sqrt(((qbar[o] - q0[o])[mask] ** 2).sum()) / np.sqrt(((q0[o] - b)[mask] ** 2).sum()))
            levels[o] = float(qbar[o].sum() / q0[o].sum())
        median = float(np.median([ratios[o] for o in ALL]))
        d1[name] = dict(R=ratios, level_ratio=levels, median_six=median, passes=bool(median >= D1_MIN),
                        level_shift_flag=bool(any(abs(np.log(levels[o])) > 0.01 for o in ALL)))
        alone = compare(data, DEV, qbar, q0)
        r = np.array(alone['ratios'])
        rmse_m6 = bool(((r[:, 1] < 1 - TOL).sum() >= 2) and ((r[:, 4] < 1 - TOL).sum() >= 2))
        d2[name] = dict(toto_alone_vs_q0=alone, rmse_m6_two_of_three=rmse_m6,
                        passes=bool(d1[name]['passes'] and rmse_m6 and np.array(alone['ratios']).mean() < 1))
        print(name, 'D1 median R', round(median, 4), 'D2', round(alone['mean_gain_percent'], 4), alone['metric_wins'],
              {k: round(v, 3) for k, v in alone['metric_gain_percent'].items()}, 'PASS' if d2[name]['passes'] else 'fail')
    passing = [n for n in SETS if d2[n]['passes']]
    chosen = min(passing, key=lambda n: (np.array(d2[n]['toto_alone_vs_q0']['ratios']).mean(), n != 'J4')) if passing else None
    out.update(D1=d1, D2=d2, selected_set=chosen)
    write_json(ROOT / 'runs/diagnostic.json', out)
    print('chain identity max abs', identity, 'D0', d0, rel, 'SELECTED', chosen)


def protected_choice(data, chain, q0, refs):
    rows = {}
    for cal in CAL_GRID:
        pred = {o: chain(o, q0[o], gate_cal=float(cal)) for o in DEV}
        rows[float(cal)] = {k: compare(data, DEV, pred, v) for k, v in refs.items()}
    best = None
    for excluded in EXCLUDES:
        protected = [i for i in range(5) if i != excluded]
        for cal, rep in rows.items():
            caps = all(np.max(r['ratios']) <= 1.02 + TOL for r in rep.values())
            means = np.array(rep['current']['ratios']).mean(0)
            if caps and (means[protected] <= 1 + TOL).all():
                gain = rep['fixed_target']['mean_gain_percent']
                if best is None or gain > best['fixed_target']['mean_gain_percent']:
                    best = dict(cal=cal, excluded=excluded, **rep)
    return best


def develop():
    data = guard()
    diag = read_json(ROOT / 'runs/diagnostic.json')
    if diag.get('selected_set') is None:
        raise SystemExit('diagnostics stopped the main experiment')
    if (ROOT / 'runs/development.json').exists():
        raise SystemExit('development already run')
    chain = Chain()
    use_cache = diag['D0']['decision'] == 'cache'
    q0 = base_toto(use_cache)
    lags = SETS[diag['selected_set']]
    qbar = averaged(q0, lags, use_cache)
    refs = dict(current={o: np.load(DEFAULT / f'{o}.npy') for o in DEV}, fixed_target={o: np.load(FIXED / f'{o}.npy') for o in DEV})
    rng = np.random.default_rng(PERMUTATION_SEED)
    permuted = {}
    for o in ORIGINS:
        diff = qbar[o] - q0[o]
        cell_b = np.load(FIXED / f'{o}.npy').mean(0)
        decile = np.searchsorted(np.quantile(cell_b, np.linspace(0, 1, 11)[1:-1]), cell_b, side='right')
        shuffled = diff.copy()
        for k in range(10):
            idx = np.flatnonzero(decile == k)
            shuffled[:, idx] = diff[:, rng.permutation(idx)]
        permuted[o] = np.maximum(q0[o] + shuffled, 0.0)

    def energy(a):
        return float((np.diff(a, n=2, axis=0) ** 2).sum())

    def smooth(a, w):
        if w == 1:
            return a
        pad = np.pad(a, ((w // 2, w // 2), (0, 0)), mode='edge')
        c = np.concatenate([np.zeros((1, a.shape[1])), pad.cumsum(0)])
        return (c[w:] - c[:-w]) / w

    width = min(SMOOTH_WIDTHS, key=lambda w: sum(abs(np.log(max(energy(smooth(q0[o], w)), 1e-300)) - np.log(max(energy(qbar[o]), 1e-300))) for o in ORIGINS))
    variants = dict(candidate=qbar, C1=q0, C2={o: q0[o] if lags[-1] == 0 else member(o, lags[-1]) for o in ORIGINS},
                    C3=permuted, C4={o: smooth(q0[o], width) for o in ORIGINS})
    rows = {}
    for name, q in variants.items():
        pred = {o: chain(o, q[o]) for o in DEV}
        rows[name] = {k: compare(data, DEV, pred, v) for k, v in refs.items()}
    rows['C5'] = protected_choice(data, chain, q0, refs)
    cand = rows['candidate']
    controls = [rows[k]['fixed_target']['mean_gain_percent'] for k in ['C2', 'C3', 'C4'] if k in rows] + \
               ([rows['C5']['fixed_target']['mean_gain_percent']] if rows['C5'] else [])
    ok = all(r['metric_wins'] >= 4 and r['mean_gain_percent'] > 1e-6 and r['fold_wins'] >= 2
             and r['worst_single_deterioration_percent'] <= 2 + 1e-6 for r in cand.values())
    ok = ok and cand['fixed_target']['mean_gain_percent'] > max(controls) + 1e-6
    write_json(ROOT / 'runs/development.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'), selected_set=diag['selected_set'],
                                                     lag0=('cache' if use_cache else 'regenerated'), smoothing_width=width, rows=rows,
                                                     candidate_eligible=bool(ok)))
    write_json(ROOT / 'runs/frozen.json', dict(created_unix=time.time(), development_sha256=sha(ROOT / 'runs/development.json'),
                                                selected=[dict(set=diag['selected_set'], lags=lags, lag0=('cache' if use_cache else 'regenerated'))] if ok else [],
                                                CONF_not_read=True))
    for name, rep in rows.items():
        if rep is None:
            print(name, 'infeasible')
            continue
        c, f = rep['current'], rep['fixed_target']
        print(name, 'current', round(c['mean_gain_percent'], 4), c['metric_wins'], c['fold_wins'], round(c['worst_single_deterioration_percent'], 3),
              {k: round(v, 3) for k, v in c['metric_gain_percent'].items()}, '| fixed', round(f['mean_gain_percent'], 4), f['metric_wins'])
    print('smoothing width', width, 'FROZEN' if ok else 'EMPTY')


def confirm():
    data = guard()
    frozen = read_json(ROOT / 'runs/frozen.json')
    if frozen['development_sha256'] != sha(ROOT / 'runs/development.json') or not frozen['selected']:
        raise SystemExit('nothing frozen')
    if (ROOT / 'runs/confirmation.json').exists():
        raise SystemExit('already confirmed')
    sel = frozen['selected'][0]
    chain = Chain()
    q0 = base_toto(sel['lag0'] == 'cache')
    qbar = averaged(q0, sel['lags'], sel['lag0'] == 'cache')
    pred = {o: chain(o, qbar[o]) for o in ORIGINS}
    refs = dict(current={o: np.load(DEFAULT / f'{o}.npy') for o in ALL}, fixed_target={o: np.load(FIXED / f'{o}.npy') for o in ALL})
    six = {k: compare(data, ALL, pred, v) for k, v in refs.items()}
    evening = {k: compare(data, [576, 864, 1152, 1439], pred, v) for k, v in refs.items()}
    checks = {k: bool(r['metric_wins'] >= 4 and r['mean_gain_percent'] > 1e-6 and r['fold_wins'] >= 4
                      and r['worst_single_deterioration_percent'] <= 2 + 1e-6) for k, r in six.items()}
    out = ROOT / 'runs/final' / sel['set']
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for o, p in pred.items():
        np.save(out / f'{o}.npy', p)
        files[str(o)] = sha(out / f'{o}.npy')
    sys.path.insert(0, str(P / 'foundation_gate_20261018'))
    from predict_frozen import write_official
    csv = out / 'candidate_official.csv'
    write_official(csv, pred[FINAL], data.timestamps[FINAL:].strftime('%Y-%m-%d %H:%M:%S').tolist(), data.columns)
    write_json(ROOT / 'runs/confirmation.json', dict(frozen_sha256=sha(ROOT / 'runs/frozen.json'), six_windows=six, evening_group=evening,
                                                      checks=checks, accepted=bool(all(checks.values())), predictions=files,
                                                      csv=dict(path=csv.relative_to(P).as_posix(), sha256=sha(csv))))
    for k, r in six.items():
        print(k, round(r['mean_gain_percent'], 4), r['metric_wins'], r['fold_wins'], round(r['worst_single_deterioration_percent'], 3),
              {m: round(v, 3) for m, v in r['metric_gain_percent'].items()}, 'ACCEPT' if checks[k] else 'fail')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'diagnose', 'develop', 'confirm'])
    globals()[ap.parse_args().mode]()
