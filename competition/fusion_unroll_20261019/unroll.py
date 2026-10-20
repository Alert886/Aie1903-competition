"""Single-layer refit of native experts around the early base block. CPU only; DEV freeze before CONF."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import lsq_linear, minimize

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / 'lstm_scratch'))
from lstm_lab.core import Data, metrics, METRICS, sha, write_json, read_json

DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
ALL = sorted(DEV + CONF)
FINAL = 1728
EVENING = [576, 864, 1152, 1439]
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
FIXED = 'accuracy_seed_next/runs/objective_blend/equal_average/{o}.npy'
DEFAULT = 'temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none/{o}.npy'
ANCHOR = ('lstm_robust/runs/enhanced/{o}.npy', 'fusion_frontier/runs/reference/{o}.npy')
EXPERTS = {
    'chronos_asinh_c288_q35': 'foundation_scale_next/runs/raw/asinh_c288_q35/{o}.npy',
    'bestpure': 'lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy',
    'log_lstm': 'lstm_robust/runs/final/lstm_{o}.npy',
    'tree': 'fusion_frontier/runs/final_models/{o}/tree.npy',
    'toto_raw_joint_c576_q50': 'foundation_toto_20261018/runs_v2/forecasts/raw_joint_c576/{o}.npy',
}
NAMES = list(EXPERTS)
TOTO = 'toto_raw_joint_c576_q50'
GATE = 1e6
PENALTY = 0.01
PROTECTED_TARGET_WEIGHT = 0.05
PRUNE_BELOW = 0.02
CAL = 0.01
TOL = 1e-8


def anchor_path(o):
    for pattern in ANCHOR:
        path = PROJECT / pattern.format(o=o)
        if path.exists():
            return path
    raise FileNotFoundError(f'no base block for {o}')


def paths(o):
    out = {'anchor': anchor_path(o), 'fixed_target': PROJECT / FIXED.format(o=o),
           'current_default': PROJECT / DEFAULT.format(o=o)}
    for name, pattern in EXPERTS.items():
        out[name] = PROJECT / pattern.format(o=o)
        if name == TOTO:
            out[name + '_metadata'] = out[name].with_suffix('.json')
    return out


def load(path, name):
    a = np.load(path, allow_pickle=False).astype(np.float64)
    if name == TOTO:
        meta = read_json(path.with_suffix('.json'))
        if meta.get('prediction_sha256', meta.get('sha256')) != sha(path):
            raise ValueError('Toto metadata hash mismatch')
        a = a[:, meta['quantiles'].index(0.5), :].T
    if a.shape != (289, 217) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError(f'bad forecast {path}')
    return a


def stack(o, names):
    p = paths(o)
    anchor = load(p['anchor'], 'anchor')
    directions = []
    for name in names:
        e = load(p[name], name)
        d = e - anchor
        if name == TOTO:
            d = d * anchor / (anchor + GATE)
        directions.append(d)
    return anchor, np.stack(directions + [anchor], -1)


def predict(o, names, x):
    anchor, d = stack(o, names)
    p = anchor + d @ np.asarray(x)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('combination left the nonnegative range')
    return p


class Score:
    """Five metric ratios per fold against a fixed reference forecast, with analytic gradients (units of 1e6)."""

    def __init__(self, y, anchor, d, reference):
        self.y, self.b, self.d = y / 1e6, anchor / 1e6, d / 1e6
        f, self.n = self.y.shape
        self.w = np.zeros((f, 4, self.n))
        self.w[:, 0] = 1 / self.n
        self.w[:, 1] = 100 / self.y / self.n
        for i in range(f):
            for j, t in enumerate([.3, 1.]):
                mask = self.y[i] >= t
                self.w[i, 2 + j, mask] = 100 / self.y[i, mask] / mask.sum()
        self.ref = np.array([[metrics(y[i].reshape(289, 217), reference[i].reshape(289, 217))[k] for k in METRICS]
                             for i in range(f)])
        self.ref[:, :2] /= 1e6

    def calc(self, x):
        e = self.b + np.einsum('fnk,k->fn', self.d, x) - self.y
        rmse = np.sqrt((e * e).mean(1))
        v = np.einsum('fmn,fn->fm', self.w, np.abs(e))
        g = np.einsum('fmn,fn,fnk->fmk', self.w, np.sign(e), self.d)
        rg = np.einsum('fn,fnk->fk', e, self.d) / self.n / rmse[:, None]
        ratios = np.column_stack([v[:, 0], rmse, v[:, 1:]]) / self.ref
        grads = np.concatenate([g[:, :1], rg[:, None], g[:, 1:]], 1) / self.ref[..., None]
        return ratios, grads


def report(pred, origins, reference, data):
    rows = []
    for o in origins:
        y = data.values[o:o + 289]
        a, b = metrics(y, pred[o]), metrics(y, reference[o])
        rows.append([a[k] / b[k] for k in METRICS])
    r = np.array(rows)
    mean = r.mean(0)
    out = dict(origins=origins, ratios=r.tolist(), mean_gain_percent=float(100 * (1 - r.mean())),
               metric_gain_percent=dict(zip(METRICS, (100 * (1 - mean)).tolist())),
               metric_wins=int((mean < 1 - TOL).sum()), fold_wins=int((r.mean(1) < 1 - TOL).sum()),
               fold_gain_percent=dict(zip(map(str, origins), (100 * (1 - r.mean(1))).tolist())),
               worst_single_deterioration_percent=float(max(0.0, 100 * (r.max() - 1))))
    return out


def fixed_inputs():
    files = {}
    for o in ALL + [FINAL]:
        for path in paths(o).values():
            files[path.relative_to(PROJECT).as_posix()] = sha(path)
    return files


def register():
    target = ROOT / 'protocol.json'
    if target.exists():
        raise SystemExit('already registered')
    write_json(target, dict(
        created_unix=time.time(), status='registered_before_any_target_read',
        development=DEV, confirmation=CONF, final_origin=FINAL,
        fixed_target=FIXED.format(o='{o}'), current_default=DEFAULT.format(o='{o}'),
        anchor='Early Chronos-LoRA + TimesFM + clock-correction block (extend_champion recipe): lstm_robust/runs/enhanced for 576/864/1152/1439/1728, fusion_frontier/runs/reference for 720/1008 (recipe_unchanged=true).',
        experts=EXPERTS,
        formula='p = A + sum_j w_j (E_j - A) + w_toto (T - A) * A/(A+1e6) + cal * A; T is Toto q0.5. No layered fused output enters as an expert.',
        bounds=dict(nontoto_weight_sum='<=1', each_weight='[0,1]', cal=[-CAL, CAL]),
        step0='Label-free: bounded least squares of (current_default - A) onto the same directions over DEV forecasts only. Its coefficients are the fixed-weight control and the shrinkage centre.',
        penalty=f'{PENALTY} * ||x - x0||^2',
        objectives=dict(mean='mean of 15 DEV fold-metric ratios vs fixed target',
                        protected=f'max over 5 DEV metric-mean ratios vs current default + {PROTECTED_TARGET_WEIGHT} * mean ratio vs fixed target (epigraph)'),
        fit_constraints='All 15 DEV single fold-metric ratios <= 1.02 vs both fixed target and current default.',
        fits='mean/all, protected/all, then each refit on experts with weight >= 0.02 in its own all fit (skipped if unchanged). Derived 50/50 coefficient averages per expert set. At most 4 fits.',
        controls=['current default', 'fixed target', 'equal weights 1/6 (same gate, cal 0)', 'calibration-only on current default (DEV fit vs fixed target)', 'step0 fixed weights'],
        dev_gate='Versus current default on DEV: mean gain >= 0.10%, >=4 metric wins, >=2/3 folds, worst single <=2%. DEV fixed-target mean gain must exceed equal-weight, calibration-only and step0 controls.',
        freeze='At most 2. Order: 5 current-default metric wins first, then DEV fixed-target mean gain, then name.',
        acceptance='Six windows vs BOTH current default and fixed target: >=4 metric wins, positive overall gain, >=4/6 folds, every fold-metric <=1.02. Veto if 23:00 group (576/864/1152/1439) mean ratio vs current default is worse. Prefer 5 wins. No change after CONF.',
        one_percent='Report six-window gain vs fixed target; >=1.0% counts as reaching the goal.',
        limitations='All six windows are historically exposed and overlap; exploratory backtest only. CONF 576 precedes DEV labels.',
        sources={'unroll.py': sha(ROOT / 'unroll.py'), 'train_csv': TRAIN_SHA},
        input_sha256=fixed_inputs(),
    ))
    print('registered')


def guard():
    p = read_json(ROOT / 'protocol.json')
    if p['sources']['unroll.py'] != sha(ROOT / 'unroll.py'):
        raise SystemExit('unroll.py changed after registration')
    for name, h in p['input_sha256'].items():
        if sha(PROJECT / name) != h:
            raise SystemExit('input changed: ' + name)
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    return p, data


def step0(names):
    rows, targets = [], []
    for o in DEV:
        anchor, d = stack(o, names)
        default = np.load(PROJECT / DEFAULT.format(o=o), allow_pickle=False)
        rows.append(d.reshape(-1, d.shape[-1]) / 1e6)
        targets.append((default - anchor).ravel() / 1e6)
    a, t = np.vstack(rows), np.concatenate(targets)
    k = a.shape[1]
    r = lsq_linear(a, t, bounds=(np.r_[np.zeros(k - 1), -CAL], np.r_[np.ones(k - 1), CAL]))
    x = r.x
    total = x[:-1][[i for i, n in enumerate(names) if n != TOTO]].sum()
    if total > 1:
        x[:-1][[i for i, n in enumerate(names) if n != TOTO]] /= total
    residual = float(np.sqrt(np.mean((a @ x - t) ** 2)) / np.sqrt(np.mean((t + 0) ** 2)))
    return x, residual


def fit(names, objective, x0, data):
    y = np.stack([data.values[o:o + 289].ravel() for o in DEV])
    parts = [stack(o, names) for o in DEV]
    anchor = np.stack([a.ravel() for a, _ in parts])
    d = np.stack([dd.reshape(-1, dd.shape[-1]) for _, dd in parts])
    fixed = Score(y, anchor, d, np.stack([np.load(PROJECT / FIXED.format(o=o)).ravel() for o in DEV]))
    default = Score(y, anchor, d, np.stack([np.load(PROJECT / DEFAULT.format(o=o)).ravel() for o in DEV]))
    k = d.shape[-1]
    nontoto = np.array([n != TOTO for n in names] + [False], float)
    extra = 1 if objective == 'protected' else 0

    def split(z):
        return z[:k], (z[k] if extra else 0.0)

    def fun(z):
        x, t = split(z)
        vf, gf = fixed.calc(x)
        pen = PENALTY * np.sum((x - x0) ** 2)
        gp = 2 * PENALTY * (x - x0)
        if objective == 'mean':
            return vf.mean() + pen, gf.mean((0, 1)) + gp
        return t + PROTECTED_TARGET_WEIGHT * vf.mean() + pen, np.r_[PROTECTED_TARGET_WEIGHT * gf.mean((0, 1)) + gp, 1.0]

    def cons(z):
        x, t = split(z)
        vf, gf = fixed.calc(x)
        vd, gd = default.calc(x)
        val = [np.r_[1 - nontoto @ x], (1.02 - vf).ravel(), (1.02 - vd).ravel()]
        jac = [np.r_[-nontoto], -gf.reshape(-1, k), -gd.reshape(-1, k)]
        if extra:
            val.append(t - vd.mean(0))
            jac.append(-gd.mean(0))
            jac = [np.column_stack([j if j.ndim == 2 else j[None], np.zeros((1 if j.ndim == 1 else len(j), 1))]) for j in jac]
            jac[-1][:, -1] = 1.0
        return np.concatenate(val), np.vstack(jac)

    bounds = [(0, 1)] * (k - 1) + [(-CAL, CAL)] + ([(0, 2)] if extra else [])
    z0 = np.r_[x0, default.calc(x0)[0].mean(0).max() if extra else []]
    r = minimize(lambda z: fun(z)[0], z0, jac=lambda z: fun(z)[1], method='SLSQP', bounds=bounds,
                 constraints=[dict(type='ineq', fun=lambda z: cons(z)[0], jac=lambda z: cons(z)[1])],
                 options=dict(maxiter=300, ftol=1e-11))
    x, _ = split(r.x)
    slack = float(cons(r.x)[0].min())
    return dict(names=names, objective=objective, coefficients=x.tolist(), optimizer_success=bool(r.success),
                optimizer_message=str(r.message), minimum_slack=slack, valid=bool(r.success and slack >= -1e-7))


def evaluate_row(row, origins, data, references):
    pred = {o: predict(o, row['names'], row['coefficients']) for o in origins}
    return pred, {k: report(pred, origins, ref, data) for k, ref in references.items()}


def references(origins):
    return dict(fixed_target={o: np.load(PROJECT / FIXED.format(o=o)) for o in origins},
                current_default={o: np.load(PROJECT / DEFAULT.format(o=o)) for o in origins})


def save(folder, pred):
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for o, p in pred.items():
        path = folder / f'{o}.npy'
        np.save(path, p)
        out[str(o)] = dict(path=path.relative_to(PROJECT).as_posix(), sha256=sha(path))
    return out


def develop():
    p, data = guard()
    target = ROOT / 'runs/development.json'
    if target.exists() or (ROOT / 'runs/frozen.json').exists():
        raise SystemExit('development already run')
    refs = references(DEV)
    x0_all, residual = step0(NAMES)
    rows = []
    for objective in ['mean', 'protected']:
        full = fit(NAMES, objective, x0_all, data)
        full['name'] = f'{objective}_all'
        rows.append(full)
        keep = [n for n, w in zip(NAMES, full['coefficients']) if w >= PRUNE_BELOW]
        if keep and keep != NAMES:
            x0 = np.r_[[x0_all[NAMES.index(n)] for n in keep], x0_all[-1]]
            pruned = fit(keep, objective, x0, data)
            pruned['name'] = f'{objective}_pruned'
            rows.append(pruned)
    by_names = {}
    for r in rows:
        by_names.setdefault(tuple(r['names']), []).append(r)
    for names, group in by_names.items():
        if len(group) == 2:
            rows.append(dict(name=('blend_' + '_'.join(g['name'] for g in group)), names=list(names), objective='derived_average',
                             coefficients=np.mean([g['coefficients'] for g in group], 0).tolist(),
                             optimizer_success=True, valid=all(g['valid'] for g in group), minimum_slack=None))
    for r in rows:
        pred, rep = evaluate_row(r, DEV, data, refs)
        r['development'] = rep
        r['predictions'] = save(ROOT / 'runs/development' / r['name'], pred)
    controls = {}
    equal = dict(names=NAMES, coefficients=[1 / (len(NAMES) + 1)] * len(NAMES) + [0.0])
    step = dict(names=NAMES, coefficients=x0_all.tolist())
    for name, row in [('equal_weights', equal), ('step0_fixed', step)]:
        _, rep = evaluate_row(row, DEV, data, refs)
        controls[name] = dict(**row, development=rep)
    y = np.stack([data.values[o:o + 289].ravel() for o in DEV])
    cur = np.stack([refs['current_default'][o].ravel() for o in DEV])
    cal_score = Score(y, cur, cur[..., None], np.stack([refs['fixed_target'][o].ravel() for o in DEV]))
    rc = minimize(lambda z: cal_score.calc(z)[0].mean(), np.zeros(1), jac=lambda z: cal_score.calc(z)[1].mean((0, 1)),
                  method='SLSQP', bounds=[(-CAL, CAL)])
    cal_pred = {o: refs['current_default'][o] * (1 + rc.x[0]) for o in DEV}
    controls['calibration_only'] = dict(cal=float(rc.x[0]),
                                        development={k: report(cal_pred, DEV, v, data) for k, v in refs.items()})
    write_json(target, dict(protocol_sha256=sha(ROOT / 'protocol.json'), step0=dict(names=NAMES, coefficients=x0_all.tolist(),
                            relative_rms_residual_of_default=residual), candidates=rows, controls=controls))
    for r in rows:
        f, c = r['development']['fixed_target'], r['development']['current_default']
        print(r['name'], 'valid' if r['valid'] else 'INVALID', 'fixed', round(f['mean_gain_percent'], 4),
              'default', round(c['mean_gain_percent'], 4), c['metric_wins'], c['fold_wins'],
              round(c['worst_single_deterioration_percent'], 3), np.round(r['coefficients'], 4).tolist())
    for name, ctl in controls.items():
        print('control', name, round(ctl['development']['fixed_target']['mean_gain_percent'], 4),
              round(ctl['development']['current_default']['mean_gain_percent'], 4))
    print('step0', np.round(x0_all, 4).tolist(), 'residual', round(residual, 4))


def freeze():
    p, _ = guard()
    dev = read_json(ROOT / 'runs/development.json')
    if (ROOT / 'runs/frozen.json').exists():
        raise SystemExit('already frozen')
    best_control = max(c['development']['fixed_target']['mean_gain_percent'] for c in dev['controls'].values())
    eligible = []
    for r in dev['candidates']:
        c, f = r['development']['current_default'], r['development']['fixed_target']
        if (r['valid'] and c['mean_gain_percent'] >= 0.10 and c['metric_wins'] >= 4 and c['fold_wins'] >= 2
                and c['worst_single_deterioration_percent'] <= 2 + 1e-6 and f['mean_gain_percent'] > best_control + 1e-6):
            eligible.append(r)
    eligible.sort(key=lambda r: (-(r['development']['current_default']['metric_wins'] == 5),
                                 -r['development']['fixed_target']['mean_gain_percent'], r['name']))
    chosen = eligible[:2]
    write_json(ROOT / 'runs/frozen.json', dict(created_unix=time.time(), protocol_sha256=sha(ROOT / 'protocol.json'),
                                                development_sha256=sha(ROOT / 'runs/development.json'),
                                                best_control_fixed_gain_percent=best_control,
                                                selected=[dict(name=r['name'], names=r['names'], coefficients=r['coefficients']) for r in chosen],
                                                CONF_not_read=True))
    print('FROZEN', [r['name'] for r in chosen] or 'empty')


def confirm():
    p, data = guard()
    frozen = read_json(ROOT / 'runs/frozen.json')
    if frozen['development_sha256'] != sha(ROOT / 'runs/development.json'):
        raise SystemExit('development changed after freeze')
    if (ROOT / 'runs/confirmation.json').exists():
        raise SystemExit('already confirmed')
    refs = references(ALL)
    rows = []
    for r in frozen['selected']:
        pred, rep = evaluate_row(r, ALL, data, refs)
        pred[FINAL] = predict(FINAL, r['names'], r['coefficients'])
        evening = {k: report(pred, EVENING, v, data) for k, v in references(EVENING).items()}
        checks = {}
        for k, x in rep.items():
            checks[k] = bool(x['metric_wins'] >= 4 and x['mean_gain_percent'] > 1e-6 and x['fold_wins'] >= 4
                             and x['worst_single_deterioration_percent'] <= 2 + 1e-6)
        veto = evening['current_default']['mean_gain_percent'] < 0
        rows.append(dict(name=r['name'], names=r['names'], coefficients=r['coefficients'], six_windows=rep,
                         confirmation_only={k: report(pred, CONF, v, data) for k, v in references(CONF).items()},
                         evening_group=evening, checks=checks, evening_veto=bool(veto),
                         accepted=bool(all(checks.values()) and not veto),
                         predictions=save(ROOT / 'runs/final' / r['name'], pred)))
    accepted = [r for r in rows if r['accepted']]
    write_json(ROOT / 'runs/confirmation.json', dict(frozen_sha256=sha(ROOT / 'runs/frozen.json'), candidates=rows,
                                                      adopted=accepted[0]['name'] if accepted else None))
    for r in rows:
        f, c = r['six_windows']['fixed_target'], r['six_windows']['current_default']
        print(r['name'], 'accepted' if r['accepted'] else 'rejected', 'fixed', round(f['mean_gain_percent'], 4),
              f['metric_wins'], f['fold_wins'], 'default', round(c['mean_gain_percent'], 4), c['metric_wins'],
              c['fold_wins'], round(c['worst_single_deterioration_percent'], 3), 'evening_veto', r['evening_veto'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'develop', 'freeze', 'confirm'])
    globals()[ap.parse_args().mode]()
