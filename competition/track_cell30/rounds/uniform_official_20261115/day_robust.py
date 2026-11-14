"""Six fixed smooth basis functions: pooled versus worst-observed-date calibration.

Only observed forecast/target pairs before the requested origin may fit coefficients.
No outer validation labels or official scores enter this program's optimizer.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from cdf_joint import OS, H, EVAL, resolved, score, grad_stats

P = Path(__file__).resolve().parent


def basis(o, b):
    # Partition of unity, hence |sum(theta_j * basis_j)| <= .02.
    a = expit(np.log(np.maximum(b, 1)/3e5)/.35)
    z = expit(np.log(np.maximum(b, 1)/1e6)/.35)
    flow = np.stack([1-a, a-z, z], -1)
    clock = ((o+np.arange(H)-2) % 288)/12
    peak = (1+np.cos(2*np.pi*(clock-23)/24))/2
    clock_basis = np.stack([1-peak, peak], -1)[:, None, None, :]
    out = (flow[..., None]*clock_basis).reshape(H, 30, 6)
    assert out.min() >= 0 and np.allclose(out.sum(-1), 1)
    return out


def evaluator(y, b, d):
    y, b, d = y.ravel(), b.ravel(), d.reshape(-1, 6)
    n = len(y)
    baseline = score(y, b)
    a = np.zeros((4, n))
    a[0] = 1/n
    for j, mask in enumerate([y > 0, y >= 3e5, y >= 1e6], 1):
        assert mask.sum() > 0
        a[j, mask] = 100/(mask.sum()*y[mask])

    def ev(w):
        e = b+d@w-y
        ae = a@abs(e)
        rm = np.sqrt(np.mean(e*e))
        losses = np.r_[ae[0], rm, ae[1:]]
        ja = (a*np.sign(e))@d
        jr = (e@d)/(n*rm)
        jac = np.vstack([ja[0], jr, ja[1:]])
        return 1-losses/baseline, -jac/baseline[:, None]
    return ev


def fit(o, bank, weekday, profile):
    ix, ch = resolved(o)
    ix = np.array(ix)
    assert ix.min() >= 290 and ix.max() < o
    b = np.stack([bank[f'latest_{s}'][h] for s, h in ch])
    bb = {s: basis(s, bank[f'latest_{s}']) for s in OS if s < o}
    d = b[..., None]*np.stack([bb[s][h] for s, h in ch])
    y = weekday[ix-290]
    days = (ix-2)//288
    masks = [days == v for v in np.unique(days) if (days == v).sum() >= 72]
    evs = [evaluator(y, b, d)]
    if profile == 'worst_day':
        evs += [evaluator(y[m], b[m], d[m]) for m in masks]

    def con(x):
        pairs = [ev(x[:6]) for ev in evs]
        gains = np.concatenate([a for a, _ in pairs])
        jac = np.vstack([j for _, j in pairs])
        return gains-x[6], np.column_stack([jac, -np.ones(len(gains))])

    def objective(x):
        # Fixed quadratic discourages using the full bound for tiny fitted gains.
        return -x[6]+.05*np.dot(x[:6], x[:6]), np.r_[.1*x[:6], -1]

    res = minimize(objective, np.zeros(7), jac=True, method='SLSQP',
                   bounds=[(-.02, .02)]*6+[(0, .1)],
                   constraints=[{'type': 'ineq', 'fun': lambda x: con(x)[0],
                                 'jac': lambda x: con(x)[1]}],
                   options={'maxiter': 300, 'ftol': 1e-11})
    feasible = bool(res.success and np.isfinite(res.x).all()
                    and con(res.x)[0].min() >= -1e-7)
    w = res.x[:6] if feasible and res.x[6] > 1e-7 else np.zeros(6)
    bp = bank[f'latest_{o}']
    p = bp*(1+basis(o, bp)@w)
    return p, {'success': feasible, 'message': str(res.message), 'weights': w.tolist(),
               'max_training_target': int(ix.max()), 'min_training_target': int(ix.min()),
               'day_row_counts': [int(m.sum()) for m in masks],
               'pooled_fit_gain_pct': (100*evs[0](w)[0]).tolist(),
               'worst_constraint_gain_pct': float(100*min(ev(w)[0].min() for ev in evs)),
               'active': bool(np.any(w != 0))}


def main():
    plan = {'hypothesis': 'Reduce capacity and disallow average gains bought by date-specific regressions.',
            'arms': ['pooled', 'worst_day'], 'parameters': 6,
            'prediction_bound': '0.98*parent <= prediction <= 1.02*parent',
            'basis': '3 smooth forecast-flow bands times 2 sinusoidal clock phases, partition of unity',
            'fixed': {'flow_thresholds': [300000, 1000000], 'logistic_width': .35,
                      'peak_hour': 23, 'quadratic_penalty': .05, 'min_day_rows': 72},
            'selection': 'No outer-window sweep; each coefficient is refit on strictly prior resolved observations.',
            'prior_difference': 'Compared with pooled MGDA network, only six physical coefficients; matched worst-date constraints. Not a new backbone or more independent data.'}
    (P/'day_robust_plan.json').write_text(json.dumps(plan, indent=2))
    y = pd.read_csv(P/'inputs/weekday.csv').iloc[:, 1:].to_numpy(float)
    bank = np.load(P/'inputs/parent_native.npz')
    result = {'plan': plan, 'fits': {}, 'candidates': {}}
    preds = {}
    for o in EVAL+[1728]:
        for profile in plan['arms']:
            p, info = fit(o, bank, y[:o-290], profile)
            preds[f'{profile}_{o}'] = p
            result['fits'][f'{profile}_{o}'] = info
            print(o, profile, info['success'], info['pooled_fit_gain_pct'], flush=True)
    yy = np.concatenate([y[o-290:o-290+H] for o in EVAL])
    bb = np.concatenate([bank[f'latest_{o}'] for o in EVAL])
    for profile in plan['arms']:
        rows = {}
        for o in EVAL:
            yt = y[o-290:o-290+H]
            b = bank[f'latest_{o}']; p = preds[f'{profile}_{o}']
            rows[str(o)] = {'metrics': score(yt, p).tolist(),
                            'gain_pct': (100*(1-score(yt, p)/score(yt, b))).tolist(),
                            'initial_loss_directional_derivative': grad_stats(yt, b, p)}
        p = np.concatenate([preds[f'{profile}_{o}'] for o in EVAL])
        rows['pooled'] = {'metrics': score(yy, p).tolist(),
                          'gain_pct': (100*(1-score(yy, p)/score(yy, bb))).tolist()}
        result['candidates'][profile] = rows
        print(profile, rows['pooled'], flush=True)
    np.savez_compressed(P/'day_robust_predictions.npz', **preds)
    (P/'day_robust_results.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
