"""Distribution-level common descent and conditional specialist activation.

These are model-distribution risk guarantees, NOT real-target guarantees.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from cdf_joint import OS, H, EVAL, resolved, score, masses, decisions, grad_stats
P = Path(__file__).resolve().parent
ARMS = ['confident_mask1m', 'pareto_group', 'pareto_union']


def risks(q, m, p):
    e = abs(q-p[None])
    return np.stack([(m*e).sum(0), (m*e*e).sum(0),
                     (m*e/np.maximum(q, 1)).sum(0),
                     (m*e/np.maximum(q, 1)*(q >= 3e5)).sum(0),
                     (m*e/np.maximum(q, 1)*(q >= 1e6)).sum(0)])


def main():
    plan = {'arms': ARMS, 'same_parent': 'Substantial', 'action_clip_relative': .2, 'blend': .25,
            'confidence_gate': 'max(2*P(Y>=1e6)-1,0)^2; probability uses forecast atoms and past-calibrated masses, never current target',
            'pareto_projection': 'clip parent to [min(a_j),max(a_j)] for median, mean, inverse-y median and two masked inverse-y medians',
            'union_projection': 'same interval over nominal and group-calibrated distributions, 10 actions in total',
            'new_evidence': 'Official 1m specialist scored 23.0055 but MAE 613391.2089 and MAPE 152.8972; no official-score fitting, numeric score not used by optimizer',
            'selection': 'Fixed three mechanisms after earlier failures; no confidence/strength/threshold sweep on reused outer windows.'}
    (P/'pareto_projection_plan.json').write_text(json.dumps(plan, indent=2))
    y = pd.read_csv(P/'inputs/weekday.csv').iloc[:, 1:].to_numpy(float)
    bank = np.load(P/'inputs/parent_native.npz'); preds = {}; diag = {}
    for o in OS[1:]:
        b = bank[f'latest_{o}']; q = bank[f'quantiles_{o}']; ix, ch = resolved(o)
        ref = score(y[np.array(ix)-290], np.stack([bank[f'latest_{s}'][h] for s, h in ch]))
        mg, _ = masses(o, bank, y, 'group'); mn, _ = masses(o, bank, y, 'nominal')
        ag = decisions(q, mg, b, ref); an = decisions(q, mn, b, ref)
        fields = ['median', 'mean', 'mape', 'mask300k', 'mask1m']
        actions = np.stack([ag[k] for k in fields])
        union = np.concatenate([actions, np.stack([an[k] for k in fields])])
        gate = np.maximum(2*(mg*(q >= 1e6)).sum(0)-1, 0)**2
        directions = {'confident_mask1m': gate*np.clip(ag['mask1m']-b, -.2*b, .2*b),
                      'pareto_group': np.clip(b, actions.min(0), actions.max(0))-b,
                      'pareto_union': np.clip(b, union.min(0), union.max(0))-b}
        diag[str(o)] = {}
        for arm, direction in directions.items():
            p = b+.25*np.clip(direction, -.2*b, .2*b)
            preds[f'{arm}_{o}'] = p
            expected_gain = []
            for m in [mg, mn] if arm == 'pareto_union' else [mg]:
                old = risks(q, m, b); new = risks(q, m, p)
                relative_change = (new-old)/np.maximum(old, 1e-12)
                if arm.startswith('pareto'):
                    assert relative_change.max() < 1e-9
                expected_gain.append((100*(1-new.sum((1, 2))/old.sum((1, 2)))).tolist())
            diag[str(o)][arm] = {'changed_fraction': float(np.mean(abs(p-b)>1e-6)),
                                'model_risk_gain_pct_MSE_not_RMSE': expected_gain,
                                'max_relative_correction': float(np.max(abs(p/b-1)))}
    result = {'plan': plan, 'model_distribution_diagnostics': diag, 'candidates': {}}
    yy = np.concatenate([y[o-290:o-290+H] for o in EVAL])
    bb = np.concatenate([bank[f'latest_{o}'] for o in EVAL])
    for arm in ARMS:
        rows = {}
        for o in EVAL:
            yt = y[o-290:o-290+H]; b = bank[f'latest_{o}']; p = preds[f'{arm}_{o}']
            rows[str(o)] = {'metrics': score(yt, p).tolist(),
                            'gain_pct': (100*(1-score(yt, p)/score(yt, b))).tolist(),
                            'initial_loss_directional_derivative': grad_stats(yt, b, p)}
        pp = np.concatenate([preds[f'{arm}_{o}'] for o in EVAL])
        rows['pooled'] = {'metrics': score(yy, pp).tolist(),
                          'gain_pct': (100*(1-score(yy, pp)/score(yy, bb))).tolist()}
        bands = {}
        for lo, hi in [(0, 3e5), (3e5, 1e6), (1e6, 3e6), (3e6, float('inf'))]:
            m = (yy >= lo)&(yy < hi)
            bands[str(int(lo))] = {'count': int(m.sum()),
                'MAE_change_contribution': float((abs(pp-yy)-abs(bb-yy))[m].sum()/yy.size),
                'MSE_change_contribution': float(((pp-yy)**2-(bb-yy)**2)[m].sum()/yy.size)}
        rows['true_bands_diagnostic_only'] = bands
        result['candidates'][arm] = rows
        print(arm, rows['pooled'], flush=True)
    np.savez_compressed(P/'pareto_projection_predictions.npz', **preds)
    (P/'pareto_projection_results.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
