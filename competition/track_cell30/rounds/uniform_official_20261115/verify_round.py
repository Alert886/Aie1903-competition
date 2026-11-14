"""Checks the NEW correction layer, not inherited upstream model selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from cdf_joint import OS, EVAL, H, resolved, masses, score
from train_conflict import features, Residual
from day_robust import fit, evaluator

P = Path(__file__).resolve().parent


def main():
    y = pd.read_csv(P/'inputs/weekday.csv').iloc[:, 1:].to_numpy(float)
    bank = dict(np.load(P/'inputs/parent_native.npz'))
    rng = np.random.default_rng(1903)
    checks = {}
    for o in EVAL+[1728]:
        altered_y = y.copy()
        altered_y[o-290:] = rng.uniform(1, 1e9, altered_y[o-290:].shape)
        altered_bank = {k: v.copy() for k, v in bank.items()}
        for k in altered_bank:
            if k != 'levels' and int(k.rsplit('_', 1)[1]) > o:
                altered_bank[k] = rng.uniform(1, 1e8, altered_bank[k].shape)
        # Pass the full changed arrays, rather than identical pre-truncated inputs.
        f, b = features(o, bank, y)
        fm, bm = features(o, altered_bank, altered_y)
        assert np.array_equal(f, fm) and np.array_equal(b, bm)
        for mode in ['global', 'group']:
            a, _ = masses(o, bank, y, mode)
            am, _ = masses(o, altered_bank, altered_y, mode)
            assert np.array_equal(a, am)
        for profile in ['pooled', 'worst_day']:
            a, _ = fit(o, bank, y, profile)
            am, _ = fit(o, altered_bank, altered_y, profile)
            np.testing.assert_allclose(a, am, rtol=0, atol=1e-7)
        ix, ch = resolved(o)
        assert len(ix) == len(set(ix)) and min(ix) >= 290 and max(ix) < o
        checks[str(o)] = {'future_mutation_invariant_new_features': True,
                          'future_mutation_invariant_cdf_calibration': True,
                          'future_mutation_invariant_six_coefficient_fit': True,
                          'max_training_target': max(ix), 'unique_target_rows': len(ix),
                          'has_actual_future_values_to_mutate': o < 1728}
    # Exact model replay is performed on the same GPU/runtime that produced the arrays.
    stored = np.load(P/'conflict_predictions.npz')
    replay = {}
    yf = y.astype(np.float32)
    for o in EVAL+[1728]:
        x, b = features(o, bank, yf[:o-290]); d = x.shape[-1]
        for profile in ['mgda', 'weighted']:
            ck = torch.load(P/f'conflict_models/{profile}_{o}.pt', map_location='cuda', weights_only=False)
            model = Residual(d).cuda(); model.load_state_dict(ck['state']); model.eval()
            xx = np.clip((x.reshape(-1, d)-ck['mean'])/ck['scale'], -5, 5)
            with torch.no_grad():
                tx = torch.tensor(xx, device='cuda'); tb = torch.tensor(b.ravel(), device='cuda')
                p = (.5*tb+.5*model(tx, tb)).cpu().numpy().reshape(H, 30)
            expected = stored[f'{profile}_{o}']
            np.testing.assert_allclose(p, expected, rtol=2e-6, atol=1)
            assert np.isfinite(p).all() and (p >= .9*b-1).all() and (p <= 1.1*b+1).all()
            replay[f'{profile}_{o}'] = float(np.max(abs(p-expected)))
    for stem in ['guarded_conflict', 'guarded_day', 'grid_day']:
        p = np.load(P/f'{stem}_predictions.npz')
        meta = json.loads((P/f'{stem}_results.json').read_text())
        for o in EVAL+[1728]:
            for kind in ['mlp', 'linear']:
                info = meta['fits'][f'{kind}_{o}']
                assert info['train_max_target'] < info['validation_min_target'] <= info['validation_max_target'] < o
                if info['selected_step'] == 0:
                    assert np.array_equal(p[f'{kind}_{o}'], bank[f'latest_{o}'])
    # Five-loss analytic derivatives must agree with a finite difference calculation.
    yy = rng.uniform(1e4, 6e6, (128, 30)); bb = yy*rng.uniform(.7, 1.3, yy.shape)
    dd = bb[..., None]*rng.uniform(-1, 1, (*yy.shape, 6))
    ev = evaluator(yy, bb, dd); w = np.array([.001, -.002, .001, -.001, .002, -.002])
    _, analytic = ev(w); numeric = np.zeros_like(analytic)
    eps = min(1e-7, float(np.min(abs(bb+dd@w-yy)))/float(np.max(abs(dd)))/10)
    for j in range(6):
        delta = np.eye(6)[j]*eps
        numeric[:, j] = (ev(w+delta)[0]-ev(w-delta)[0])/(2*eps)
    np.testing.assert_allclose(numeric, analytic, atol=2e-6, rtol=2e-5)
    results = {'status': 'passed_new_layer_checks', 'origins': checks,
               'saved_model_replay_max_abs_error': replay,
               'guarded_fallback_exact': True,
               'analytic_gradient_max_abs_error': float(np.max(abs(analytic-numeric))),
               'limitations': 'Fixed legacy forecast caches remain trusted inputs with historical selection/Sunday exposure. These checks do not verify or erase upstream leakage, prove generalization, or make reused windows blind. Formal 1728 has no available future labels; historical mutation checks provide the nontrivial boundary tests.'}
    (P/'verification.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
