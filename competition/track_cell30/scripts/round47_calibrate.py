"""Small smooth residual models; selection sees inner holdouts, never the outer block."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round46_evaluate import candidates
from round47_protocol import SEEDS, FAMILIES, STRENGTHS, CAP, RIDGE

OUT = ROOT.parent / 'round47_cell30_nested_residual_20261104'
R46 = ROOT.parent / 'round46_cell30_sunday_block_holdout_20261104'


def features(base, expert_map, family):
    b = np.maximum(base, 1.)
    below = expit(np.log(b / 3e5) / .5)
    above = expit(np.log(b / 1e6) / .5)
    flow = np.stack([1-below, below-above, above], -1)
    if family == 'flow': return flow
    phase = np.arange(len(b)) * 2 * np.pi / 288
    if family == 'flow_clock':
        return np.concatenate([flow, flow*np.sin(phase)[:, None, None], flow*np.cos(phase)[:, None, None]], -1)
    assert family == 'flow_experts'
    expert_stack = np.stack(list(expert_map.values()), -1)
    spread = np.quantile(expert_stack, .75, axis=-1) - np.quantile(expert_stack, .25, axis=-1)
    context = np.stack([expert_map['timestral_raw_median']-base,
                        expert_map['lstm_simple']-base, spread], -1)
    context = np.clip(context / np.maximum(b[..., None], 3e5) / .25, -1, 1)
    return np.concatenate([flow, context], -1)


def predict(base, x, theta, strength=1.):
    relative = CAP * np.tanh(np.einsum('...d,d->...', x, theta) / CAP)
    p = base * (1 + strength * relative)
    assert np.isfinite(p).all() and (p >= 0).all()
    assert np.max(abs(p-base)/np.maximum(base, 1.)) <= CAP * strength + 1e-12
    return p


def objective(theta, y, base, x):
    """Smooth one-unit absolute error approximates exact metrics; analytic gradient."""
    normal = metrics(y, base)
    assert (normal > 0).all(), 'Degenerate zero-error calibration reference.'
    flat_y = y.ravel(); flat_b = base.ravel(); xf = x.reshape(-1, x.shape[-1])
    z = np.tanh(xf @ theta / CAP); p = flat_b * (1 + CAP*z)
    e = p-flat_y; soft_abs = np.sqrt(e*e+1.)
    weights = np.full(len(e), 1/(len(e)*normal[0]))
    for threshold, denom in [(0, normal[2]/100), (3e5, normal[3]/100), (1e6, normal[4]/100)]:
        m = flat_y > 0 if threshold == 0 else flat_y >= threshold
        assert m.any()
        weights[m] += 1/(m.sum()*flat_y[m]*denom)
    rmse = np.sqrt(np.mean(e*e)+1.)
    loss = (np.dot(weights, soft_abs)+rmse/normal[1])/5 + RIDGE*np.sum(theta**2)/CAP**2
    de = (weights*e/soft_abs + e/(len(e)*rmse*normal[1]))/5
    grad = xf.T @ (de * flat_b * (1-z*z)) + 2*RIDGE*theta/CAP**2
    return loss, grad


def fit(y, base, x):
    assert np.isfinite(y).all() and np.isfinite(base).all() and np.isfinite(x).all()
    result = minimize(objective, np.zeros(x.shape[-1]), args=(y, base, x), jac=True,
        method='L-BFGS-B', bounds=[(-.5, .5)]*x.shape[-1],
        options=dict(maxiter=400, ftol=1e-11, gtol=1e-7))
    if not result.success:
        raise RuntimeError(f'Calibration optimization failed: {result.message}')
    assert np.isfinite(result.x).all()
    return result.x, dict(iterations=int(result.nit), loss=float(result.fun), success=True)


def choose_and_fit(labels, outer, inner_predictions, outer_prediction, expert_map):
    y = np.asarray(labels, float).copy()
    y[outer*72:(outer+1)*72] = np.nan  # defense at the selection boundary
    block = np.arange(288)//72; allowed = block != outer
    assert np.isfinite(y[allowed]).all()
    inner_refs, candidate_predictions, fitted = {}, {}, {}
    for inner, p in inner_predictions.items():
        assert inner != outer
        train = allowed & (block != inner); valid = block == inner
        assert train.sum() == 144 and valid.sum() == 72
        inner_refs[inner] = p[valid]
        for family in FAMILIES:
            x = features(p, expert_map, family)
            theta, info = fit(y[train], p[train], x[train])
            fitted[f'{inner}:{family}'] = dict(theta=theta.tolist(), **info)
            for strength in STRENGTHS:
                candidate_predictions.setdefault((family, strength), {})[inner] = predict(p[valid], x[valid], theta, strength)
    indices = sorted(inner_predictions)
    truth = np.concatenate([y[block == i] for i in indices])
    ref = np.concatenate([inner_refs[i] for i in indices]); baseline = metrics(truth, ref)
    records = []; eligible = []
    for (family, strength), predictions in candidate_predictions.items():
        scores = metrics(truth, np.concatenate([predictions[i] for i in indices]))
        ratios = scores/baseline
        block_scores = [metrics(y[block == i], predictions[i]) for i in indices]
        block_reference = [metrics(y[block == i], inner_refs[i]) for i in indices]
        counts = [int((a < b).sum()) for a, b in zip(block_scores, block_reference)]
        qualifies = bool((ratios < 1).sum() >= 4 and max(ratios) <= 1.02 and sum(n >= 4 for n in counts) >= 2)
        record = dict(family=family, strength=strength, inner_scores=dict(zip(METRICS, scores)),
            mean_ratio=float(ratios.mean()), improved_metrics=int((ratios < 1).sum()),
            improved_metrics_by_inner_block=counts, qualifies=qualifies)
        records.append(record)
        if qualifies: eligible.append(record)
    if not eligible:
        return outer_prediction.copy(), dict(outer=outer, selection='identity', reason='no inner candidate qualified',
            candidates=records, inner_fits=fitted, inner_baseline=dict(zip(METRICS, baseline)))
    dims = dict(flow=3, flow_clock=9, flow_experts=6)
    best = min(eligible, key=lambda r: (r['mean_ratio'], dims[r['family']], r['strength']))
    x = features(outer_prediction, expert_map, best['family'])
    theta, info = fit(y[allowed], outer_prediction[allowed], x[allowed])
    p = predict(outer_prediction, x, theta, best['strength'])
    return p, dict(outer=outer, selection=best['family'], strength=best['strength'], theta=theta.tolist(),
        refit=info, candidates=records, inner_fits=fitted, inner_baseline=dict(zip(METRICS, baseline)),
        fit_rows=int(allowed.sum()), excluded_rows=[outer*72, (outer+1)*72])


def main():
    assert not (OUT/'selection_complete.json').exists(), 'Selection already frozen.'
    plan = read(OUT/'plan.json'); gpu = read(OUT/'gpu/complete.json')
    assert len(gpu['records']) == 30
    expected = {(tuple(item['pair']), s) for item in plan['pairs'] for s in SEEDS}
    assert {(tuple(r['pair']), r['seed']) for r in gpu['records']} == expected
    for r in gpu['records']:
        assert r['initialized_from_random'] and r['excluded_blocks_mutation_invariant'] and r['all_input_intervals_exhaustively_checked']
        item = next(i for i in plan['pairs'] if i['pair'] == r['pair'])
        assert r['input_sha256'] == item['sha256']
    cache = {}; r41 = ROOT.parent/'round41_cell30_sunday_holdout_20261103/frozen'
    for name, digest in plan['backbone_prediction_hashes'].items():
        path = r41/name/'prediction_1440.npy'; assert sha(path) == digest
        cache[name] = np.load(path)
    expert_map = {n:cache[n][:288] for n in plan['expert_names']}
    experts = np.stack([cache[n] for n in plan['expert_names']], -1)
    dates = pd.date_range('2024-12-01', periods=289, freq='5min')
    records = []; hashes = {}
    for backbone in plan['backbones']:
        inner_pool = {}
        for item in plan['pairs']:
            pair, tag = tuple(item['pair']), item['tag']
            eq = np.stack([np.load(OUT/f'gpu/runs/{tag}/s{s}/equal/prediction.npy') for s in SEEDS])
            we = np.stack([np.load(OUT/f'gpu/runs/{tag}/s{s}/weekend/prediction.npy') for s in SEEDS])
            inner_pool[pair] = candidates(cache[backbone], eq, we, experts, dates)['R45_method'][:288]
        for outer in range(4):
            # Only the outer-sanitized input is read for labels. Full Sunday labels are unavailable here.
            table = pd.read_csv(R46/f'fold{outer}_train_SANITIZED.csv')
            y = table.iloc[2:290, 1:].to_numpy(float)
            assert np.isnan(y[outer*72:(outer+1)*72]).all()
            ref = np.load(R46/f'predictions/{backbone}/fold{outer}/R45_method.npy')[:288]
            inner = {i:inner_pool[tuple(sorted((outer, i)))] for i in range(4) if i != outer}
            p, selection = choose_and_fit(y, outer, inner, ref, expert_map)
            dest = OUT/f'predictions/{backbone}/fold{outer}'; dest.mkdir(parents=True, exist_ok=True)
            np.save(dest/'R45_reference.npy', ref); np.save(dest/'R47_nested.npy', p)
            write(dest/'selection.json', selection); hashes[f'{backbone}/{outer}'] = sha(dest/'R47_nested.npy')
            records.append(dict(backbone=backbone, **selection))
            print('FROZEN', backbone, outer, selection['selection'], selection.get('strength', 0), flush=True)
    write(OUT/'selection_complete.json', dict(records=records, prediction_hashes=hashes,
        outer_truth_used=False, nested_training_complete=True, automatic_submission=False))


if __name__ == '__main__': main()
