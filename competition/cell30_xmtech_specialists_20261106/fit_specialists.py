"""Fit separate Cell 30 MAPE and Masked MAPE @300k forecasts from mature errors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


HORIZON = 289
ORIGINS = (336, 625, 861, 1150, 1439, 1728)
PRIMARY = (861, 1150, 1439)
METRICS = ('MAE', 'RMSE', 'MAPE', 'MAPE_ge_300000', 'MAPE_ge_1000000')
TARGETS = {'MAPE': 0, 'MAPE_ge_300000': 300000}
METHODS = ('flow', 'flow_clock', 'posterior')
LEVELS = np.array([.01, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5,
                   .55, .6, .65, .7, .75, .8, .85, .9, .95, .99])
QUANTILE_FILES = ('raw_risk', 'log_joint', 'raw_long', 'raw_risk_absolute')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def metrics(y, p):
    difference = abs(y - p)
    return np.array([difference.mean(), np.sqrt(np.square(difference).mean()),
                     *[100 * np.mean(difference[m] / y[m])
                       for m in (y > 0, y >= 3e5, y >= 1e6)]])


def prior_indices(origin):
    return [s for s in ORIGINS if s + HORIZON <= origin]


def load_inputs(bundle, learned):
    y_frame = pd.read_csv(bundle / 'cell_30_train.csv')
    assert y_frame.equals(pd.read_csv(learned / 'learned_v1/cell_30_train.csv'))
    y = y_frame.iloc[:, 1:].to_numpy(float)
    paths = {
        'latest': {o: bundle / f'origins/{o}/expected_prediction.npy' for o in ORIGINS},
        'learned': {o: learned / f'learned_v1/predictions/{o}/full_balanced08.npy' for o in ORIGINS},
    }
    base = {name: {o: np.load(p) for o, p in items.items()} for name, items in paths.items()}
    prior_csv = pd.read_csv(learned / 'CELL30_LEARNED_MAPE.csv')
    template = pd.read_csv(bundle / 'cell_30_test.csv')
    assert template.shape == (HORIZON, 31) and prior_csv.columns.equals(template.columns)
    assert prior_csv.timestamp.equals(template.timestamp)
    np.testing.assert_allclose(prior_csv.iloc[:, 1:], base['learned'][1728], atol=1e-7, rtol=1e-12)
    quantiles, fingerprints = {}, {}
    for o in ORIGINS:
        source = [bundle / f'origins/{o}/{name}_quantiles.npy' for name in QUANTILE_FILES]
        q = np.mean([np.load(path) for path in source], axis=0)
        assert q.shape == (21, HORIZON, 30) and np.isfinite(q).all()
        assert (np.diff(q, axis=0) >= 0).all()
        quantiles[o] = q
        fingerprints[o] = {path.name: sha(path) for path in source}
    return y, base, quantiles, template, dict(train=sha(bundle / 'cell_30_train.csv'),
        base={k: {o: sha(p) for o, p in v.items()} for k, v in paths.items()}, quantiles=fingerprints)


def posterior_decision(q, threshold, p):
    """Approximate the median under inverse-traffic weights in the scored range."""
    masses = np.diff(np.r_[0, (LEVELS[1:] + LEVELS[:-1]) / 2, 1])
    floor = np.maximum(2000, .03 * q[10])
    support = np.maximum(q, floor)
    weights = masses[:, None, None] / support
    if threshold:
        weights = weights * (q >= threshold)
    cumulative = np.cumsum(weights, axis=0)
    total = cumulative[-1]
    index = (cumulative >= total[None] / 2).argmax(axis=0)
    choice = np.take_along_axis(support, index[None], axis=0)[0]
    return np.where(total > 0, choice, p)


def flow_partition(p, origin, clock):
    low = 1 - expit(np.log(p / 300000) / .42)
    high = expit(np.log(p / 1000000) / .42)
    gates = np.stack([low, 1 - low - high, high], axis=-1)
    if clock:
        angle = (origin + np.arange(HORIZON) - 2) * 2 * np.pi / 288
        night = (1 + np.cos(angle))[:, None, None] / 2
        gates = np.concatenate([gates * night, gates * (1 - night)], axis=-1)
    return gates


def features(p, alternate, q, origin, threshold, method):
    gates = flow_partition(p, origin, method == 'flow_clock')
    columns = p[..., None] * gates
    bounds = [(-.16, .16)] * gates.shape[-1]
    penalty = [.05 / len(bounds)] * len(bounds)
    if method == 'posterior':
        expert = posterior_decision(q, threshold, p)
        for delta in (expert - p, alternate - p):
            bounded = np.clip(delta, -.30 * p, .30 * p)
            columns = np.concatenate([columns, bounded[..., None] * gates], axis=-1)
        bounds.extend([(0, .65)] * 6)
        penalty.extend([.012 / 6] * 6)
    return columns, bounds, np.asarray(penalty)


def fit_weights(y, base, designs, origin, threshold, bounds, penalty):
    prior = prior_indices(origin)
    start = np.zeros(len(bounds))
    if not prior:
        return start, dict(prior=[], max_label=None, success=True)
    times = np.concatenate([np.arange(o, o + HORIZON) for o in prior])
    assert times.max() < origin
    truth = y[times]
    p = np.concatenate([base[o] for o in prior])
    x = np.concatenate([designs[o] for o in prior])
    decay = np.exp((times - origin) / 576) / np.bincount(times)[times]
    valid = truth > 0 if threshold == 0 else truth >= threshold
    weight = np.broadcast_to(decay[:, None], truth.shape)[valid].copy()
    weight /= weight.sum()
    relative = (p[valid] - truth[valid]) / truth[valid]
    x = x[valid] / truth[valid, None]

    def objective(theta):
        residual = relative + x @ theta
        smooth = np.sqrt(residual**2 + 1e-6)
        cost = weight @ smooth + penalty @ theta**2
        gradient = (weight * residual / smooth) @ x + 2 * penalty * theta
        return float(cost), gradient

    result = minimize(objective, start, jac=True, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 150, 'ftol': 1e-12, 'gtol': 1e-8})
    valid_fit = np.isfinite(result.x).all() and objective(result.x)[0] <= objective(start)[0]
    theta = result.x if valid_fit else start
    return theta, dict(prior=prior, max_label=int(times.max()), success=bool(result.success),
                       accepted_fit=bool(valid_fit), fitted_rows=int(valid.sum()))


def evaluate(y, predictions, reference):
    true = [y[o:o + HORIZON] for o in PRIMARY]
    forecast = [predictions[o] for o in PRIMARY]
    baseline = [reference[o] for o in PRIMARY]
    pooled = metrics(np.concatenate(true), np.concatenate(forecast))
    base = metrics(np.concatenate(true), np.concatenate(baseline))
    windows = {o: dict(zip(METRICS, 100 * (1 - metrics(t, p) / metrics(t, r))))
               for o, t, p, r in zip(PRIMARY, true, forecast, baseline)}
    return dict(metrics=dict(zip(METRICS, pooled)), gains_pct=dict(zip(METRICS, 100 * (1 - pooled / base))),
                window_gains_pct=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--learned', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    y, anchors, quantiles, template, inputs = load_inputs(args.bundle, args.learned)
    write_json(args.output / 'plan.json', dict(
        source_sha256=sha(Path(__file__)), inputs=inputs, origins=ORIGINS, primary=PRIMARY,
        targets=TARGETS, methods=METHODS,
        fit='Bounded relative-error calibration with 3 predicted-flow gates, optional clock gates or posterior inverse-traffic medians and alternate-anchor experts.',
        selection='At least 0.1% target improvement over the previous learned specialist, and improvement in at least 2/3 primary windows.',
        history_previously_exposed=True, official_scores_used_for_fitting=False, automatic_submission=False,
    ))
    candidates, outcomes, parameters = {}, {}, {}
    for metric, threshold in TARGETS.items():
        for anchor, base in anchors.items():
            alternate = anchors['learned' if anchor == 'latest' else 'latest']
            for method in METHODS:
                name = f'{metric}_{anchor}_{method}'
                designs = {}
                for origin in ORIGINS:
                    designs[origin], bounds, penalty = features(base[origin], alternate[origin],
                                                                 quantiles[origin], origin, threshold, method)
                p, fitted = {}, {}
                for origin in ORIGINS:
                    theta, audit = fit_weights(y, base, designs, origin, threshold, bounds, penalty)
                    if origin < len(y):
                        poisoned = y.copy()
                        poisoned[origin:] = 1e11
                        check, _ = fit_weights(poisoned, base, designs, origin, threshold, bounds, penalty)
                        np.testing.assert_array_equal(theta, check)
                    p[origin] = np.maximum(base[origin] + designs[origin] @ theta, 1)
                    fitted[origin] = dict(coefficients=theta.tolist(), **audit)
                candidates[name], parameters[name] = p, fitted
                row = evaluate(y, p, anchors['learned'])
                row['target'] = metric
                row['target_wins'] = sum(bool(v[metric] > 0) for v in row['window_gains_pct'].values())
                outcomes[name] = row
    selected = {}
    for metric in TARGETS:
        choices = [(row['gains_pct'][metric], name) for name, row in outcomes.items()
                   if row['target'] == metric and row['target_wins'] >= 2 and row['gains_pct'][metric] >= .1]
        selected[metric] = max(choices)[1] if choices else None
        if not choices:
            continue
        name = selected[metric]
        final = candidates[name][1728]
        assert final.shape == (289, 30) and np.isfinite(final).all() and (final >= 1).all()
        output = args.output / f'CELL30_XMTECH_{metric}_SPECIALIST.csv'
        export = template.copy()
        export.iloc[:, 1:] = final
        export.to_csv(output, index=False, float_format='%.10f')
        replay = pd.read_csv(output)
        assert replay.timestamp.equals(template.timestamp) and replay.columns.equals(template.columns)
        np.testing.assert_allclose(replay.iloc[:, 1:], final, rtol=1e-12, atol=1e-7)
    for origin in ORIGINS:
        np.savez_compressed(args.output / f'predictions_{origin}.npz',
                            **{k: p[origin] for k, p in candidates.items()})
    write_json(args.output / 'parameters.json', parameters)
    write_json(args.output / 'evaluation.json', dict(selected=selected, candidates=outcomes,
        latest_vs_learned=evaluate(y, anchors['latest'], anchors['learned']), automatic_submission=False))
    for metric in TARGETS:
        ranked = sorted(((row['gains_pct'][metric], name, row['target_wins'])
                         for name, row in outcomes.items() if row['target'] == metric), reverse=True)
        print(metric, [(round(float(v), 5), name, wins) for v, name, wins in ranked],
              'selected:', selected[metric], flush=True)


if __name__ == '__main__':
    main()
