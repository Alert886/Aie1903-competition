"""Fit a conditional distribution from matured forecast errors, then solve five-risk decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_frozen import METRICS, metrics, score
from train_daily_network import DEVELOPMENT, HORIZON, LOCKED, sha, write


ORIGINS = (336, 625, 861, 1150, 1439, 1728)
LEVELS = np.array([.01, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5,
                   .55, .6, .65, .7, .75, .8, .85, .9, .95, .99])
MASS = np.diff(np.r_[0, (LEVELS[1:] + LEVELS[:-1]) / 2, 1])
KINDS = {'native_only': (0, 0.), 'flow': (0, .5), 'flow_clock': (1, .75), 'flow_spread': (2, .75)}
STRENGTHS = (.50, .85)
QUANTILES = ('raw_risk', 'log_joint', 'raw_long', 'raw_risk_absolute')


def load_forecasts(bundle):
    base, quantile = {}, {}
    for o in ORIGINS:
        folder = bundle / f'origins/{o}'
        base[o] = np.load(folder / 'expected_prediction.npy')
        quantile[o] = np.mean([np.load(folder / f'{name}_quantiles.npy') for name in QUANTILES], axis=0)
    return base, quantile


def groups(base, q, origin, split):
    flow = np.digitize(base, [300000, 750000, 1500000])
    width = np.clip(np.log(np.maximum(q[18], 1) / np.maximum(q[2], 1)) / 2.56, .15, 1.3)
    if split == 1:
        night = ((origin + np.arange(HORIZON) - 2) % 288 < 96)[:, None]
        group = 2 * flow + night
    elif split == 2:
        group = 2 * flow + (width > .42)
    else:
        group = flow
    return flow, group, width


def weighted_quantile(values, weights):
    order = np.argsort(values, kind='stable')
    v, w = values[order], weights[order]
    return np.interp(LEVELS, (np.cumsum(w) - w / 2) / w.sum(), v)


def estimate_support(y, base, q, origin, split, empirical_weight):
    prior = [s for s in ORIGINS if s + HORIZON <= origin]
    assert prior and max(prior) + HORIZON - 1 < origin
    timestamps = np.concatenate([np.arange(s, s + HORIZON) for s in prior])
    truth = y[timestamps]
    p = np.concatenate([base[s] for s in prior])
    meta = [groups(base[s], q[s], s, split) for s in prior]
    flow, group, width = (np.concatenate(field) for field in zip(*meta))
    weights = np.exp((timestamps - origin) / 576) / np.bincount(timestamps)[timestamps]
    weights = np.broadcast_to(weights[:, None], truth.shape)
    standardized = np.clip(np.log(np.maximum(truth, 1) / p) / width, -5, 5)
    global_shape = weighted_quantile(standardized.ravel(), weights.ravel())
    curves = {}
    for g in range(4 if not split else 8):
        f = g if split == 0 else g // 2
        broad = flow == f
        specific = group == g
        broad_shape = weighted_quantile(standardized[broad], weights[broad]) if broad.any() else global_shape
        count = float(weights[specific].sum())
        local_shape = weighted_quantile(standardized[specific], weights[specific]) if count else broad_shape
        shrink = count / (count + 450)
        curves[g] = shrink * local_shape + (1 - shrink) * broad_shape
    _, forecast_group, forecast_width = groups(base[origin], q[origin], origin, split)
    adjustment = np.asarray([curves[g] for g in sorted(curves)])[forecast_group].transpose(2, 0, 1)
    empirical = base[origin][None] * np.exp(np.clip(adjustment * forecast_width, -3.5, 2))
    native = base[origin][None] * np.clip(q[origin] / np.maximum(q[origin][10], 1), .02, 7.5)
    cap = 1.5 * np.max(y[:origin], axis=0)
    distribution = np.clip(np.concatenate([native, empirical]), 1, cap[None, None])
    masses = np.r_[(1 - empirical_weight) * MASS, empirical_weight * MASS]
    # Normalize each loss with the reference's mature risk and its own scored mass.
    normalizers = metrics(truth, p)
    frequencies = [(truth >= limit).mean() for limit in (1, 300000, 1000000)]
    audit = dict(prior=prior, max_label=int(timestamps.max()), curves={g: v.tolist() for g, v in curves.items()},
                 normalizers=dict(zip(METRICS, normalizers)), frequencies=frequencies)
    return distribution, masses, normalizers, frequencies, audit


def combined_action(base, distribution, masses, scales, frequencies, mean_override=None, rmse_weight=1.):
    support = distribution
    mass = masses[:, None, None]
    mean = np.sum(support * mass, axis=0) if mean_override is None else mean_override
    abs_weights = np.broadcast_to(mass / scales[0], support.shape).copy()
    for index, threshold in enumerate((1, 300000, 1000000)):
        abs_weights += mass * (support >= threshold) * (100 / (support * scales[index + 2] * frequencies[index]))
    low, high = .80 * base, 1.20 * base
    for _ in range(26):
        mid = (low + high) / 2
        relative_derivative = np.sum(abs_weights * np.where(mid[None] >= support, 1, -1), axis=0)
        squared_derivative = rmse_weight * (mid - mean) / scales[1]**2
        ridge_derivative = .12 * (mid / base - 1) / base
        increasing = relative_derivative + squared_derivative + ridge_derivative > 0
        high = np.where(increasing, mid, high)
        low = np.where(increasing, low, mid)
    return (low + high) / 2


def candidates(y, base, quantiles, origin):
    predictions, audits = {}, {}
    for name, (split, weight) in KINDS.items():
        support, masses, scales, frequencies, audit = estimate_support(y, base, quantiles, origin, split, weight)
        decision = combined_action(base[origin], support, masses, scales, frequencies)
        for strength in STRENGTHS:
            predictions[f'{name}_{strength}'] = base[origin] + strength * (decision - base[origin])
        audits[name] = audit
    return predictions, audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'plan.json', dict(source_sha256=sha(Path(__file__)), development=DEVELOPMENT, locked=LOCKED,
          recipes=KINDS, strengths=STRENGTHS, cap_relative=.20,
          modeling='Mature log-residual conditional distribution with shrinkage, mixed with native forecast quantiles. Analytic five-risk action.',
          development_gate='Average gain at least .5%, single regression no more than .25%.',
          previous_history_exposure=True, official_scores_used_for_fitting=False))
    p, q = load_forecasts(args.bundle)
    early_y = pd.read_csv(args.bundle / 'cell_30_train.csv', nrows=LOCKED).iloc[:, 1:].to_numpy(float)
    predictions, audits = {}, {}
    for o in DEVELOPMENT:
        predictions[o], audits[o] = candidates(early_y, p, q, o)
    truth = np.concatenate([early_y[o:o + HORIZON] for o in DEVELOPMENT])
    reference = np.concatenate([p[o] for o in DEVELOPMENT])
    rows = {name: score(truth, np.concatenate([predictions[o][name] for o in DEVELOPMENT]), reference)
            for name in predictions[DEVELOPMENT[0]]}
    ranked = sorted(rows, key=lambda name: rows[name]['average_gain_pct'], reverse=True)
    selected = next((name for name in ranked if rows[name]['qualified']), None)
    write(args.output / 'frozen_selection.json', dict(development=rows, rankings=ranked,
          selected=selected, locked_labels_read=False))
    write(args.output / 'development_audit.json', audits)
    for name in ranked:
        print(name, round(rows[name]['average_gain_pct'], 5),
              [round(v, 5) for v in rows[name]['gains_pct'].values()], rows[name]['qualified'], flush=True)
    result = dict(selected=selected, locked_evaluated=False, official_submission=False)
    if selected and not args.development_only:
        forecast, _ = candidates(early_y, p, q, LOCKED)
        y = pd.read_csv(args.bundle / 'cell_30_train.csv').iloc[:, 1:].to_numpy(float)
        locked = score(y[LOCKED:LOCKED + HORIZON], forecast[selected], p[LOCKED])
        result.update(locked_evaluated=True, locked=locked)
        if locked['qualified']:
            final, audit = candidates(y, p, q, 1728)
            template = pd.read_csv(args.bundle / 'cell_30_test.csv')
            template.iloc[:, 1:] = final[selected]
            path = args.output / 'CELL30_CONDITIONAL_DISTRIBUTION_BALANCED.csv'
            template.to_csv(path, index=False, float_format='%.10f')
            readback = pd.read_csv(path)
            assert readback.shape == (HORIZON, 31) and readback.timestamp.equals(template.timestamp)
            np.testing.assert_allclose(readback.iloc[:, 1:], final[selected], rtol=1e-12, atol=1e-7)
            write(args.output / 'formal_distribution_parameters.json', audit)
            result['candidate_sha256'] = sha(path)
    write(args.output / 'result.json', result)
    print(result)


if __name__ == '__main__':
    main()
