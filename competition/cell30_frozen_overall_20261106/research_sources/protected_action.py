"""Calibrate first moments separately and protect RMSE in the joint point decision."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from calibrate_distribution import ORIGINS, combined_action, estimate_support, load_forecasts
from evaluate_frozen import score
from train_daily_network import DEVELOPMENT, HORIZON, LOCKED, sha, write


MODES = ('rmse_double', 'rmse_high_flow', 'rmse_budget')
SPLITS = {'flow': 0, 'flow_clock': 1}
STRENGTHS = (.6, .9)


def moment_design(p, r65, origin):
    x = p / 1e6
    low = 1 - expit(np.log(p / 300000) / .5)
    high = expit(np.log(p / 1000000) / .5)
    partition = np.stack([low, 1 - low - high, high], axis=-1)
    clock = (1 + np.cos((origin + np.arange(HORIZON) - 2) * 2 * np.pi / 288))[:, None, None] / 2
    gated = np.concatenate([partition * clock, partition * (1 - clock)], axis=-1)
    by_cell = x[..., None] * np.eye(p.shape[1])[None]
    design = np.concatenate([x[..., None] * gated, by_cell], axis=-1)
    mean_prior = p + .5 * high * (r65 - p)
    return design, mean_prior


def fit_first_moment(y, base, r65, origin):
    prior = [s for s in ORIGINS if s + HORIZON <= origin]
    timestamps = np.concatenate([np.arange(s, s + HORIZON) for s in prior])
    assert timestamps.max() < origin
    design, center = (np.concatenate(v) for v in zip(*(moment_design(base[s], r65[s], s) for s in prior)))
    labels = (y[timestamps] - center).ravel() / 1e6
    design = design.reshape(-1, design.shape[-1])
    weights = np.exp((timestamps - origin) / 576) / np.bincount(timestamps)[timestamps]
    w = np.repeat(weights, base[origin].shape[1])
    w /= w.sum()
    ridge = np.r_[np.full(6, .035), np.full(base[origin].shape[1], .10)]
    covariance = design.T @ (design * w[:, None]) + np.diag(ridge)
    theta = np.linalg.solve(covariance, design.T @ (w * labels))
    x, center = moment_design(base[origin], r65[origin], origin)
    p = base[origin]
    mean = np.clip(center + (x @ theta) * 1e6, .72 * p, 1.40 * p)
    return mean, dict(prior=prior, max_training_label=int(timestamps.max()), coefficients=theta.tolist())


def choose_action(p, support, mass, scales, frequencies, moment, mode):
    nominal_mean = np.sum(support * mass[:, None, None], axis=0)
    mean = .30 * nominal_mean + .70 * moment
    if mode == 'rmse_double':
        return combined_action(p, support, mass, scales, frequencies, mean, 2.), 2.
    if mode == 'rmse_high_flow':
        high = expit(np.log(p / 850000) / .55)
        return combined_action(p, support, mass, scales, frequencies, mean, 1 + 4 * high), None
    for weight in (1., 2., 4., 8., 16., 32.):
        action = combined_action(p, support, mass, scales, frequencies, mean, weight)
        squared_change = np.mean((action - p) * (action + p - 2 * mean))
        if squared_change <= 0:
            return action, weight
    return p.copy(), None


def forecast(y, p, quantiles, r65, origin):
    moment, audit = fit_first_moment(y, p, r65, origin)
    predictions, decisions = {}, {}
    for label, split in SPLITS.items():
        support, mass, scales, frequency, support_audit = estimate_support(y, p, quantiles, origin, split, .75)
        for mode in MODES:
            action, weight = choose_action(p[origin], support, mass, scales, frequency, moment, mode)
            for strength in STRENGTHS:
                name = f'{label}_{mode}_{strength}'
                predictions[name] = p[origin] + strength * (action - p[origin])
            decisions[f'{label}_{mode}'] = dict(rmse_weight=weight, distribution=support_audit)
    return predictions, dict(moment=audit, decisions=decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--r65-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    p, quantiles = load_forecasts(args.bundle)
    r65 = {}
    for o in ORIGINS:
        with np.load(args.r65_run / f'predictions_{o}.npz') as arrays:
            r65[o] = arrays['reference']
    write(args.output / 'plan.json', dict(source_sha256=sha(Path(__file__)), development=DEVELOPMENT, locked=LOCKED,
        models=MODES, distribution_splits=SPLITS, strength=STRENGTHS,
        moment='Shrinkage ridge on mature squared residuals around a forecast-only R65 peak prior.',
        selection='At least .5% mean gain and no one metric regresses over .25%, first on development, then one frozen recipe on locked day.',
        history_previously_exposed=True, official_scores_used_for_fitting=False))
    past = pd.read_csv(args.bundle / 'cell_30_train.csv', nrows=LOCKED).iloc[:, 1:].to_numpy(float)
    dev, audit = {}, {}
    for o in DEVELOPMENT:
        dev[o], audit[o] = forecast(past, p, quantiles, r65, o)
    truth = np.concatenate([past[o:o + HORIZON] for o in DEVELOPMENT])
    reference = np.concatenate([p[o] for o in DEVELOPMENT])
    rows = {name: score(truth, np.concatenate([dev[o][name] for o in DEVELOPMENT]), reference)
            for name in dev[DEVELOPMENT[0]]}
    ranking = sorted(rows, key=lambda name: rows[name]['average_gain_pct'], reverse=True)
    selected = next((name for name in ranking if rows[name]['qualified']), None)
    write(args.output / 'frozen_selection.json', dict(selected=selected, rankings=ranking, development=rows,
          locked_labels_read=False))
    write(args.output / 'development_parameters.json', audit)
    for name in ranking:
        row = rows[name]
        print(name, round(row['average_gain_pct'], 5), [round(float(v), 5) for v in row['gains_pct'].values()],
              row['qualified'], flush=True)
    result = dict(selected=selected, locked_evaluated=False, official_submission=False)
    if selected and not args.development_only:
        locked, locked_parameters = forecast(past, p, quantiles, r65, LOCKED)
        full = pd.read_csv(args.bundle / 'cell_30_train.csv').iloc[:, 1:].to_numpy(float)
        locked_score = score(full[LOCKED:LOCKED + HORIZON], locked[selected], p[LOCKED])
        result.update(locked_evaluated=True, locked=locked_score)
        write(args.output / 'locked_parameters.json', locked_parameters)
        if locked_score['qualified']:
            final, parameters = forecast(full, p, quantiles, r65, 1728)
            template = pd.read_csv(args.bundle / 'cell_30_test.csv')
            template.iloc[:, 1:] = final[selected]
            path = args.output / 'CELL30_PROTECTED_DISTRIBUTION_BALANCED.csv'
            template.to_csv(path, index=False, float_format='%.10f')
            saved = pd.read_csv(path)
            assert saved.shape == (289, 31) and saved.timestamp.equals(template.timestamp)
            assert saved.columns.equals(template.columns)
            np.testing.assert_allclose(saved.iloc[:, 1:], final[selected], rtol=1e-12, atol=1e-7)
            write(args.output / 'formal_parameters.json', parameters)
            result['candidate_sha256'] = sha(path)
    write(args.output / 'result.json', result)
    print(result)


if __name__ == '__main__':
    main()
