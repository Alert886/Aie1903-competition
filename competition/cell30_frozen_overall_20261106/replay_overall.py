"""Rebuild the selected conditional distribution forecast from its frozen parameters."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ORIGINS = (861, 1150, 1439, 1728)
LEVELS = np.array([.01, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5,
                   .55, .6, .65, .7, .75, .8, .85, .9, .95, .99])
METRICS = ('MAE', 'RMSE', 'MAPE', 'MAPE_ge_300000', 'MAPE_ge_1000000')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metrics(y, p):
    e = abs(y - p)
    return np.array([e.mean(), np.sqrt(np.mean(e**2)),
                     *[100 * np.mean(e[mask] / y[mask]) for mask in (y > 0, y >= 300000, y >= 1000000)]])


def reproduce(p, q, fitted, cap):
    mass = np.diff(np.r_[0, (LEVELS[:-1] + LEVELS[1:]) / 2, 1])
    width = np.clip(np.log(np.maximum(q[18], 1) / np.maximum(q[2], 1)) / 2.56, .15, 1.3)
    group = np.digitize(p, [300000, 750000, 1500000])
    curves = np.stack([fitted['curves'][str(g)] for g in range(4)])
    adjustment = curves[group].transpose(2, 0, 1)
    empirical = p[None] * np.exp(np.clip(adjustment * width, -3.5, 2))
    native = p[None] * np.clip(q / np.maximum(q[10], 1), .02, 7.5)
    support = np.clip(np.concatenate([native, empirical]), 1, cap[None, None])
    masses = np.r_[.5 * mass, .5 * mass][:, None, None]
    scale = [fitted['normalizers'][name] for name in METRICS]
    mean = np.sum(support * masses, axis=0)
    abs_weight = np.broadcast_to(masses / scale[0], support.shape).copy()
    for i, t in enumerate((1, 300000, 1000000)):
        abs_weight += masses * (support >= t) * (100 / (support * scale[i + 2] * fitted['frequencies'][i]))
    lower, upper = .8 * p, 1.2 * p
    for _ in range(26):
        x = (lower + upper) / 2
        derivative = np.sum(abs_weight * np.where(x[None] >= support, 1, -1), axis=0)
        derivative += (x - mean) / scale[1]**2 + .12 * (x / p - 1) / p
        upper = np.where(derivative > 0, x, upper)
        lower = np.where(derivative > 0, lower, x)
    return p + .85 * ((lower + upper) / 2 - p)


def verify(bundle):
    manifest = read(bundle / 'manifest.json')
    for name, item in manifest.items():
        path = bundle / name
        assert path.resolve().is_relative_to(bundle.resolve())
        assert sha(path) == item['sha256'] and path.stat().st_size == item['bytes'], name
    y = pd.read_csv(bundle / 'cell_30_train.csv').iloc[:, 1:].to_numpy(float)
    freeze = read(bundle / 'selection/frozen_selection.json')
    result = read(bundle / 'selection/result.json')
    assert freeze['selected']['recipe'] == 'flow_0.85' and freeze['selected']['method'] == 'distribution'
    assert result['frozen_selection_sha256'] == sha(bundle / 'selection/frozen_selection.json')
    dev = read(bundle / 'selection/development_parameters.json')
    fitted = {o: dev[str(o)]['flow'] for o in ORIGINS[:2]}
    fitted[1439] = read(bundle / 'selection/locked_parameters.json')['flow']
    fitted[1728] = read(bundle / 'selection/formal_parameters.json')['flow']
    predictions, references = {}, {}
    for origin in ORIGINS:
        assert fitted[origin]['max_label'] < origin
        assert all(o + 289 <= origin for o in fitted[origin]['prior'])
        with np.load(bundle / f'origins/{origin}.npz') as inputs:
            p, q = inputs['reference'], inputs['quantiles']
        references[origin] = p
        predictions[origin] = reproduce(p, q, fitted[origin], 1.5 * y[:origin].max(0))
    locked = predictions[1439]
    np.testing.assert_allclose(locked, np.load(bundle / 'selection/locked_prediction.npy'), rtol=1e-12, atol=1e-8)
    lock_scores = metrics(y[1439:], locked)
    np.testing.assert_allclose(lock_scores, [result['locked']['metrics'][k] for k in METRICS], rtol=1e-12)
    dev_y = np.concatenate([y[o:o+289] for o in ORIGINS[:2]])
    dev_p = np.concatenate([predictions[o] for o in ORIGINS[:2]])
    np.testing.assert_allclose(metrics(dev_y, dev_p),
                               [freeze['selected']['pooled']['metrics'][k] for k in METRICS], rtol=1e-12)
    path = bundle / 'CELL30_FROZEN_OVERALL_RESEARCH.csv'
    table = pd.read_csv(path)
    template = pd.read_csv(bundle / 'cell_30_test.csv')
    assert table.shape == (289, 31) and table.columns.equals(template.columns) and table.timestamp.equals(template.timestamp)
    np.testing.assert_allclose(table.iloc[:, 1:], predictions[1728], rtol=1e-12, atol=1e-7)
    assert sha(path) == result['csv_sha256']
    actual = np.concatenate([y[o:o + 289] for o in ORIGINS[:-1]])
    p = np.concatenate([predictions[o] for o in ORIGINS[:-1]])
    ref = np.concatenate([references[o] for o in ORIGINS[:-1]])
    pooled = (1 - metrics(actual, p) / metrics(actual, ref)) * 100
    return dict(status='passed', manifest_files=len(manifest), origins=ORIGINS,
                csv_sha256=sha(path), historical_three_window_pooled_gain_pct=dict(zip(METRICS, pooled)),
                historical_three_window_mean_gain_pct=float(pooled.mean()), official_submission=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.bundle)))
