"""Verify the three frozen Cell 30 specialist CSVs from saved model inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dual_percentage import build_dual
from fit_specialists import HORIZON, METHODS, ORIGINS, TARGETS, evaluate, features, sha, write_json


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(bundle):
    manifest = read(bundle / 'manifest.json')
    for name, item in manifest.items():
        path = bundle / name
        assert path.resolve().is_relative_to(bundle.resolve())
        assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256'], name
    selected = read(bundle / 'specialists/evaluation.json')
    weights = read(bundle / 'specialists/parameters.json')
    dual = read(bundle / 'dual/evaluation.json')
    y = pd.read_csv(bundle / 'cell_30_train.csv').iloc[:, 1:].to_numpy(float)
    template = pd.read_csv(bundle / 'cell_30_test.csv')
    baseline, forecasts = {}, {name: {} for name in [*TARGETS, 'DUAL_PERCENTAGE']}
    for origin in ORIGINS:
        folder = bundle / 'origins' / str(origin)
        base = {name: np.load(folder / f'{name}.npy') for name in ('latest', 'learned')}
        baseline[origin] = base['learned']
        q = np.load(folder / 'quantiles.npy')
        for metric, threshold in TARGETS.items():
            model = selected['selected'][metric]
            [(anchor, method)] = [(a, m) for a in base for m in METHODS if model == f'{metric}_{a}_{m}']
            other = 'latest' if anchor == 'learned' else 'learned'
            matrix, bounds, _ = features(base[anchor], base[other], q, origin, threshold, method)
            saved = weights[model][str(origin)]
            assert all(s + HORIZON <= origin for s in saved['prior'])
            assert saved['max_label'] is None or saved['max_label'] < origin
            theta = np.asarray(saved['coefficients'])
            assert all(lo - 1e-10 <= v <= hi + 1e-10 for v, (lo, hi) in zip(theta, bounds))
            forecasts[metric][origin] = np.maximum(base[anchor] + matrix @ theta, 1)
        parts = {metric: forecasts[metric][origin] for metric in TARGETS}
        forecasts['DUAL_PERCENTAGE'][origin] = build_dual(parts, q)[dual['selected']]
    outputs = {}
    for name, prediction in forecasts.items():
        filename = f'CELL30_XMTECH_{name}{"" if name == "DUAL_PERCENTAGE" else "_SPECIALIST"}.csv'
        actual = pd.read_csv(bundle / filename)
        assert actual.shape == (289, 31) and actual.columns.equals(template.columns)
        assert actual.timestamp.equals(template.timestamp)
        assert all(p.shape == (289, 30) and np.isfinite(p).all() and (p > 0).all() for p in prediction.values())
        np.testing.assert_allclose(actual.iloc[:, 1:], prediction[1728], rtol=1e-12, atol=1e-7)
        scores = evaluate(y, prediction, baseline)
        expected = (dual['candidates'][dual['selected']] if name == 'DUAL_PERCENTAGE'
                    else selected['candidates'][selected['selected'][name]])
        np.testing.assert_allclose(list(scores['metrics'].values()), list(expected['metrics'].values()), rtol=1e-12)
        outputs[name] = dict(csv=filename, sha256=sha(bundle / filename),
                             gains_pct=scores['gains_pct'], metrics=scores['metrics'])
    return dict(status='passed', manifest_files=len(manifest), replayed_origins=len(ORIGINS),
                outputs=outputs, official_submission=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--record', type=Path)
    args = parser.parse_args()
    result = verify(args.bundle)
    if args.record:
        write_json(args.record, result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
