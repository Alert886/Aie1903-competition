"""Check whether one Cell 30 CSV can target both percentage boards."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fit_specialists import LEVELS, ORIGINS, TARGETS, evaluate, load_inputs, sha, write_json


def build_dual(selected, quantiles):
    masses = np.diff(np.r_[0, (LEVELS[1:] + LEVELS[:-1]) / 2, 1])
    high_probability = np.sum(masses[:, None, None] * (quantiles >= 300000), axis=0)
    mape = selected['MAPE']
    masked = selected['MAPE_ge_300000']
    gates = {'half': .5, 'probability': high_probability, 'probability_squared': high_probability**2}
    return {name: mape + weight * (masked - mape) for name, weight in gates.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--learned', type=Path, required=True)
    parser.add_argument('--specialists', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    y, anchors, q, template, provenance = load_inputs(args.bundle, args.learned)
    names = json.loads((args.specialists / 'evaluation.json').read_text(encoding='utf-8'))['selected']
    write_json(args.output / 'plan.json', dict(
        input_hashes=provenance, specialist_models=names,
        specialist_prediction_hashes={o: sha(args.specialists / f'predictions_{o}.npz') for o in ORIGINS},
        recipes=['half', 'probability', 'probability_squared'],
        selection='At least 0.1% pooled improvement and 2/3 winning windows in each percentage metric; maximize minimum improvement.',
        automatic_submission=False, post_selection_development=True,
    ))
    predictions = {}
    for o in ORIGINS:
        with np.load(args.specialists / f'predictions_{o}.npz') as cache:
            selected = {metric: cache[model] for metric, model in names.items()}
        predictions[o] = build_dual(selected, q[o])
    outcome = {}
    eligible = []
    for name in predictions[ORIGINS[0]]:
        row = evaluate(y, {o: p[name] for o, p in predictions.items()}, anchors['learned'])
        row['target_window_wins'] = {metric: sum(bool(v[metric] > 0) for v in row['window_gains_pct'].values())
                                    for metric in TARGETS}
        weakest = min(row['gains_pct'][metric] for metric in TARGETS)
        if weakest >= .1 and min(row['target_window_wins'].values()) >= 2:
            eligible.append((weakest, name))
        outcome[name] = row
    selected = max(eligible)[1] if eligible else None
    if selected:
        p = predictions[1728][selected]
        assert p.shape == (289, 30) and np.isfinite(p).all() and (p > 0).all()
        template.iloc[:, 1:] = p
        path = args.output / 'CELL30_XMTECH_DUAL_PERCENTAGE.csv'
        template.to_csv(path, index=False, float_format='%.10f')
        loaded = pd.read_csv(path)
        assert loaded.timestamp.equals(template.timestamp) and loaded.columns.equals(template.columns)
        np.testing.assert_allclose(loaded.iloc[:, 1:], p, rtol=1e-12, atol=1e-7)
    for o, variants in predictions.items():
        np.savez_compressed(args.output / f'predictions_{o}.npz', **variants)
    write_json(args.output / 'evaluation.json', dict(selected=selected, candidates=outcome,
               automatic_submission=False, post_selection_development=True))
    for name, row in outcome.items():
        print(name, {k: round(float(v), 4) for k, v in row['gains_pct'].items()}, row['target_window_wins'])
    print('Selected:', selected)


if __name__ == '__main__':
    main()
