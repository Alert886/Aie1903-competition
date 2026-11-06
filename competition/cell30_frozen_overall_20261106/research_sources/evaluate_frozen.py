"""Select on early days, then score a single frozen forecast on the locked day."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_daily_network import DEVELOPMENT, HORIZON, LEVELS, LOCKED, ORIGINS, sha, write


METRICS = ('MAE', 'RMSE', 'MAPE', 'MAPE_ge_300000', 'MAPE_ge_1000000')
TARGET_MEAN_GAIN = .5
MAX_SINGLE_REGRESSION = .25


def metrics(y, p):
    e = abs(y - p)
    masks = (y > 0, y >= 300000, y >= 1000000)
    return np.array([e.mean(), np.sqrt(np.mean(e**2)),
                     *[100 * np.mean(e[m] / y[m]) for m in masks]])


def averaged_output(train, o, mode, seeds):
    pieces = []
    for seed in seeds:
        folder = train / str(o)
        path = folder / f'{mode}_s{seed}.npy'
        audit = json.loads((folder / f'{mode}_s{seed}.json').read_text(encoding='utf-8'))
        assert audit['forecast_sha256'] == sha(path)
        assert audit['model_sha256'] == sha(folder / f'{mode}_s{seed}.pt')
        pieces.append(np.load(path))
    return np.mean(pieces, axis=0)


def recipes(train, bundle, origin, seeds):
    p = np.load(bundle / f'origins/{origin}/expected_prediction.npy')
    local = averaged_output(train, origin, 'cell_only', seeds)
    pooled = averaged_output(train, origin, 'pooled', seeds)
    result = {}
    for kind, pos in [('risk', -2), ('median', 5), ('mean', -1)]:
        for name, value in [('cell_only', local[pos]), ('pooled', pooled[pos])]:
            result[f'{name}_{kind}_direct'] = np.maximum(value, 1)
            for strength in (.15, .35):
                result[f'{name}_{kind}_blend_{strength}'] = p + strength * np.clip(value - p, -.30 * p, .30 * p)
        change = np.clip(pooled[pos] - local[pos], -.25 * p, .25 * p)
        for strength in (.2, .45):
            result[f'{kind}_transfer_innovation_{strength}'] = p + strength * change
    return p, result


def score(truth, prediction, reference):
    value = metrics(truth, prediction)
    baseline = metrics(truth, reference)
    gains = (1 - value / baseline) * 100
    eligible = gains.mean() >= TARGET_MEAN_GAIN and gains.min() >= -MAX_SINGLE_REGRESSION
    return dict(metrics=dict(zip(METRICS, value)), reference=dict(zip(METRICS, baseline)),
                gains_pct=dict(zip(METRICS, gains)), average_gain_pct=float(gains.mean()),
                qualified=bool(eligible))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plan = json.loads((args.train / 'plan.json').read_text(encoding='utf-8'))
    assert plan['origins'] == list(ORIGINS)
    assert plan['inputs']['cell30'] == sha(args.bundle / 'cell_30_train.csv')
    assert (args.train / 'complete.json').is_file()
    write(args.output / 'selection_plan.json', dict(development=DEVELOPMENT, locked=LOCKED,
        minimum_equal_weight_mean_gain_pct=TARGET_MEAN_GAIN, maximum_single_regression_pct=MAX_SINGLE_REGRESSION,
        rule='Freeze exactly one recipe from development before opening locked labels; same threshold on locked day.',
        reference='Published Cell30 balanced eight-expert forecast', evaluator_sha256=sha(Path(__file__)),
        prior_history_exposure=True, official_submission=False))
    # Reading only development rows keeps the locked scores unavailable to selection.
    past = pd.read_csv(args.bundle / 'cell_30_train.csv', nrows=LOCKED).iloc[:, 1:].to_numpy(float)
    blocks = {o: recipes(args.train, args.bundle, o, plan['seeds']) for o in DEVELOPMENT}
    truth = np.concatenate([past[o:o + HORIZON] for o in DEVELOPMENT])
    p = np.concatenate([blocks[o][0] for o in DEVELOPMENT])
    names = blocks[DEVELOPMENT[0]][1]
    rows = {name: score(truth, np.concatenate([blocks[o][1][name] for o in DEVELOPMENT]), p) for name in names}
    ranked = sorted(rows, key=lambda name: rows[name]['average_gain_pct'], reverse=True)
    selected = next((name for name in ranked if rows[name]['qualified']), None)
    write(args.output / 'frozen_selection.json', dict(selected=selected, rankings=ranked,
          development=rows, locked_labels_read=False))
    for name in ranked[:8]:
        row = rows[name]
        print(name, round(row['average_gain_pct'], 4), [round(v, 4) for v in row['gains_pct'].values()],
              row['qualified'], flush=True)
    result = dict(selected=selected, locked_evaluated=False, official_submission=False)
    if selected and not args.development_only:
        frozen_sha = sha(args.output / 'frozen_selection.json')
        reference, candidates = recipes(args.train, args.bundle, LOCKED, plan['seeds'])
        full = pd.read_csv(args.bundle / 'cell_30_train.csv').iloc[:, 1:].to_numpy(float)
        locked = score(full[LOCKED:LOCKED + HORIZON], candidates[selected], reference)
        result.update(locked_evaluated=True, locked=locked, frozen_selection_sha256=frozen_sha)
        if locked['qualified']:
            _, final = recipes(args.train, args.bundle, 1728, plan['seeds'])
            template = pd.read_csv(args.bundle / 'cell_30_test.csv')
            assert template.shape == (HORIZON, 31) and np.isfinite(final[selected]).all()
            template.iloc[:, 1:] = final[selected]
            path = args.output / 'CELL30_DAILY_TRANSFER_BALANCED.csv'
            template.to_csv(path, index=False, float_format='%.10f')
            loaded = pd.read_csv(path)
            assert loaded.timestamp.equals(template.timestamp) and loaded.columns.equals(template.columns)
            np.testing.assert_allclose(loaded.iloc[:, 1:], final[selected], atol=1e-7, rtol=1e-12)
            result['candidate_sha256'] = sha(path)
    write(args.output / 'result.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
