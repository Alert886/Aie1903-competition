"""Freeze one candidate under an equal-weight overall metric, then score one locked window."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import calibrate_distribution as distribution
import protected_action as protected
from evaluate_frozen import recipes as neural_recipes, score, TARGET_MEAN_GAIN
from train_daily_network import DEVELOPMENT, HORIZON, LOCKED, sha, write


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--r65-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    args.output.mkdir(parents=True, exist_ok=False)
    sources = {
        'aligned': 'aligned_dev_v1',
        'graph': 'graph_dev_v1',
        'distribution': 'distribution_dev_v1',
        'protected': 'protected_dev_v1',
    }
    policy = dict(metric='Mean of the five relative error reductions with equal weights',
                  minimum_mean_gain_pct=TARGET_MEAN_GAIN, dev_positive_each_window=True,
                  single_metric_regressions_reported=True, previous_guard_pct=.25,
                  change='Per the single-file overall objective, individual regressions are disclosed rather than disqualifying. This policy is frozen before opening the locked window.',
                  development=DEVELOPMENT, locked=LOCKED, earlier_uncorrected_auxiliary_run_excluded=True,
                  prior_history_exposure=True, official_submission=False)
    write(args.output / 'policy.json', policy)
    p, q = distribution.load_forecasts(args.bundle)
    r65 = {}
    for o in distribution.ORIGINS:
        with np.load(args.r65_run / f'predictions_{o}.npz') as cache:
            r65[o] = cache['reference']
    past = pd.read_csv(args.bundle / 'cell_30_train.csv', nrows=LOCKED).iloc[:, 1:].to_numpy(float)

    def predict(method, origin, labels):
        if method == 'distribution':
            return distribution.candidates(labels, p, q, origin)
        if method == 'protected':
            return protected.forecast(labels, p, q, r65, origin)
        folder = root / f'{method}_train_v1'
        plan = read(folder / 'plan.json')
        assert plan['auxiliary_alignment']['distinct_auxiliary_cells'] == 187
        assert plan['auxiliary_alignment']['timestamp_offset_minutes'] == 50
        _, predictions = neural_recipes(folder, args.bundle, origin, plan['seeds'])
        return predictions, dict(model_plan_sha256=sha(folder / 'plan.json'))

    candidates = []
    for method, folder in sources.items():
        archive = read(root / folder / 'frozen_selection.json')
        shortlist = [(name, row) for name, row in archive['development'].items()
                     if row['average_gain_pct'] >= TARGET_MEAN_GAIN]
        if not shortlist:
            continue
        predictions = {o: predict(method, o, past)[0] for o in DEVELOPMENT}
        for name, row in shortlist:
            windows = {o: score(past[o:o + HORIZON], predictions[o][name], p[o]) for o in DEVELOPMENT}
            joined = score(np.concatenate([past[o:o+HORIZON] for o in DEVELOPMENT]),
                           np.concatenate([predictions[o][name] for o in DEVELOPMENT]),
                           np.concatenate([p[o] for o in DEVELOPMENT]))
            np.testing.assert_allclose(joined['average_gain_pct'], row['average_gain_pct'], atol=1e-10)
            if min(v['average_gain_pct'] for v in windows.values()) > 0:
                candidates.append(dict(method=method, recipe=name, pooled=joined, windows=windows,
                                       development_sha256=sha(root / folder / 'frozen_selection.json')))
    candidates.sort(key=lambda x: x['pooled']['average_gain_pct'], reverse=True)
    selected = candidates[0] if candidates else None
    decision = args.output / 'frozen_selection.json'
    write(decision, dict(selected=selected, eligible=candidates, locked_scores_seen=False))
    if selected is None:
        write(args.output / 'result.json', dict(selected=None, locked_evaluated=False))
        print('No development candidate met the overall requirement.')
        return
    print('Frozen:', selected['method'], selected['recipe'], selected['pooled']['average_gain_pct'], flush=True)
    method, recipe = selected['method'], selected['recipe']
    locked_forecasts, locked_parameters = predict(method, LOCKED, past)
    locked_prediction = locked_forecasts[recipe]
    full = pd.read_csv(args.bundle / 'cell_30_train.csv').iloc[:, 1:].to_numpy(float)
    actual = full[LOCKED:LOCKED + HORIZON]
    locked = score(actual, locked_prediction, p[LOCKED])
    against_r65 = score(actual, locked_prediction, r65[LOCKED])
    accepted = locked['average_gain_pct'] >= TARGET_MEAN_GAIN
    result = dict(selected=selected, locked=locked, locked_vs_r65=against_r65, accepted_overall=accepted,
                  locked_evaluated=True, frozen_selection_sha256=sha(decision), official_submission=False)
    write(args.output / 'locked_parameters.json', locked_parameters)
    if accepted:
        predictions, final_parameters = predict(method, 1728, full)
        p_final = predictions[recipe]
        assert p_final.shape == (289, 30) and np.isfinite(p_final).all() and (p_final > 0).all()
        table = pd.read_csv(args.bundle / 'cell_30_test.csv')
        assert table.shape == (HORIZON, 31)
        table.iloc[:, 1:] = p_final
        path = args.output / 'CELL30_FROZEN_OVERALL_RESEARCH.csv'
        table.to_csv(path, index=False, float_format='%.10f')
        saved = pd.read_csv(path)
        assert saved.columns.equals(table.columns) and saved.timestamp.equals(table.timestamp)
        np.testing.assert_allclose(saved.iloc[:, 1:], p_final, atol=1e-7, rtol=1e-12)
        write(args.output / 'formal_parameters.json', final_parameters)
        np.save(args.output / 'locked_prediction.npy', locked_prediction)
        result['csv_sha256'] = sha(path)
    write(args.output / 'result.json', result)
    print(json.dumps(dict(locked=locked, locked_vs_r65=against_r65, accepted=accepted)), flush=True)


if __name__ == '__main__':
    main()
