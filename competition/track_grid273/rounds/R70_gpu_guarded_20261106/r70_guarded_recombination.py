"""Combine GPU-trained low and high corrections with nonoverlapping flow gates."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from experiment import HORIZON, sha, write
from r70_gpu_calibration import RECIPES, features, fit
from r70_gpu_study import DEV, FINAL, HOLDOUT, corrections, evaluate, inputs, targets, train_origin


LOW_GATES = (1000., 3000., 10000., 50000.)
HIGH_GATES = (2e5, 5e5, 1e6, 2e6)
STRENGTHS = (.25, .5, 1.)


def learned_delta(anchor, origin, name, checkpoint):
    all_flow, clock, _ = RECIPES[name]
    x, limit = features(anchor, origin, all_flow, clock)
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    assert max(saved['prior_origins']) + HORIZON <= origin
    ratio = limit * np.tanh(x @ saved['coefficients'].numpy())
    return np.maximum(anchor * (1. + ratio.reshape(anchor.shape)), 1.) - anchor


def load_branches(args, origin, anchor):
    low = {}
    for mode in ('history', 'zip'):
        with np.load(args.experts / str(origin) / f'{mode}.npz', allow_pickle=False) as expert:
            low[mode], _ = corrections(anchor, expert['probability'], expert['low'], expert['high'])
    low['low_flow'] = learned_delta(anchor, origin, 'low_flow', args.calibration / f'{origin}_low_flow.pt')
    high = learned_delta(anchor, origin, 'all_flow', args.calibration / f'{origin}_all_flow.pt')
    return low, high


def proposal(anchor, low, high, recipe):
    name, cap, threshold, strength = recipe
    gate_low = np.clip((cap - anchor) / (.5 * cap), 0., 1.)
    gate_high = np.clip((anchor - threshold) / threshold, 0., 1.)
    return np.maximum(anchor + gate_low * low[name] + strength * gate_high * high, 1.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'r70-csv', 'r70-predictions', 'r70-evaluation', 'experts', 'calibration', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or 'RTX 5090' not in torch.cuda.get_device_name(0):
        parser.exit(2, 'This study requires the provided RTX 5090 CUDA environment.\n')
    device = torch.device('cuda:0')
    truth, template, parent, anchors, hashes = inputs(args)
    for origin in (336, 625):
        cache = args.r70_predictions / str(origin) / 'grand_pareto_5m.npy'
        anchors[origin] = np.load(cache, allow_pickle=False)
        hashes[origin] = sha(cache)
    args.output.mkdir(parents=True)
    plan = dict(variants=['history', 'zip', 'low_flow'], low_caps=LOW_GATES,
                high_starts=HIGH_GATES, high_strength=STRENGTHS, development=DEV,
                holdout=HOLDOUT, source_sha256=sha(Path(__file__)), cache_hashes=hashes)
    write(args.output / 'plan.json', plan)
    branches = {o: load_branches(args, o, anchors[o]) for o in DEV}
    baseline = np.concatenate([anchors[o] for o in DEV])
    rows = []
    for recipe in itertools.product(plan['variants'], LOW_GATES, HIGH_GATES, STRENGTHS):
        forecasts = {o: proposal(anchors[o], *branches[o], recipe) for o in DEV}
        scores = evaluate(targets(truth, DEV), np.concatenate(list(forecasts.values())), baseline)
        per_window = [evaluate(truth[o:o + HORIZON], forecasts[o], anchors[o]) for o in DEV]
        scores['positive_each_window'] = all(row['mean_gain_pct'] > 0. for row in per_window)
        scores['worst_window_gain_pct'] = min(row['mean_gain_pct'] for row in per_window)
        scores['recipe'] = recipe
        rows.append(scores)
    # Require the primary guardrail on pooled development scores and positive gain in each window.
    eligible = [row for row in rows if row['eligible'] and row['positive_each_window']]
    strict = [row for row in eligible if min(row['gains_pct'].values()) >= 0.]
    chosen = max(strict or eligible, key=lambda row: row['worst_window_gain_pct'], default=None)
    write(args.output / 'frozen_selection.json', dict(chosen=chosen, dev=rows))
    if chosen is None:
        return
    recipe = chosen['recipe']
    name = recipe[0]
    for origin in (HOLDOUT, FINAL):
        folder = args.output / str(origin)
        folder.mkdir()
        anchor = anchors[origin]
        if name == 'low_flow':
            low = fit(truth, anchors, origin, 'low_flow', folder, device) - anchor
        else:
            if origin == HOLDOUT:
                path = args.experts / str(origin) / f'{name}.npz'
                with np.load(path, allow_pickle=False) as expert:
                    output = tuple(expert[k] for k in ('probability', 'low', 'high'))
            else:
                output = train_origin(truth, parent, origin, folder / 'expert', device, (name,))[name]
            low, _ = corrections(anchor, *output)
        high = fit(truth, anchors, origin, 'all_flow', folder, device) - anchor
        forecast = proposal(anchor, {name: low}, high, recipe)
        np.save(folder / 'prediction.npy', forecast)
        if origin == HOLDOUT:
            result = evaluate(truth[origin:origin + HORIZON], forecast, anchor)
            write(args.output / 'holdout.json', result)
            if not result['eligible']:
                return
        else:
            template[template.columns[1:]] = forecast
            template.to_csv(args.output / 'grid273_R70_GPU_GUARDED.csv', index=False, float_format='%.10f')


if __name__ == '__main__':
    main()
