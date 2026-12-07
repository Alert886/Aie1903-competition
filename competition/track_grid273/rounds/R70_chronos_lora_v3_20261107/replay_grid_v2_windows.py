"""Restore V2's walk-forward historical forecasts for fair Grid273 comparisons."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiment import HORIZON, historical_design, sha, write
import grid273_temporal_expert as temporal
from r70_gpu_study import inputs, corrections, DEV
from r70_guarded_recombination import learned_delta, load_branches, proposal
from r70_joint_guards_gpu import directions, INCUMBENT_SHA
from r70_metric_experts_gpu import design
import r70_peak_safe_gpu as study
from r70_peak_rolling_gpu import DAMPING, ROLLING_POOLED, ROLLING_WINDOW, apply
from verify_grid273_balanced_v2 import metric_heads, quantiles, grid_adapters, temporal_heads


def original_low(truth, parent, p, origin, folder, device):
    path = folder / 'zip.pt'
    audit = json.loads(path.with_suffix('.json').read_text())
    assert sha(path) == audit['checkpoint_sha256']
    boundary = json.loads((folder / 'boundary.json').read_text())
    assert boundary['last_training_label'] < origin
    state = torch.load(path, map_location=device, weights_only=False)
    x = historical_design(truth[:origin], origin, parent)[0]
    x = np.nan_to_num((x.reshape(-1, x.shape[-1]) - state['center']) / state['spread']).clip(-10., 10.)
    x[:, ~state['available']] = 0.
    model = nn.Sequential(nn.Linear(x.shape[1], 96), nn.LayerNorm(96), nn.SiLU(),
                          nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 8)).to(device)
    model.load_state_dict(state['state_dict'])
    batch = torch.as_tensor(x, device=device)
    with torch.inference_mode():
        value = torch.cat([model(part) for part in batch.split(4096)])
    probability = value[:, :6].softmax(1).cpu().numpy().reshape(HORIZON, -1, 6)
    low = torch.expm1(F.softplus(value[:, 6]).clamp(max=23)).cpu().numpy().reshape(p.shape)
    high = (1e6 * F.softplus(value[:, 7])).cpu().numpy().reshape(p.shape)
    return corrections(p, probability, low, high)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    cli = parser.parse_args()
    root = cli.work
    run = root / 'peak_safe_rolling_20261107'
    args = SimpleNamespace(data=root/'input/data', r70_csv=root/'input/r70.csv',
                           r70_evaluation=root/'input/r70_evaluation.json',
                           r70_predictions=root/'rebuilt/predictions', foundation=root/'rebuilt/foundation/fwd',
                           output=run, expanded=True, temporal=True,
                           experts=root/'experts', calibration=root/'learned_calibration')
    device = torch.device('cuda:0')
    truth, _, parent, anchors, _ = inputs(args)
    assert sha(root/'guarded_recombination/grid273_R70_GPU_GUARDED.csv') == INCUMBENT_SHA
    cli.output.mkdir(parents=True)
    selection = json.loads((run/'frozen_selection.json').read_text())
    windows = {625: 236, 861: 289, 1150: 289}
    anchors[625] = np.load(args.r70_predictions/'625/grand_pareto_5m.npy', allow_pickle=False)
    old = {o: proposal(anchors[o], *load_branches(args, o, anchors[o]), ['zip', 10000., 2e6, 1.]) for o in DEV}
    low = original_low(truth, parent, anchors[625], 625, run/'early_incumbent', device)
    high = learned_delta(anchors[625], 625, 'all_flow', run/'625_all_flow.pt')
    old[625] = proposal(anchors[625], {'zip': low}, high, ['zip', 10000., 2e6, 1.])
    rows, cache, manifest = {}, {}, {}
    with (torch.inference_mode(), patch.multiple(study, fit_existing_heads=metric_heads,
                                               fit_quantiles=quantiles, fit_grid_adapters=grid_adapters),
          patch.object(temporal, 'fit_temporal', temporal_heads)):
        for o, n in windows.items():
            designs = {o: design(truth, parent, anchors[o], o, args.foundation)[0]}
            options, _ = study.make_options(truth, anchors, designs, o, old[o], args, device, cache, parent)
            assert tuple(options) == tuple(selection['options'])
            matrix = directions(anchors[o], old[o], options)
            if o == 625:
                forecast = old[o]
                audit = {'early_fallback': True}
            else:
                prior = list(rows)[-2:]
                assert max(i+windows[i] for i in prior) <= o
                weights, solver = study.optimization([rows[i] for i in prior], ROLLING_POOLED, ROLLING_WINDOW)
                weights = DAMPING*weights if solver['minimum_constraint'] >= -1e-8 else np.array(selection['fixed_weights'])
                if selection['chosen'] != 'rolling':
                    weights = np.array(selection['fixed_weights'])
                forecast = apply(old[o], matrix, weights)
                audit = dict(prior=prior, solver=solver, weights=weights.tolist())
            path = cli.output/f'prediction_{o}.npy'
            np.save(path, forecast)
            manifest[str(o)] = dict(prediction_sha256=sha(path), audit=audit, scoring_rows=n)
            rows[o] = (truth[o:o+n].ravel(), old[o][:n].ravel(), matrix[:n*anchors[o].shape[1]])
    for o in (1439, 1728):
        path = cli.output/f'prediction_{o}.npy'
        np.save(path, np.load(run/f'prediction_{o}.npy', allow_pickle=False))
        assert sha(path) == sha(run/f'prediction_{o}.npy')
        manifest[str(o)] = dict(prediction_sha256=sha(path), scoring_rows=289)
    write(cli.output/'manifest.json', manifest)
    print('Restored V2 walk-forward forecasts at 625,861,1150,1439,1728.')


if __name__ == '__main__':
    main()
