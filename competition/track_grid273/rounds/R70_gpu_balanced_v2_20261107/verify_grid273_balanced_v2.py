"""Replay the selected Grid273 submission directly from its saved CUDA checkpoints."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from experiment import HORIZON, sha, write
import grid273_temporal_expert as temporal
from r70_gpu_study import FINAL, HOLDOUT, evaluate, inputs
from r70_joint_guards_gpu import INCUMBENT_SHA, directions
from r70_metric_experts_gpu import cap, design
import r70_peak_safe_gpu as study
from r70_peak_rolling_gpu import apply


def checkpoint(folder, origin, label, device):
    path = folder / f'{origin}_{label}.pt'
    audit = json.loads(path.with_suffix('.json').read_text())
    assert sha(path) == audit['checkpoint_sha256']
    assert 'RTX 5090' in audit['gpu'] and audit['last_training_label'] < origin
    return torch.load(path, map_location=device, weights_only=True)


def predictor(design, saved, model, device):
    x = study.torch_array(design, device).flatten(0, 1)
    model.load_state_dict(saved['state_dict'])
    return model(((x - saved['center']) / saved['scale']).clamp(-8., 8.))


def metric_heads(truth, anchors, designs, o, out, device):
    saved = checkpoint(out, o, 'metric_heads', device)
    x, p = designs[o], anchors[o]
    model = nn.Sequential(nn.Linear(x.shape[-1], 32), nn.SiLU(), nn.Linear(32, 5)).to(device)
    action = predictor(x, saved, model, device).tanh().cpu().numpy().reshape(*p.shape, 5)
    return np.maximum(p[..., None] * (1. + cap(p)[..., None] * action), 1.)


def quantiles(truth, anchors, designs, o, out, device):
    saved = checkpoint(out, o, 'quantiles', device)
    x, p = designs[o], anchors[o]
    model = nn.Sequential(nn.Linear(x.shape[-1], 40), nn.SiLU(), nn.Linear(40, 11)).to(device)
    raw = predictor(x, saved, model, device)
    q = raw[:, :5].sort(-1).values.clamp(-10., 8.).cpu().numpy().reshape(*p.shape, 5)
    return np.expm1(np.log1p(p)[..., None] + q), raw[:, 5:].softmax(-1).cpu().numpy().reshape(*p.shape, 6)


def grid_adapters(truth, anchors, designs, o, out, device):
    saved = checkpoint(out, o, 'grid_adapters', device)
    x, p = designs[o], anchors[o]
    model = study.GridAdapters(x.shape[-1], p.shape[1]).to(device)
    model.load_state_dict(saved['state_dict'])
    xf = study.torch_array(x, device).flatten(0, 1)
    grid = torch.arange(len(xf), device=device) % p.shape[1]
    action = model(((xf - saved['center']) / saved['scale']).clamp(-8., 8.), grid)
    upper = np.clip((p - 8000.) / 12000., 0., 1.)
    lower = np.clip((12000. - p) / 6000., 0., 1.)
    limit = np.stack([.18 * upper, .18 * upper, .96 * lower], -1)
    return np.maximum(p[..., None] * (1. + limit * action.cpu().numpy().reshape(*p.shape, 3)), 1.)


def temporal_heads(truth, parent, o, out, device, cache):
    saved = checkpoint(out, o, 'temporal', device)
    future, seasonal = temporal.inputs(truth, parent, o, cache)
    data = torch.as_tensor(future.transpose(1, 2, 0), device=device)
    model = temporal.TemporalModel(data.shape[1]).to(device)
    model.load_state_dict(saved['state_dict'])
    action = model(((data-saved['center'])/saved['scale']).clamp(-8., 8.)).cpu().numpy().transpose(2, 0, 1)
    return np.maximum(seasonal[..., None] * np.exp(2.8*action), 1.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    cli = parser.parse_args()
    root, run = cli.work, cli.run
    args = SimpleNamespace(data=root/'input/data', r70_csv=root/'input/r70.csv',
                           r70_evaluation=root/'input/r70_evaluation.json',
                           r70_predictions=root/'rebuilt/predictions',
                           foundation=root/'rebuilt/foundation/fwd',
                           output=run, expanded=True, temporal=True)
    device = torch.device('cuda:0')
    assert 'RTX 5090' in torch.cuda.get_device_name(device)
    truth, template, parent, anchors, _ = inputs(args)
    old_csv = root/'guarded_recombination/grid273_R70_GPU_GUARDED.csv'
    assert sha(old_csv) == INCUMBENT_SHA
    selected = json.loads((run/'frozen_selection.json').read_text())
    audit = {}
    cache = {}
    with (torch.inference_mode(), patch.multiple(study, fit_existing_heads=metric_heads,
                                               fit_quantiles=quantiles, fit_grid_adapters=grid_adapters),
          patch.object(temporal, 'fit_temporal', temporal_heads)):
        for o in (HOLDOUT, FINAL):
            p = anchors[o]
            designs = {o: design(truth, parent, p, o, args.foundation)[0]}
            base = np.load(root/'guarded_recombination'/str(o)/'prediction.npy', allow_pickle=False)
            options, provenance = study.make_options(truth, anchors, designs, o, base, args, device, cache, parent)
            assert tuple(options) == tuple(selected['options'])
            assert provenance == json.loads((run/f'{o}_foundation.json').read_text())
            weights = np.array(json.loads((run/f'{o}_fusion.json').read_text())['weights'])
            restored = apply(base, directions(p, base, options), weights)
            saved = np.load(run/f'prediction_{o}.npy', allow_pickle=False)
            np.testing.assert_array_equal(restored, saved)
            high = p >= study.PEAK_LIMIT
            np.testing.assert_array_equal(restored[high], base[high])
            audit[str(o)] = dict(prediction_sha256=sha(run/f'prediction_{o}.npy'),
                                 preserved_high=int(high.sum()), changed=int(np.count_nonzero(restored != base)))
            if o == HOLDOUT:
                score = evaluate(truth[o:o+HORIZON], restored, base)
                expected = json.loads((run/'retrospective.json').read_text())['score']
                np.testing.assert_allclose(list(score['metrics'].values()), list(expected['metrics'].values()),
                                           rtol=1e-13)
                audit['retrospective'] = score
            else:
                csv = run/'grid273_R70_GPU_BALANCED_V2.csv'
                parsed = pd.read_csv(csv)
                assert parsed.shape == (289, 274) and parsed.columns.equals(template.columns)
                assert parsed.timestamp.equals(template.timestamp)
                np.testing.assert_allclose(parsed.iloc[:, 1:], restored, rtol=1e-14, atol=1e-8)
                old = pd.read_csv(old_csv).iloc[:, 1:].to_numpy()
                np.testing.assert_array_equal(parsed.iloc[:, 1:].to_numpy()[high], old[high])
                audit['csv_sha256'] = sha(csv)
    write(run/'verification.json', audit)
    print('Verified exact RTX 5090 checkpoint replay and submission format.')


if __name__ == '__main__':
    main()
