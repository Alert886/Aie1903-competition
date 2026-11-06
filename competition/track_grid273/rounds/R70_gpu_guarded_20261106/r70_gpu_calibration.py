"""Fit bounded flow and clock corrections to mature R70 forecast errors on CUDA."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment import HORIZON, sha, write
from r70_gpu_study import DEV, FINAL, HOLDOUT, evaluate, inputs, targets


RECIPES = {
    'low_flow': (False, False, (2., 2., 1., 1., 1.)),
    'all_flow': (True, False, (2., 2., 1., 1., 1.)),
    'flow_clock': (True, True, (2., 2., 1., 1., 1.)),
    'flow_clock_relative': (True, True, (1., 1., 2., 1., 1.)),
}
ORIGINS = (336, 625, *DEV, HOLDOUT)


def features(pred, origin, all_flow, clock):
    center = np.log10([1, 10, 100, 1000, 1e4, 1e5, 1e6, 1e7])
    flow = np.log10(pred.clip(min=1.)).ravel()
    matrix = np.exp(-.5 * ((flow[:, None] - center) / .63) ** 2)
    matrix /= matrix.sum(axis=1, keepdims=True)
    if clock:
        phase = (origin + np.arange(len(pred))) * (2. * np.pi / 288)
        cos = np.broadcast_to(np.cos(phase)[:, None], pred.shape).ravel()
        sin = np.broadcast_to(np.sin(phase)[:, None], pred.shape).ravel()
        matrix = np.concatenate([matrix, matrix * cos[:, None], matrix * sin[:, None]], axis=1)
    cap = .08 + .62 / (1. + (pred / 6000.) ** 2)
    if not all_flow:
        cap *= np.clip(1. - pred / 15000., 0., 1.)
    return matrix.astype(np.float32), cap.ravel().astype(np.float32)


def fit(truth, anchors, origin, recipe, output, device):
    all_flow, clock, risk_weight = RECIPES[recipe]
    mature = []
    for earlier in reversed(ORIGINS):
        end = mature[-1] if mature else origin
        if earlier + HORIZON <= end:
            mature.append(earlier)
    mature.reverse()
    assert mature and mature[-1] + HORIZON <= origin

    def cuda(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    designs, caps = zip(*(features(anchors[o], o, all_flow, clock) for o in mature))
    x, cap = cuda(np.concatenate(designs)), cuda(np.concatenate(caps))
    p = cuda(np.concatenate([anchors[o].ravel() for o in mature]))
    y = cuda(targets(truth, mature).ravel())
    weights = cuda(risk_weight)
    masks = [y > 0, y >= 1e4, y >= 1e5]
    masked_weights = [mask.to(y.dtype) / y.clamp_min(1.) / mask.float().mean()
                      for mask in masks]

    def metrics(estimate):
        e = (estimate - y).abs()
        return torch.stack([e.mean(), e.square().mean().sqrt(),
                            *((e * w).mean() for w in masked_weights)])

    baseline = metrics(p).detach()
    coefficients = torch.nn.Parameter(torch.zeros(x.shape[1], device=device))
    optimizer = torch.optim.Adam([coefficients], lr=.035)
    losses = []
    for step in range(160):
        optimizer.zero_grad(set_to_none=True)
        estimate = (p * (1. + cap * torch.tanh(x @ coefficients))).clamp_min(1.)
        risk = ((metrics(estimate) / baseline) * weights).sum() / weights.sum()
        loss = risk + .004 * coefficients.square().mean()
        loss.backward()
        optimizer.step()
        if step in (0, 39, 79, 119, 159):
            losses.append(float(loss.detach()))
    delta = float(coefficients.detach().norm())
    assert coefficients.is_cuda and delta > 0 and np.isfinite(losses).all()
    matrix, allowed = features(anchors[origin], origin, all_flow, clock)
    learned = coefficients.detach().cpu().numpy()
    correction = allowed * np.tanh(matrix @ learned)
    forecast = np.maximum(anchors[origin] * (1. + correction.reshape(anchors[origin].shape)), 1.)
    checkpoint = output / f'{origin}_{recipe}.pt'
    torch.save({'coefficients': coefficients.detach(), 'prior_origins': mature}, checkpoint)
    write(checkpoint.with_suffix('.json'), dict(gpu=torch.cuda.get_device_name(device),
          torch=torch.__version__, cuda=torch.version.cuda, epochs=160, losses=losses,
          max_label=mature[-1] + HORIZON - 1, parameter_delta_l2=delta,
          checkpoint_sha256=sha(checkpoint)))
    return forecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('data', 'r70-csv', 'r70-predictions', 'r70-evaluation', 'output'):
        parser.add_argument(f'--{arg}', type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or 'RTX 5090' not in torch.cuda.get_device_name(0):
        parser.exit(2, 'This study requires the provided RTX 5090 CUDA environment.\n')
    device = torch.device('cuda:0')
    truth, _, _, anchors, cache_hashes = inputs(args)
    for origin in ORIGINS[:2]:
        path = args.r70_predictions / str(origin) / 'grand_pareto_5m.npy'
        anchors[origin] = np.load(path, allow_pickle=False)
        assert anchors[origin].shape == anchors[FINAL].shape
        assert np.isfinite(anchors[origin]).all() and (anchors[origin] >= 1).all()
        cache_hashes[origin] = sha(path)
    args.output.mkdir(parents=True)
    write(args.output / 'plan.json', dict(recipes=RECIPES, dev=DEV, holdout=HOLDOUT,
          cache_sha256=cache_hashes, source_sha256=sha(Path(__file__))))
    baseline = np.concatenate([anchors[o] for o in DEV])
    scores = {}
    for recipe in RECIPES:
        predictions = {o: fit(truth, anchors, o, recipe, args.output, device) for o in DEV}
        result = evaluate(targets(truth, DEV), np.concatenate(list(predictions.values())), baseline)
        result['positive_each_dev_window'] = all(
            evaluate(truth[o:o + HORIZON], predictions[o], anchors[o])['mean_gain_pct'] > 0 for o in DEV)
        scores[recipe] = result
        print(recipe, result['mean_gain_pct'], result['gains_pct'], flush=True)
    eligible = [name for name, result in scores.items()
                if result['eligible'] and result['positive_each_dev_window']]
    selected = max(eligible, key=lambda name: scores[name]['mean_gain_pct'], default=None)
    write(args.output / 'frozen_selection.json', dict(selected=selected, dev=scores))
    if selected is not None:
        forecast = fit(truth, anchors, HOLDOUT, selected, args.output, device)
        locked = evaluate(truth[HOLDOUT:HOLDOUT + HORIZON], forecast, anchors[HOLDOUT])
        write(args.output / 'holdout.json', locked)
        if locked['eligible']:
            forecast = fit(truth, anchors, FINAL, selected, args.output, device)
            np.save(args.output / 'qualified_formal_prediction.npy', forecast)


if __name__ == '__main__':
    main()
