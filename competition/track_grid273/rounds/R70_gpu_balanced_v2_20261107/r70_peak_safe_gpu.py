"""Train and evaluate peak-safe Grid273 corrections on nonoverlapping rolling windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
from torch import nn
from torch.nn import functional as F

from experiment import HORIZON, NAMES, metrics, sha, write
from r70_foundation_guards import foundation_options
from r70_gpu_calibration import fit as fit_incumbent_peak
from r70_gpu_study import DEV, FINAL, HOLDOUT, corrections, evaluate, inputs, train_origin
from r70_guarded_recombination import load_branches, proposal
from r70_joint_guards_gpu import INCUMBENT_SHA, MIN_GAIN, ORIGINS, directions, historical_slices
from r70_metric_experts_gpu import design, fit as fit_existing_heads


PEAK_LIMIT = 1e6
EPS_PCT = 1e-8
WINDOWS = {625: DEV[0] - 625, DEV[0]: HORIZON, DEV[1]: HORIZON}
QUANTILES = (.15, .35, .5, .7, .9)
MEAN_STUDY_MIN_GAIN = .5


def torch_array(array, device):
    return torch.as_tensor(array, dtype=torch.float32, device=device)


def fit_quantiles(truth, anchors, designs, origin, output, device):
    slices = list(historical_slices(origin))
    assert slices and all(o + sl.stop <= origin for o, sl in slices)
    x = torch_array(np.concatenate([designs[o][sl] for o, sl in slices]), device).flatten(0, 1)
    p = torch_array(np.concatenate([anchors[o][sl] for o, sl in slices]), device).flatten()
    y = torch_array(np.concatenate([truth[o + sl.start:o + sl.stop] for o, sl in slices]), device).flatten()
    center, scale = x.mean(0), x.std(0).clamp_min(.05)
    x = ((x - center) / scale).clamp(-8., 8.)
    target = (torch.log1p(y) - torch.log1p(p)).clamp(-10., 8.)
    classes = torch.bucketize(y, y.new_tensor([1., 10., 1e3, 1e4, 1e5]), right=True)
    weights = 1. + .75 * (y >= 1e5) + .75 * ((y > 0) & (y < 100))
    tau = y.new_tensor(QUANTILES)
    torch.manual_seed(273)
    model = nn.Sequential(nn.Linear(x.shape[1], 40), nn.SiLU(), nn.Linear(40, 11)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.015)
    initial = torch.cat([v.detach().flatten() for v in model.parameters()]).clone()
    losses = []
    for step in range(240):
        chosen = torch.randint(len(y), (16384,), device=device)
        values = model(x[chosen])
        residual = target[chosen, None] - values[:, :5]
        pinball = torch.maximum(tau * residual, (tau - 1.) * residual).mean(1)
        hazard = F.cross_entropy(values[:, 5:], classes[chosen], reduction='none')
        loss = (weights[chosen] * (pinball + .45 * hazard)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (0, 239):
            losses.append(float(loss.detach()))
    moved = float((torch.cat([v.detach().flatten() for v in model.parameters()]) - initial).norm())
    assert moved > 0. and np.isfinite(losses).all()
    checkpoint = output / f'{origin}_quantiles.pt'
    torch.save(dict(state_dict=model.state_dict(), center=center, scale=scale), checkpoint)
    write(checkpoint.with_suffix('.json'), dict(gpu=torch.cuda.get_device_name(device), steps=240,
          parameter_delta_l2=moved, loss=losses, checkpoint_sha256=sha(checkpoint),
          last_training_label=max(o + sl.stop - 1 for o, sl in slices)))
    x_future = torch_array(designs[origin], device).flatten(0, 1)
    with torch.inference_mode():
        value = model(((x_future - center) / scale).clamp(-8., 8.))
        q = value[:, :5].sort(-1).values.clamp(-10., 8.).cpu().numpy()
        probabilities = value[:, 5:].softmax(-1).cpu().numpy()
    p = anchors[origin]
    return (np.expm1(np.log1p(p)[..., None] + q.reshape(*p.shape, 5)),
            probabilities.reshape(*p.shape, 6))


class GridAdapters(nn.Module):
    def __init__(self, features, grids):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(features, 32), nn.SiLU(), nn.Linear(32, 3))
        self.grid_bias = nn.Embedding(grids, 3)
        nn.init.zeros_(self.grid_bias.weight)

    def forward(self, x, grid):
        return (self.shared(x) + self.grid_bias(grid)).tanh()


def fit_grid_adapters(truth, anchors, designs, origin, output, device):
    slices = list(historical_slices(origin))
    assert slices and all(o + sl.stop <= origin for o, sl in slices)
    x = torch_array(np.concatenate([designs[o][sl] for o, sl in slices]), device).flatten(0, 1)
    p = torch_array(np.concatenate([anchors[o][sl] for o, sl in slices]), device).flatten()
    y = torch_array(np.concatenate([truth[o + sl.start:o + sl.stop] for o, sl in slices]), device).flatten()
    grids = anchors[origin].shape[1]
    grid = torch.arange(len(y), device=device) % grids
    center, scale = x.mean(0), x.std(0).clamp_min(.05)
    x = ((x - center) / scale).clamp(-8., 8.)
    permitted = ((PEAK_LIMIT - p) / 150000.).clamp(0., 1.)
    low_gate = ((12000. - p) / 6000.).clamp(0., 1.)
    upper_gate = ((p - 8000.) / 12000.).clamp(0., 1.)
    limit = torch.stack([.18 * permitted * upper_gate, .18 * permitted * upper_gate, .96 * low_gate], 1)
    masks = (y > 0., y >= 1e4, y >= 1e5)
    weights = [m / y.clamp_min(1.) / m.float().mean() for m in masks]
    focus = y.new_tensor([[7., 10., .1, 2., 2.],
                          [3., 3., .1, 7., 7.],
                          [.5, .5, 11., 2., 1.]]).T

    def risks(prediction):
        error = (prediction - y[:, None]).abs()
        return torch.stack([error.mean(0), error.square().mean(0).sqrt(),
                            *((error * w[:, None]).mean(0) for w in weights)])

    base = risks(p[:, None])
    torch.manual_seed(1273)
    model = GridAdapters(x.shape[1], grids).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.02)
    initial = torch.cat([v.detach().flatten() for v in model.parameters()]).clone()
    losses = []
    for step in range(180):
        action = model(x, grid)
        ratio = risks((p[:, None] * (1. + limit * action)).clamp_min(1.)) / base
        loss = ((ratio * focus).sum(0) / focus.sum(0)).mean()
        loss = loss + .06 * model.grid_bias.weight.square().mean() + .01 * action.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (0, 179):
            losses.append(float(loss.detach()))
    moved = float((torch.cat([v.detach().flatten() for v in model.parameters()]) - initial).norm())
    assert moved > 0. and np.isfinite(losses).all()
    checkpoint = output / f'{origin}_grid_adapters.pt'
    torch.save(dict(state_dict=model.state_dict(), center=center, scale=scale), checkpoint)
    write(checkpoint.with_suffix('.json'), dict(gpu=torch.cuda.get_device_name(device), steps=180,
          parameter_delta_l2=moved, loss=losses, checkpoint_sha256=sha(checkpoint),
          last_training_label=max(o + sl.stop - 1 for o, sl in slices)))
    xf = torch_array(designs[origin], device).flatten(0, 1)
    gid = torch.arange(len(xf), device=device) % grids
    with torch.inference_mode():
        change = model(((xf - center) / scale).clamp(-8., 8.), gid).cpu().numpy()
    p = anchors[origin]
    upper_gate = np.clip((p - 8000.) / 12000., 0., 1.)
    low_gate = np.clip((12000. - p) / 6000., 0., 1.)
    limit = np.stack([.18 * upper_gate, .18 * upper_gate, .96 * low_gate], -1)
    return np.maximum(p[..., None] * (1. + limit * change.reshape(*p.shape, 3)), 1.)


def make_options(truth, anchors, designs, origin, incumbent, args, device, temporal_cache, parent):
    p = anchors[origin]
    learned = fit_existing_heads(truth, anchors, designs, origin, args.output, device)
    q, probabilities = fit_quantiles(truth, anchors, designs, origin, args.output, device)
    risk = probabilities[..., 4:].sum(-1)
    low_confidence = probabilities[..., 1:3].sum(-1)
    safety = (1. - risk)**2 * np.clip(low_confidence / .4, 0., 1.)
    options = {name: learned[..., i] for i, name in enumerate(NAMES)}
    options['cautious_low'] = np.where(p < 1e4, incumbent +
                                      np.minimum(q[..., 1] - incumbent, 0.) * safety, incumbent)
    for i, name in ((1, 'quantile35'), (2, 'quantile50'), (3, 'quantile70')):
        limit = .20 + .72 / (1. + (p / 12000.)**2)
        options[name] = incumbent + np.clip(q[..., i] - incumbent, -limit * p, limit * p)
    foundation, hashes = foundation_options(args.foundation, origin, p, incumbent)
    options.update(foundation)
    if args.expanded:
        additional = fit_grid_adapters(truth, anchors, designs, origin, args.output, device)
        for i, name in enumerate(('grid_absolute', 'grid_masked', 'micro_specialist')):
            options[name] = np.where(p < 12000. if i == 2 else p >= 8000., additional[..., i], incumbent)
        ratio = probabilities[..., 1] / (probabilities[..., 1] + 5. * risk + .05)
        options['micro_dropout'] = np.where(p < 1e4, incumbent * (1. - .75 * ratio), incumbent)
    if args.temporal:
        from grid273_temporal_expert import fit_temporal
        time_predictions = fit_temporal(truth, parent, origin, args.output, device, temporal_cache)
        for i, name in enumerate(('temporal_absolute', 'temporal_masked', 'temporal_micro')):
            limit = (.24 + .74 / (1. + (p / 8000.)**2)) * p
            change = np.clip(time_predictions[..., i] - incumbent, -limit, limit)
            options[name] = incumbent + np.where(p < 12000. if i == 2 else p >= 8000., change, 0.)
    gate = np.clip((PEAK_LIMIT - p) / 150000., 0., 1.)
    for name, value in options.items():
        change = value - incumbent
        if args.temporal:
            low_guard = 1. - .90 * np.clip((risk - .08) / .30, 0., 1.)
            change = np.where((p < 1e4) & (change < 0.), change * low_guard, change)
        options[name] = np.maximum(incumbent + gate * change, 1.)
    return options, hashes


def optimization(windows, pooled_allowance, window_allowance):
    def pack(y, p, x):
        masks = (y > 0., y >= 1e4, y >= 1e5)
        weights = np.array([100. * mask / np.maximum(y, 1.) / mask.mean() for mask in masks])
        return y, p, x, weights, metrics(y, p)

    def risk(w, part):
        y, p, x, weights, base = part
        r = p + x @ w - y
        rms = np.sqrt(np.mean(r*r))
        e, sign = np.abs(r), np.sign(r)
        values = np.r_[e.mean(), rms, weights @ e / len(y)]
        gradients = np.vstack((sign, r / rms, weights * sign)) @ x / len(y)
        return values / base, gradients / base[:, None]

    individual = [pack(*row) for row in windows]
    pooled = pack(*(np.concatenate([row[i] for row in windows]) for i in range(3)))
    n = pooled[2].shape[1]
    band = np.kron(np.eye(4), np.ones((1, n // 4)))

    def objective(w):
        values, jac = risk(w, pooled)
        return values.mean() + .0005 * (w @ w), jac.mean(0) + .001 * w

    def constraints(w):
        values, jac = risk(w, pooled)
        by_window = [risk(w, part) for part in individual]
        return (np.concatenate([1. + pooled_allowance - values, 1. - band @ w,
                                *[1. + window_allowance - r for r, _ in by_window]]),
                np.vstack([-jac, -band, *[-j for _, j in by_window]]))

    result = minimize(objective, np.zeros(n), method='SLSQP', jac=True, bounds=[(0., 1.)]*n,
                      constraints=[dict(type='ineq', fun=lambda w: constraints(w)[0],
                                        jac=lambda w: constraints(w)[1])],
                      options=dict(maxiter=120, ftol=1e-10))
    assert np.isfinite(result.x).all()
    return result.x, dict(message=str(result.message), minimum_constraint=float(constraints(result.x)[0].min()))


def qualifies(score, expanded=False):
    gains = score['gains_pct']
    if expanded:
        return bool(score['mean_gain_pct'] >= MEAN_STUDY_MIN_GAIN and
                    min(gains[k] for k in NAMES[:2]) >= -.20 and
                    min(gains[k] for k in NAMES[3:]) >= -.40)
    return bool(score['mean_gain_pct'] >= MIN_GAIN and min(gains.values()) >= -EPS_PCT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'r70-csv', 'r70-predictions', 'r70-evaluation', 'experts', 'calibration',
                 'guarded', 'foundation', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--expanded', action='store_true')
    parser.add_argument('--temporal', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available() or 'RTX 5090' not in torch.cuda.get_device_name(0):
        parser.exit(2, 'This study requires the provided RTX 5090.\n')
    device = torch.device('cuda:0')
    truth, template, parent, anchors, hashes = inputs(args)
    for o in ORIGINS[:2]:
        path = args.r70_predictions / str(o) / 'grand_pareto_5m.npy'
        anchors[o] = np.load(path, allow_pickle=False)
        assert anchors[o].shape == anchors[FINAL].shape and np.isfinite(anchors[o]).all()
        hashes[o] = sha(path)
    assert sha(args.guarded / 'grid273_R70_GPU_GUARDED.csv') == INCUMBENT_SHA
    recipe = json.loads((args.guarded / 'frozen_selection.json').read_text())['chosen']['recipe']
    assert recipe == ['zip', 10000., 2000000., 1.]
    args.output.mkdir(parents=True)
    profiles = {
        'strict': ([0.]*5, [0., 0., .001, .0005, .0005]),
        'slack_003': ([0.]*5, [.0003, .0003, .001, .0005, .0005]),
    }
    if args.expanded:
        profiles.update({
            'mean_balanced': ([.0005, .00025, 0., .001, .001], [.001, .00075, .001, .0025, .0025]),
            'mean_margin_masks': ([.001, .0005, 0., -.0008, -.0008],
                                  [.0015, .001, .001, .002, .002]),
            'mean_conservative': ([.00025, .0001, 0., .0005, .0005],
                                  [.0007, .0005, .001, .0015, .0015]),
        })
    if args.temporal:
        profiles.update({
            'mask_margin': ([.0005, .00025, 0., -.0035, -.0008],
                            [.001, .00075, .001, .0005, .002]),
            'mask_margin_absolute': ([0., 0., 0., -.0025, -.0005],
                                     [.0005, .0003, .001, .0005, .0015]),
        })
    write(args.output / 'plan.json', dict(windows=WINDOWS, retrospective=HOLDOUT,
          peak_limit=PEAK_LIMIT, minimum_mean_gain_pct=MEAN_STUDY_MIN_GAIN if args.expanded else MIN_GAIN,
          source_sha=sha(Path(__file__)), incumbent_sha=INCUMBENT_SHA, reference_hashes=hashes,
          profiles=profiles, temporal=args.temporal, retrospective_previously_explored=True,
          temporal_source_sha=sha(Path(__file__).with_name('grid273_temporal_expert.py')) if args.temporal else None))

    designs = {o: design(truth, parent, anchors[o], o, args.foundation)[0] for o in (*ORIGINS[:2], *DEV)}
    original = {o: proposal(anchors[o], *load_branches(args, o, anchors[o]), recipe) for o in DEV}
    early = 625
    prob, low, high = train_origin(truth, parent, early, args.output / 'early_incumbent', device, ('zip',))['zip']
    delta, _ = corrections(anchors[early], prob, low, high)
    peak = fit_incumbent_peak(truth, anchors, early, 'all_flow', args.output, device)
    original[early] = proposal(anchors[early], {'zip': delta}, peak - anchors[early], recipe)
    matrices, hashes, temporal_cache = {}, {}, {}
    for o in WINDOWS:
        options, hashes[o] = make_options(truth, anchors, designs, o, original[o], args, device, temporal_cache, parent)
        matrices[o] = directions(anchors[o], original[o], options)
    names = tuple(options)
    samples = [(truth[o:o+n].ravel(), original[o][:n].ravel(), matrices[o][:n*anchors[o].shape[1]])
               for o,n in WINDOWS.items()]
    y, p = (np.concatenate([s[i] for s in samples]) for i in range(2))
    rows = []
    for name, (pooled_allowance, window_allowance) in profiles.items():
        weights, solver = optimization(samples, np.array(pooled_allowance), np.array(window_allowance))
        predictions = [np.maximum(base + x @ weights, 1.) for _,base,x in samples]
        score = evaluate(y, np.concatenate(predictions), p)
        by_window = [evaluate(actual, pred, base) for (actual,base,_),pred in zip(samples,predictions)]
        eligible = bool(qualifies(score, args.expanded) and solver['minimum_constraint'] >= -1e-8 and
                        all(row['mean_gain_pct'] > 0. for row in by_window))
        rows.append(dict(profile=name, score=score, per_window=by_window, eligible=eligible,
                         worst_window_gain=min(row['mean_gain_pct'] for row in by_window),
                         weights=weights.tolist(), solver=solver))
    qualified = [r for r in rows if r['eligible']]
    protected = [r for r in qualified if r['profile'].startswith('mask_margin')]
    chosen = max(protected or qualified, key=lambda r: r['worst_window_gain'], default=None)
    write(args.output / 'frozen_selection.json', dict(chosen=chosen, dev=rows, options=names,
          foundation_sha256=hashes))
    if chosen is None:
        return
    weights = np.array(chosen['weights'])
    for o in (HOLDOUT, FINAL):
        designs[o] = design(truth, parent, anchors[o], o, args.foundation)[0]
        incumbent = np.load(args.guarded / str(o) / 'prediction.npy', allow_pickle=False)
        options, hashes[o] = make_options(truth, anchors, designs, o, incumbent, args, device, temporal_cache, parent)
        assert tuple(options) == names
        new = np.maximum(incumbent + (directions(anchors[o], incumbent, options) @ weights).reshape(incumbent.shape), 1.)
        high = anchors[o] >= PEAK_LIMIT
        assert np.array_equal(new[high], incumbent[high]) and np.isfinite(new).all()
        np.save(args.output / f'prediction_{o}.npy', new)
        if o == HOLDOUT:
            score = evaluate(truth[o:o+HORIZON], new, incumbent)
            write(args.output / 'retrospective.json', dict(score=score, eligible=qualifies(score,args.expanded),
                  unchanged_high=int(high.sum()), foundation_sha256=hashes[o]))
            if not qualifies(score, args.expanded):
                return
        else:
            template[template.columns[1:]] = new
            path = args.output / 'grid273_R70_GPU_PEAK_SAFE.csv'
            template.to_csv(path, index=False, float_format='%.10f')
            check = pd.read_csv(path)
            assert check.columns.equals(template.columns) and check.timestamp.equals(template.timestamp)
            np.testing.assert_allclose(check.iloc[:, 1:], new, rtol=1e-14, atol=1e-8)
            write(args.output / 'export.json', dict(csv_sha256=sha(path), foundation_sha256=hashes[o]))


if __name__ == '__main__':
    main()
