"""Train Grid 273 specialists on CUDA and compare against the original R70."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiment import HORIZON, NAMES, examples, historical_design, metrics, sha, write


DEV = (861, 1150)
HOLDOUT = 1439
FINAL = 1728
R70_SHA = 'd21356a32bfbd0497519e13acc030edadbde21a83bd5ddfd3632017aeeb9a7f2'
EPOCHS = 12
BATCH_SIZE = 4096
VARIANTS = ('history_low', 'zip_low', 'history_high', 'zip_high',
            'history_low_high', 'zip_low_high')


def load_data(data):
    train = pd.read_csv(data / 'grid_train.csv')
    template = pd.read_csv(data / 'grid_test.csv')
    membership = pd.read_csv(data / 'grid_cell_membership.csv').set_index('grid_id')
    assert train.shape == (FINAL, 274) and template.shape == (HORIZON, 274)
    assert train.columns.equals(template.columns)
    dates = pd.to_datetime(pd.concat([train.iloc[:, 0], template.iloc[:, 0]]))
    assert dates.diff().iloc[1:].eq(pd.Timedelta(minutes=5)).all()
    truth = train.iloc[:, 1:].to_numpy(dtype=float)
    assert np.isfinite(truth).all() and (truth >= 0).all()
    parent, _ = pd.factorize(membership.loc[train.columns[1:], 'cell_id'])
    assert (parent >= 0).all()
    return truth, template, parent


def inputs(args):
    truth, template, parent = load_data(args.data)
    official_csv = pd.read_csv(args.r70_csv)
    assert sha(args.r70_csv) == R70_SHA
    assert official_csv.columns.equals(template.columns)
    assert official_csv.iloc[:, 0].equals(template.iloc[:, 0])
    anchors = {FINAL: official_csv.iloc[:, 1:].to_numpy(dtype=float)}
    cache_hashes = {}
    for origin in (*DEV, HOLDOUT):
        cache = args.r70_predictions / str(origin) / 'grand_pareto_5m.npy'
        anchors[origin] = np.load(cache, allow_pickle=False)
        cache_hashes[origin] = sha(cache)
    for prediction in anchors.values():
        assert prediction.shape == (HORIZON, 273)
        assert np.isfinite(prediction).all() and (prediction >= 1).all()
    archive = json.loads(args.r70_evaluation.read_text(encoding='utf-8'))
    row = next(row for row in archive['forward_summary']['outer_3_windows']
               if row['model'] == 'grand_pareto_5m')
    origins = (*DEV, HOLDOUT)
    expected = np.array([row['metrics'][name] for name in NAMES])
    pooled = metrics(targets(truth, origins), np.concatenate([anchors[o] for o in origins]))
    np.testing.assert_allclose(pooled, expected, rtol=1e-7, atol=1e-6)
    return truth, template, parent, anchors, cache_hashes


def targets(truth, origins):
    return np.concatenate([truth[o:o + HORIZON] for o in origins])


def objective(out, y, weights):
    regime = torch.bucketize(y, y.new_tensor([1., 10., 1000., 10000., 100000.]), right=True)
    classification = F.cross_entropy(out[:, :6], regime, reduction='none')
    positive = (y > 0).to(y.dtype)
    relative = weights * positive / y.clamp_min(1.)
    log_error = (F.softplus(out[:, 6]) - torch.log1p(y)).abs()
    relative_loss = (relative * log_error).sum() / relative.sum().clamp_min(1e-8)
    scale = 1e6
    raw_error = F.smooth_l1_loss(F.softplus(out[:, 7]), y / scale, beta=.4, reduction='none')
    absolute = weights * (1 + 2 * (y >= 1e5))
    return (weights * classification).sum() / weights.sum() + relative_loss + (
        absolute * raw_error).sum() / absolute.sum()


def fit_specialists(x, y, weight, future, path, device):
    torch.manual_seed(1903)
    torch.cuda.reset_peak_memory_stats(device)
    model = nn.Sequential(nn.Linear(x.shape[1], 96), nn.LayerNorm(96), nn.SiLU(),
                          nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 8)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    # Calculate normalizers from the training samples at this origin only.
    available = np.isfinite(x).any(axis=0)
    center = np.zeros(x.shape[1], dtype=x.dtype)
    spread = np.ones_like(center)
    center[available] = np.nanmean(x[:, available], axis=0)
    spread[available] = np.nanstd(x[:, available], axis=0).clip(.05)

    def normalized(values):
        z = np.nan_to_num((values - center) / spread).clip(-10, 10)
        z[:, ~available] = 0
        return torch.as_tensor(z, dtype=torch.float32, device=device)

    features = normalized(x)
    label = torch.as_tensor(y, dtype=torch.float32, device=device)
    weights = torch.as_tensor(weight / weight.mean(), dtype=torch.float32, device=device)
    initial = torch.cat([p.detach().flatten() for p in model.parameters()]).clone()
    logs = []
    steps = 0
    for epoch in range(EPOCHS):
        losses = []
        for batch in torch.randperm(len(label), device=device).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(features[batch]), label[batch], weights[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            losses.append(loss.detach())
        epoch_loss = float(torch.stack(losses).mean())
        logs.append(epoch_loss)
        print(path.parent.name, path.stem, epoch + 1, epoch_loss, flush=True)

    trained = torch.cat([p.detach().flatten() for p in model.parameters()])
    delta = float(torch.linalg.vector_norm(trained - initial))
    assert delta > 0 and np.isfinite(logs).all() and trained.is_cuda
    model.eval()
    with torch.inference_mode():
        prediction = torch.cat([model(batch) for batch in normalized(future).split(BATCH_SIZE)])
        probabilities = prediction[:, :6].softmax(dim=1).cpu().numpy().reshape(HORIZON, -1, 6)
        low = torch.expm1(F.softplus(prediction[:, 6]).clamp(max=23)).cpu().numpy()
        high = (1e6 * F.softplus(prediction[:, 7])).cpu().numpy()
    torch.save({'state_dict': model.state_dict(), 'center': center, 'spread': spread,
                'available': available}, path)
    audit = dict(gpu=torch.cuda.get_device_name(device), torch=torch.__version__,
                 cuda=torch.version.cuda, steps=steps, rows=len(y), seed=1903,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                 epoch_losses=logs, parameter_delta_l2=delta, checkpoint_sha256=sha(path))
    write(path.with_suffix('.json'), audit)
    return probabilities, low.reshape(HORIZON, -1), high.reshape(HORIZON, -1)


def corrections(anchor, probabilities, low, high):
    small = probabilities[..., 1] + probabilities[..., 2]
    protected = (1. - probabilities[..., 4] - probabilities[..., 5]) ** 2
    low_gate = np.clip((small - .1) / .45, 0., 1.) * protected
    low_gate *= np.clip(1. - anchor / 50000., 0., 1.)
    low_delta = .9 * low_gate * (np.minimum(anchor, low) - anchor)
    high_gate = np.clip((anchor - 2e5) / (anchor + 2e5), 0., 1.)
    high_delta = .5 * high_gate * np.clip(high - anchor, -.15 * anchor, .15 * anchor)
    return low_delta, high_delta


def train_origin(truth, parent, origin, folder, device, modes):
    folder.mkdir(parents=True)
    prefix = truth[:origin]
    x, label, weight, own_features, last_label = examples(prefix, parent)
    future, own_count, _ = historical_design(prefix, origin, parent)
    assert last_label < origin and own_count == own_features
    matrix = future.reshape(-1, future.shape[-1])
    experts = {}
    for mode in modes:
        columns = own_features if mode == 'history' else x.shape[1]
        experts[mode] = fit_specialists(x[:, :columns], label, weight, matrix[:, :columns],
                                       folder / f'{mode}.pt', device)
    write(folder / 'boundary.json', dict(origin=origin, last_training_label=last_label))
    return experts


def predict(truth, parent, origin, anchor, output, device, modes, expert_cache):
    folder = output / str(origin)
    if expert_cache is None:
        experts = train_origin(truth, parent, origin, folder, device, modes)
    else:
        folder.mkdir()
        source = expert_cache / str(origin)
        audit = json.loads((source / 'boundary.json').read_text(encoding='utf-8'))
        assert audit['origin'] == origin and audit['last_training_label'] < origin
        experts = {}
        for mode in modes:
            evidence = json.loads((source / f'{mode}.json').read_text(encoding='utf-8'))
            assert 'RTX 5090' in evidence['gpu'] and evidence['parameter_delta_l2'] > 0
            assert sha(source / f'{mode}.pt') == evidence['checkpoint_sha256']
            cache = source / f'{mode}.npz'
            assert sha(cache) == audit['predictions'][mode]
            with np.load(cache, allow_pickle=False) as arrays:
                experts[mode] = tuple(arrays[k] for k in ('probability', 'low', 'high'))
        write(folder / 'boundary.json', audit)
    candidates = {}
    for mode, (probability, low, high) in experts.items():
        low_delta, high_delta = corrections(anchor, probability, low, high)
        for variant, delta in [('low', low_delta), ('high', high_delta), ('low_high', low_delta + high_delta)]:
            forecast = np.maximum(anchor + delta, 1.)
            assert np.isfinite(forecast).all()
            candidates[f'{mode}_{variant}'] = forecast
    np.savez_compressed(folder / 'predictions.npz', reference=anchor, **candidates)
    return candidates


def evaluate(y, p, anchor):
    baseline = metrics(y, anchor)
    values = metrics(y, p)
    gains = 100. * (1. - values / baseline)
    return dict(metrics=dict(zip(NAMES, values)), gains_pct=dict(zip(NAMES, gains)),
                mean_gain_pct=float(gains.mean()),
                eligible=bool(gains.mean() >= 1. and gains[2] >= 5. and
                              min(gains[:2]) >= 0. and min(gains[3:]) >= -.4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'r70-csv', 'r70-predictions', 'r70-evaluation', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=name in ('data', 'output'))
    parser.add_argument('--pretrain', action='store_true')
    parser.add_argument('--expert-cache', type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available() or 'RTX 5090' not in torch.cuda.get_device_name(0):
        parser.exit(2, 'This study requires the provided RTX 5090 CUDA environment.\n')
    device = torch.device('cuda:0')
    train_sha = sha(args.data / 'grid_train.csv')
    if args.pretrain:
        truth, _, parent = load_data(args.data)
        args.output.mkdir(parents=True)
        write(args.output / 'pretrain.json', dict(train_sha256=train_sha, origins=(*DEV, HOLDOUT),
              source_sha256=sha(Path(__file__)), modes=('history', 'zip')))
        for origin in (*DEV, HOLDOUT):
            folder = args.output / str(origin)
            experts = train_origin(truth, parent, origin, folder, device, ('history', 'zip'))
            audit = json.loads((folder / 'boundary.json').read_text(encoding='utf-8'))
            audit['predictions'] = {}
            for mode, (probability, low, high) in experts.items():
                cache = folder / f'{mode}.npz'
                np.savez_compressed(cache, probability=probability, low=low, high=high)
                audit['predictions'][mode] = sha(cache)
            write(folder / 'boundary.json', audit)
        return
    if any(p is None for p in (args.r70_csv, args.r70_predictions, args.r70_evaluation)):
        parser.error('R70 comparison requires --r70-csv, --r70-predictions and --r70-evaluation.')
    if args.expert_cache is not None:
        pretrain = json.loads((args.expert_cache / 'pretrain.json').read_text(encoding='utf-8'))
        assert pretrain['train_sha256'] == train_sha and pretrain['source_sha256'] == sha(Path(__file__))
    truth, template, parent, anchors, cache_hashes = inputs(args)
    args.output.mkdir(parents=True)
    write(args.output / 'plan.json', dict(dev=DEV, holdout=HOLDOUT, variants=VARIANTS,
          r70_sha256=R70_SHA, historical_prediction_sha256=cache_hashes,
          train_sha256=train_sha, holdout_previously_explored=True))

    dev_predictions = {o: predict(truth, parent, o, anchors[o], args.output, device,
                                  ('history', 'zip'), args.expert_cache) for o in DEV}
    reference = np.concatenate([anchors[o] for o in DEV])
    scores = {name: evaluate(targets(truth, DEV), np.concatenate([dev_predictions[o][name] for o in DEV]),
                             reference) for name in VARIANTS}
    eligible = [name for name in VARIANTS if scores[name]['eligible'] and all(
        evaluate(truth[o:o + HORIZON], dev_predictions[o][name], anchors[o])['mean_gain_pct'] > 0
        for o in DEV)]
    chosen = max(eligible, key=lambda name: scores[name]['mean_gain_pct'], default=None)
    write(args.output / 'frozen_selection.json', dict(chosen=chosen, dev=scores))
    if chosen is None:
        return

    mode = chosen.split('_', 1)[0]
    predictions = predict(truth, parent, HOLDOUT, anchors[HOLDOUT], args.output, device, (mode,), args.expert_cache)
    score = evaluate(truth[HOLDOUT:HOLDOUT + HORIZON], predictions[chosen], anchors[HOLDOUT])
    write(args.output / 'holdout.json', dict(chosen=chosen, **score))
    if score['eligible']:
        forecast = predict(truth, parent, FINAL, anchors[FINAL], args.output, device, (mode,), None)[chosen]
        result = template.copy()
        result[result.columns[1:]] = forecast
        result.to_csv(args.output / 'grid273_R70_GPU_RESEARCH.csv', index=False, float_format='%.10f')


if __name__ == '__main__':
    main()
