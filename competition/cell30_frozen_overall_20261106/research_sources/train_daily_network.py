"""Train a direct daily distribution model with matched cross-domain transfer controls."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


DAY = 288
HORIZON = 289
ORIGINS = (861, 1150, 1439, 1728)
DEVELOPMENT = (861, 1150)
LOCKED = 1439
LEVELS = (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95)
DOMAINS = ('cell30', 'cell217', 'grid273')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def read_history(path):
    frame = pd.read_csv(path)
    dates = pd.to_datetime(frame.timestamp).to_numpy(dtype='datetime64[m]')
    assert (np.diff(dates) == np.timedelta64(5, 'm')).all()
    values = np.ascontiguousarray(frame.iloc[:, 1:].to_numpy(dtype=np.float32))
    assert np.isfinite(values).all() and (values >= 0).all()
    return dates, values


def align_auxiliary(cell, auxiliary):
    """Map duplicated cells on an early prefix and recover the auxiliary clock."""
    cell_dates, cell_values = cell
    aux_dates, aux_values = auxiliary
    rows = 576
    target = np.log1p(cell_values[:rows].astype(np.float64))
    candidates = np.log1p(aux_values[:rows].astype(np.float64))
    target -= target.mean(0)
    candidates -= candidates.mean(0)
    correlations = (target.T @ candidates) / (
        np.linalg.norm(target, axis=0)[:, None] * np.linalg.norm(candidates, axis=0)[None])
    matched = correlations.argmax(axis=1)
    assert len(np.unique(matched)) == cell_values.shape[1]
    np.testing.assert_array_equal(cell_values[:rows], aux_values[:rows, matched])
    offset = cell_dates[0] - aux_dates[0]
    aligned_dates = aux_dates + offset
    assert np.array_equal(aligned_dates, cell_dates)
    distinct = np.delete(aux_values, matched, axis=1)
    return (aligned_dates, np.ascontiguousarray(distinct)), dict(
        verified_rows=rows, timestamp_offset_minutes=int(offset / np.timedelta64(1, 'm')),
        removed_auxiliary_columns_1_based=(matched + 1).tolist(), distinct_auxiliary_cells=distinct.shape[1])


def peer_history(prefix):
    """Pool normalized histories of the most similar distinct historical peers."""
    scale = np.maximum(prefix[-DAY:].mean(0), 1)
    normalized = prefix / scale
    logged = np.log1p(normalized)
    if len(prefix) >= DAY + 72:
        variation = logged[DAY:] - logged[:-DAY]
    else:
        variation = logged[12:] - logged[:-12]
    variation -= variation.mean(0)
    norm = np.maximum(np.linalg.norm(variation, axis=0), 1e-6)
    unit = variation / norm
    correlation = unit.T @ unit
    np.fill_diagonal(correlation, -1)
    k = min(8, prefix.shape[1] - 1)
    selected = np.argpartition(correlation, -k, axis=1)[:, -k:]
    weights = np.zeros_like(correlation)
    rows = np.arange(prefix.shape[1])[:, None]
    weights[rows, selected] = np.maximum(correlation[rows, selected] - .10, 0)**2
    total = weights.sum(1)
    reliability = np.maximum(correlation.max(1), 0)
    weights /= np.maximum(total[:, None], 1e-8)
    average = normalized @ weights.T
    average[:, total <= 1e-8] = normalized[:, total <= 1e-8]
    return average, reliability


def clock_features(start, count, cells):
    minutes = int(start.astype('datetime64[m]').astype(np.int64)) % (24 * 60)
    step = np.arange(count, dtype=np.float32)
    phase = (minutes / 5 + step) * 2 * np.pi / DAY
    fields = [np.sin(phase), np.cos(phase), np.sin(2 * phase), np.cos(2 * phase),
              step / DAY, np.exp(-step / 24)]
    return [np.broadcast_to(field[:, None], (count, cells)) for field in fields]


def daily_input(prefix, start, graph=False):
    """Construct the whole horizon from four past daily curves and recent motion."""
    n, cells = prefix.shape
    assert n >= DAY
    scale = np.maximum(prefix[-DAY:].mean(0), 1)
    value = np.log1p(prefix / scale)
    cumulative = np.vstack([np.zeros((1, cells), np.float32), value.cumsum(axis=0)])
    phase = np.arange(HORIZON) % DAY
    fields = clock_features(start, HORIZON, cells)
    numerator = np.zeros((HORIZON, cells), np.float32)
    denominator = np.zeros((HORIZON, 1), np.float32)
    for lag in range(1, 5):
        idx = n - lag * DAY + phase
        visible = idx >= 0
        raw = value[np.maximum(idx, 0)]
        smoothers = []
        for radius in (6, 24):
            lo = np.clip(idx - radius, 0, n)
            hi = np.clip(idx + radius + 1, 0, n)
            smooth = (cumulative[hi] - cumulative[lo]) / np.maximum(hi - lo, 1)[:, None]
            smoothers.append(smooth.astype(np.float32))
        fields.extend([np.where(visible[:, None], a, 0) for a in (raw, *smoothers)])
        fields.append(np.broadcast_to(visible[:, None], (HORIZON, cells)))
        weight = .75**(lag - 1) * visible[:, None]
        numerator += weight * (.8 * smoothers[0] + .2 * smoothers[1])
        denominator += weight
    base = np.maximum(np.expm1(numerator / denominator), .0001)
    for width in (6, 24, 72):
        recent = value[-width:].mean(0)
        historic = value[max(0, n - DAY - width):n - DAY]
        delta = recent - historic.mean(0) if len(historic) else np.zeros_like(recent)
        fields.extend([np.broadcast_to(x, base.shape) for x in (recent, delta)])
    fields.extend([np.broadcast_to(value[-DAY:].std(0), base.shape),
                   np.broadcast_to((np.log(scale) - 10) / 5, base.shape), np.log1p(base)])
    if graph:
        peers, reliability = peer_history(prefix)
        peer_log = np.log1p(peers)
        peer_recent = peer_log[-24:].mean(0)
        peer_prior = peer_log[max(0, n - DAY - 24):n - DAY]
        peer_delta = peer_recent - peer_prior.mean(0) if len(peer_prior) else np.zeros_like(peer_recent)
        clock_index = n - DAY + phase
        peer_sum = np.vstack([np.zeros((1, cells), np.float32), peer_log.cumsum(0)])
        lo, hi = np.maximum(clock_index - 12, 0), np.minimum(clock_index + 13, n)
        smoothed = (peer_sum[hi] - peer_sum[lo]) / (hi - lo)[:, None]
        fields.extend([peer_log[clock_index], smoothed, smoothed - np.log1p(base),
                       np.broadcast_to(peer_recent, base.shape), np.broadcast_to(peer_delta, base.shape),
                       np.broadcast_to(reliability, base.shape)])
    x = np.stack(fields, axis=-1).transpose(1, 0, 2).astype(np.float16)
    return x, base.T.copy(), scale


def build_bank(dates, values, origin_time, graph=False):
    cutoff = int(np.searchsorted(dates, origin_time, side='left'))
    assert cutoff >= DAY + 48 and dates[cutoff - 1] < origin_time
    if cutoff < len(dates):
        assert dates[cutoff] >= origin_time
    starts = list(range(DAY, cutoff - 47, 24))
    frequency = np.zeros(cutoff, np.float32)
    for start in starts:
        frequency[start:min(start + HORIZON, cutoff)] += 1
    shapes, bases, targets, weights, scales = [], [], [], [], []
    for start in starts:
        features, base, scale = daily_input(values[:start], dates[start], graph=graph)
        count = min(HORIZON, cutoff - start)
        target = np.zeros_like(base)
        target[:, :count] = (values[start:start + count] / scale).T
        weight = np.zeros_like(base)
        weight[:, :count] = 1 / frequency[start:start + count]
        shapes.append(features)
        bases.append(base)
        targets.append(target)
        weights.append(weight)
        scales.append(scale)
    bank = tuple(np.concatenate(items) for items in (shapes, bases, targets, weights, scales))
    audit = dict(last_observation=str(dates[cutoff - 1]), starts=len(starts), samples=len(bank[0]),
                 unique_label_timestamps=int((frequency > 0).sum()), distinct_series=values.shape[1])
    return bank, audit


class DayNet(nn.Module):
    def __init__(self, inputs, width=24):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(inputs, width), nn.LayerNorm(width), nn.GELU())
        self.local = nn.Conv1d(width, width, 5, padding=2, groups=4)
        self.multiscale = nn.Conv1d(width, width, 5, padding=16, dilation=8, groups=4)
        self.readout = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, len(LEVELS) + 2))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        offsets = torch.tensor([-.8, -.6, -.4, -.25, -.12, 0, .13, .28, .47, .72, .92, 0., .12])
        self.register_buffer('offsets', offsets)

    def forward(self, x, base):
        hidden = self.encoder(x).transpose(1, 2)
        hidden = hidden + torch.nn.functional.gelu(self.local(hidden))
        hidden = hidden + torch.nn.functional.gelu(self.multiscale(hidden))
        residual = self.readout(hidden.transpose(1, 2))
        return base[..., None] * torch.exp((residual + self.offsets).clamp(-3, 2.5))


def batch_from(banks, portions, rng, device):
    sampled = []
    for name, count in portions.items():
        bank = banks[name]
        indices = rng.integers(len(bank[0]), size=count)
        sampled.append(tuple(a[indices] for a in bank))
    return tuple(torch.from_numpy(np.concatenate(parts)).float().to(device) for parts in zip(*sampled))


def weighted_mean(value, weight):
    return (value * weight).sum() / weight.sum().clamp_min(1e-8)


def loss(prediction, target, weight, scale, levels, normalizers=None):
    error = torch.log1p(target[..., None]) - torch.log1p(prediction[..., :len(LEVELS)])
    pinball = weighted_mean(torch.maximum(levels * error, (levels - 1) * error).mean(-1), weight)
    point = prediction[..., -2]
    mean = prediction[..., -1]
    center_error = point - target
    mean_error = mean - target
    mean_risk = weighted_mean(torch.nn.functional.huber_loss(mean, target, delta=2, reduction='none'), weight)
    if normalizers is None:
        center_risk = weighted_mean(center_error.abs(), weight)
        return pinball + .12 * center_risk + .08 * mean_risk
    physical_error = center_error * scale[:, None]
    physical_y = target * scale[:, None]
    ae = (physical_error.square() + 1).sqrt()
    risks = [weighted_mean(ae, weight), (weighted_mean(physical_error.square(), weight) + 1).sqrt()]
    for threshold in (0, 300000, 1000000):
        mask = physical_y > 0 if threshold == 0 else physical_y >= threshold
        risks.append(weighted_mean(ae / physical_y.clamp_min(1), weight * mask))
    return pinball + .30 * (torch.stack(risks) / normalizers).mean() + .05 * mean_risk


def seasonal_risk_scales(values, end):
    target = values[DAY:end].astype(float)
    err = abs(target - values[:end - DAY])
    masks = (target > 0, target >= 300000, target >= 1000000)
    return [max(err.mean(), 1), max(np.sqrt(np.mean(err**2)), 1),
            *[max(np.mean(err[m] / target[m]), .001) for m in masks]]


def train_model(banks, future, scales, mode, seed, device, output, pre_steps, fine_steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DayNet(future[0].shape[-1]).to(device)
    levels = torch.tensor(LEVELS, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.002)
    norms = torch.tensor(scales, dtype=torch.float32, device=device)
    log = []
    for step in range(pre_steps + fine_steps):
        fine = step >= pre_steps
        if step == pre_steps:
            for group in optimizer.param_groups:
                group['lr'] = .0005
        portions = {'cell30': 36} if mode == 'cell_only' or fine else {'cell30': 12, 'cell217': 12, 'grid273': 12}
        x, base, target, weight, scale = batch_from(banks, portions, rng, device)
        objective = loss(model(x, base), target, weight, scale, levels, norms if fine else None)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        if step in (0, pre_steps - 1, pre_steps + fine_steps - 1):
            log.append(dict(step=step + 1, loss=float(objective.detach())))
    model.eval()
    x, base, scale = future
    with torch.inference_mode():
        output_normalized = model(torch.from_numpy(x).float().to(device),
                                  torch.from_numpy(base).to(device)).cpu().numpy()
    output_values = (output_normalized * scale[:, None, None]).transpose(2, 1, 0)
    output_values[:len(LEVELS)] = np.sort(output_values[:len(LEVELS)], axis=0)
    assert output_values.shape == (len(LEVELS) + 2, HORIZON, 30) and np.isfinite(output_values).all()
    torch.save(model.cpu().state_dict(), output / f'{mode}_s{seed}.pt')
    np.save(output / f'{mode}_s{seed}.npy', output_values)
    write(output / f'{mode}_s{seed}.json', dict(log=log, model_sha256=sha(output / f'{mode}_s{seed}.pt'),
        forecast_sha256=sha(output / f'{mode}_s{seed}.npy'), pretrain_steps=pre_steps, finetune_steps=fine_steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=5)
    parser.add_argument('--pretrain-steps', type=int, default=240)
    parser.add_argument('--finetune-steps', type=int, default=80)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 1903])
    parser.add_argument('--graph', action='store_true')
    parser.add_argument('--cell-only-from', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    files = dict(cell30=args.data / 'cell_30/cell_30_train.csv', cell217=args.data / 'cell_217/cell_217_train.csv',
                 grid273=args.data / 'grid_273/grid_train.csv')
    histories = {name: read_history(path) for name, path in files.items()}
    histories['cell217'], alignment = align_auxiliary(histories['cell30'], histories['cell217'])
    template = pd.read_csv(args.data / 'cell_30/cell_30_test.csv')
    test_time = np.datetime64(template.timestamp.iloc[0], 'm')
    dates, values = histories['cell30']
    write(args.output / 'plan.json', dict(
        source_sha256=sha(Path(__file__)), inputs={k: sha(v) for k, v in files.items()},
        origins=ORIGINS, development=DEVELOPMENT, locked=LOCKED, seeds=args.seeds,
        pretrain_steps=args.pretrain_steps, finetune_steps=args.finetune_steps,
        widths=[24, 24], batch=36, levels=LEVELS, device=str(device),
        graph_features=args.graph, auxiliary_alignment=alignment,
        experimental_control='Equal training budget. Auxiliary series are aligned to physical timestamps and duplicate Cell30 labels are removed.',
        validation='Freeze candidates on origins 861 and 1150. Lock 1439 until a candidate qualifies. All series cut before each target forecast timestamp.',
        previous_history_exposure=True, official_submission=False,
    ))
    if args.cell_only_from:
        old = json.loads((args.cell_only_from / 'plan.json').read_text(encoding='utf-8'))
        assert old['seeds'] == args.seeds and old['pretrain_steps'] == args.pretrain_steps
        assert old['finetune_steps'] == args.finetune_steps and old['inputs']['cell30'] == sha(files['cell30'])
    for origin in ORIGINS:
        started = time.perf_counter()
        origin_time = dates[origin] if origin < len(dates) else test_time
        banks, audits = {}, {}
        if args.graph:
            wide = np.concatenate([values, histories['cell217'][1]], axis=1)
            future = tuple(a[:30] for a in daily_input(wide[:origin], origin_time, graph=True))
            wide_bank, wide_audit = build_bank(dates, wide, origin_time, graph=True)
            cell_rows = np.arange(len(wide_bank[0])) % wide.shape[1] < 30
            banks['cell30'] = tuple(a[cell_rows] for a in wide_bank)
            banks['cell217'] = tuple(a[~cell_rows] for a in wide_bank)
            del wide_bank
            audits['aligned_cells'] = wide_audit
            banks['grid273'], audits['grid273'] = build_bank(*histories['grid273'], origin_time, graph=True)
        else:
            wide = values
            future = daily_input(values[:origin], origin_time)
            for name, (domain_times, domain_values) in histories.items():
                banks[name], audits[name] = build_bank(domain_times, domain_values, origin_time)
        altered = wide.copy()
        altered[origin:] = 1e11
        comparison = tuple(a[:30] for a in daily_input(altered[:origin], origin_time, graph=args.graph))
        for left, right in zip(future, comparison):
            np.testing.assert_array_equal(left, right)
        folder = args.output / str(origin)
        folder.mkdir()
        write(folder / 'input_audit.json', dict(origin=origin, forecast_time=str(origin_time), domains=audits,
              target_future_mutation_equal=True))
        scales = seasonal_risk_scales(values, origin)
        for seed in args.seeds:
            for mode in ('cell_only', 'pooled'):
                if mode == 'cell_only' and args.cell_only_from:
                    before = args.cell_only_from / str(origin)
                    name = f'{mode}_s{seed}'
                    record = json.loads((before / f'{name}.json').read_text(encoding='utf-8'))
                    assert record['model_sha256'] == sha(before / f'{name}.pt')
                    assert record['forecast_sha256'] == sha(before / f'{name}.npy')
                    for suffix in ('pt', 'npy', 'json'):
                        shutil.copy2(before / f'{name}.{suffix}', folder / f'{name}.{suffix}')
                    continue
                train_model(banks, future, scales, mode, seed, device, folder, args.pretrain_steps, args.finetune_steps)
                print(f'{origin} {mode} seed={seed} {time.perf_counter()-started:.1f}s', flush=True)
        del banks
    write(args.output / 'complete.json', dict(status='complete', fits=len(ORIGINS) * len(args.seeds) * 2))


if __name__ == '__main__':
    main()
