"""Train a seasonal residual CNN on dense causal Grid273 forecast origins."""

import numpy as np
import torch
from torch import nn

from experiment import HORIZON, historical_design, sha, write


UPDATES = 320
START_STRIDE = 24
FIRST_START = 312


class TemporalModel(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.input = nn.Conv1d(channels, 32, 1)
        self.short = nn.Conv1d(32, 32, 5, padding=2)
        self.long = nn.Conv1d(32, 32, 5, padding=12, dilation=6)
        self.output = nn.Conv1d(32, 3, 1)
        self.activation = nn.SiLU()

    def forward(self, x):
        hidden = self.activation(self.input(x))
        hidden = hidden + self.activation(self.short(hidden))
        hidden = hidden + self.activation(self.long(hidden))
        return self.output(hidden).tanh()


def inputs(truth, parent, origin, cache):
    if origin not in cache:
        feat, _, (daily, ridge) = historical_design(truth[:origin], origin, parent)
        seasonal = np.sqrt(np.maximum(daily, 1.) * np.maximum(ridge, 1.))
        fields = np.concatenate([feat, np.log1p(seasonal)[..., None]], axis=-1)
        cache[origin] = np.nan_to_num(fields).astype('f4'), seasonal.astype('f4')
    return cache[origin]


def fit_temporal(truth, parent, origin, output, device, cache):
    starts = tuple(range(FIRST_START, origin - 47, START_STRIDE))
    assert starts
    fields, anchors, labels, weights = [], [], [], []
    multiplicity = np.zeros(origin, dtype=float)
    for o in starts:
        multiplicity[o:min(o+HORIZON, origin)] += 1.
    for o in starts:
        n = min(HORIZON, origin - o)
        features, seasonal = inputs(truth, parent, o, cache)
        label = np.zeros_like(seasonal)
        label[:n] = truth[o:o+n]
        weight = np.zeros(HORIZON, dtype=np.float32)
        weight[:n] = 1. / multiplicity[o:o+n]
        fields.append(features.transpose(1, 2, 0))
        anchors.append(seasonal.T)
        labels.append(label.T)
        weights.append(np.broadcast_to(weight, seasonal.T.shape))
    def gpu(values):
        return torch.as_tensor(np.concatenate(values), dtype=torch.float32, device=device)
    x, p, y, w = (gpu(value) for value in (fields, anchors, labels, weights))
    assert int(w.count_nonzero()) > 0
    center = x.mean((0, 2), keepdim=True)
    scale = x.std((0, 2), keepdim=True).clamp_min(.05)
    x = ((x - center) / scale).clamp(-8., 8.)
    weighted = torch.stack([w, w, *(w * mask / y.clamp_min(1.)
                           for mask in (y > 0., y >= 1e4, y >= 1e5))], 1)
    mass = torch.stack([w, w, *(w * mask for mask in (y > 0., y >= 1e4, y >= 1e5))], 1).sum((0, 2))
    risk_scale = (weighted * (p-y).abs()[:, None]).sum((0, 2)) / mass
    risk_scale[1] = (w * (p-y).square()).sum() / w.sum()
    risk_scale = risk_scale.clamp_min(1e-4)
    # Minibatch contributions are normalized by the whole training prefix.
    normalizers = mass * risk_scale * 64 / len(y)
    focus = y.new_tensor([[5., 8., .1, 1., 1.],
                          [2., 2., .1, 5., 5.],
                          [.5, .25, 8., 1.5, 1.]]).T
    torch.manual_seed(2730)
    model = TemporalModel(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    initial = torch.cat([v.detach().flatten() for v in model.parameters()]).clone()
    logs = []
    for step in range(UPDATES):
        chosen = torch.randint(len(y), (64,), device=device)
        action = model(x[chosen])
        pred = (p[chosen, None] * torch.exp(2.8 * action)).clamp_min(1.)
        error = (pred - y[chosen, None]).abs()
        weight = weighted[chosen]
        sums = torch.stack([(weight[:, i, None] * (error.square() if i==1 else error)).sum((0, 2))
                            for i in range(5)])
        ratio = sums / normalizers[:, None]
        loss = ((ratio * focus).sum(0) / focus.sum(0)).mean() + .015 * action.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step % 80 == 0 or step == UPDATES - 1:
            logs.append(float(loss.detach()))
    moved = float((torch.cat([v.detach().flatten() for v in model.parameters()]) - initial).norm())
    assert moved > 0. and np.isfinite(logs).all()
    checkpoint = output / f'{origin}_temporal.pt'
    torch.save(dict(state_dict=model.state_dict(), center=center, scale=scale), checkpoint)
    write(checkpoint.with_suffix('.json'), dict(gpu=torch.cuda.get_device_name(device), steps=UPDATES,
          starts=starts, last_training_label=origin-1, parameter_delta_l2=moved,
          checkpoint_sha256=sha(checkpoint), loss=logs))
    future, seasonal = inputs(truth, parent, origin, cache)
    data = torch.as_tensor(future.transpose(1, 2, 0), device=device)
    with torch.inference_mode():
        action = model(((data-center)/scale).clamp(-8., 8.)).cpu().numpy().transpose(2, 0, 1)
    return np.maximum(seasonal[..., None] * np.exp(2.8*action), 1.)
