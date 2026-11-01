import dataclasses,math,numpy as np,torch
from torch import nn
from torch.nn import functional as F
import scratch_core as acc
from scratch_core import Bank as OriginalBank, Bank as PreviousBank, Config as PreviousConfig
from common import CELLS,THRESHOLDS,KEYS
def preserve_rng(build):
    state = torch.random.get_rng_state()
    cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    module = build()
    torch.random.set_rng_state(state)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda)
    return module

class ScaleSkip(acc.Model):
    """Add the finer-scale representation into each coarser scale, gated by a coefficient that starts at zero."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.scale_gate = nn.Parameter(torch.zeros(2))

    def forward(self, b):
        out, sequences = encode(self, b)
        memory = torch.cat(sequences, 1)
        return decode(self, b, out, memory, None)

class DecoderSkip(acc.Model):
    """Add a zero-initialised linear map of the encoder summary to every decoder query."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.skip = preserve_rng(lambda: nn.Linear(cfg.width, cfg.width))
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(self, b):
        out, sequences = encode(self, b)
        memory = torch.cat(sequences, 1)
        summary = sequences[0].mean(1)
        return decode(self, b, out, memory, self.skip(summary))

def encode(model, b):
    cfg = model.cfg
    x = b['x']
    n, c, length = x.shape
    wm = x.mean(-1, keepdim=True)
    ws = x.std(-1, keepdim=True, unbiased=False).clamp_min(.1)
    z = (x - wm) / ws
    basez = (b['base'] - b['mu'][None, :, None]) / b['sd'][None, :, None]
    correlation = z @ z.transpose(1, 2) / length
    correlation = correlation.masked_fill(torch.eye(c, device=x.device, dtype=torch.bool)[None], -1e4)
    values, index = correlation.topk(8, dim=-1)
    adjacency = torch.zeros_like(correlation).scatter(-1, index, (5 * values).softmax(-1))
    peer = adjacency @ z
    peerbase = adjacency @ basez
    pooled = []
    flat = z.reshape(n * c, 1, length)
    for k in [13, 73]:
        pooled.append(F.avg_pool1d(F.pad(flat, (k // 2, k // 2), mode='replicate'), k, stride=1).reshape(n, c, length))
    shared = torch.cat([b['clock'], b['global']], -1)[:, None].expand(-1, c, -1, -1)
    features = torch.cat([z[..., None], shared, pooled[0][..., None], pooled[1][..., None], peer[..., None], (z - peer)[..., None]], -1)
    tokens = model.projection(features.reshape(n * c, length // cfg.patch, cfg.patch * 9))
    sequences = []
    previous = None
    gate_index = 0
    for scale in [1, 3, 6]:
        t = tokens if scale == 1 else F.avg_pool1d(tokens.transpose(1, 2), scale).transpose(1, 2)
        h = model.encnorm(t + model.lstm(t)[0])
        h = h + model.ff(h)
        if previous is not None and hasattr(model, 'scale_gate'):
            coarse = F.adaptive_avg_pool1d(previous.transpose(1, 2), h.shape[1]).transpose(1, 2)
            h = h + model.scale_gate[gate_index] * coarse
            gate_index += 1
        previous = h
        sequences.append(h)
    return dict(n=n, c=c, wm=wm, ws=ws, basez=basez, peerbase=peerbase), sequences

def decode(model, b, state, memory, summary):
    cfg = model.cfg
    n, c, wm, ws = state['n'], state['c'], state['wm'], state['ws']
    d = cfg.width
    context = model.context(torch.cat([model.embedding.weight[None].expand(n, -1, -1), wm, ws], -1)).reshape(n * c, 1, d)
    step = torch.arange(0, 289, 4, device=memory.device)
    phase = b['future'][:, None].expand(-1, c, -1, -1)[:, :, step]
    pos = (step.float() / 288)[None, None, :, None].expand(n, c, -1, 1)
    ownbase = ((state['basez'] - wm) / ws)[:, :, step, None]
    otherbase = state['peerbase'][:, :, step, None]
    level = wm[:, :, None, :].expand(-1, -1, len(step), -1)
    spread = ws[:, :, None, :].expand(-1, -1, len(step), -1)
    query = model.future(torch.cat([phase, pos, ownbase, otherbase, level, spread], -1)).reshape(n * c, len(step), d) + context
    if summary is not None:
        query = query + summary[:, None, :]
    decoded = model.attention(query, memory, memory, need_weights=False)[0]
    raw = model.head(model.norm(query + decoded)).transpose(1, 2)
    raw = F.interpolate(raw, size=289, mode='linear', align_corners=True).transpose(1, 2).reshape(n, c, 289, -1)
    factor = ws * b['sd'][None, :, None]
    center = cfg.prior * b['base'] + (1 - cfg.prior) * (wm * b['sd'][None, :, None] + b['mu'][None, :, None])
    loc = center + raw[..., 0] * factor
    sigma = (.1 + F.softplus(raw[..., 1])).clamp_max(2.) * factor
    sigma = sigma.clamp(.03, 1.5)
    beta = -.5 + .75 * torch.sigmoid((loc - np.log(THRESHOLDS[0])) / .8)
    return {'point': loc + beta * sigma.square(), 'location': loc, 'sigma': sigma}
