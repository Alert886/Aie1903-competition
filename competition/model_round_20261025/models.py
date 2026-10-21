"""New from-scratch forecasters. None of these architectures were trained in earlier rounds."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

import round_common as rc


def _revin_norm(x: torch.Tensor):
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True).clamp_min(1e-5)
    return (x - mean) / std, mean, std


class TiDE(nn.Module):
    """Residual MLP encoder-decoder (TiDE), channel-independent."""

    def __init__(self, lookback=rc.LOOKBACK, horizon=rc.HORIZON, hidden=768, layers=3, dropout=0.1):
        super().__init__()
        enc = []
        din = lookback
        for _ in range(layers):
            enc += [nn.Linear(din, hidden), nn.ReLU(), nn.Dropout(dropout)]
            din = hidden
        self.encoder = nn.Sequential(*enc)
        dec = []
        for _ in range(layers):
            dec += [nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout)]
        self.decoder = nn.Sequential(*dec)
        self.proj = nn.Linear(hidden, horizon)
        self.residual = nn.Linear(lookback, horizon)

    def forward(self, x):
        z, mean, std = _revin_norm(x)
        y = self.proj(self.decoder(self.encoder(z))) + self.residual(z)
        return y * std + mean


class TimeMixer(nn.Module):
    """Learned mix of three causal average-pool scales. Not IBM TinyTimeMixer."""

    def __init__(self, lookback=rc.LOOKBACK, horizon=rc.HORIZON, hidden=512):
        super().__init__()
        if lookback % 4 != 0:
            raise ValueError(lookback)
        self.s1 = nn.Sequential(nn.Linear(lookback, hidden), nn.GELU(), nn.Linear(hidden, horizon))
        self.s2 = nn.Sequential(nn.Linear(lookback // 2, hidden), nn.GELU(), nn.Linear(hidden, horizon))
        self.s4 = nn.Sequential(nn.Linear(lookback // 4, hidden), nn.GELU(), nn.Linear(hidden, horizon))
        self.mix = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        z, mean, std = _revin_norm(x)
        y1 = self.s1(z)
        y2 = self.s2(F.avg_pool1d(z.unsqueeze(1), kernel_size=2, stride=2).squeeze(1))
        y4 = self.s4(F.avg_pool1d(z.unsqueeze(1), kernel_size=4, stride=4).squeeze(1))
        w = torch.softmax(self.mix, dim=0)
        y = y1 * w[0] + y2 * w[1] + y4 * w[2]
        return y * std + mean


class FreTS(nn.Module):
    """Real/imag frequency MLP mapped directly to the horizon."""

    def __init__(self, lookback=rc.LOOKBACK, horizon=rc.HORIZON, hidden=512):
        super().__init__()
        nfreq = lookback // 2 + 1
        self.real = nn.Linear(nfreq, hidden)
        self.imag = nn.Linear(nfreq, hidden)
        self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, horizon))

    def forward(self, x):
        z, mean, std = _revin_norm(x)
        spec = torch.fft.rfft(z, dim=-1)
        h = torch.cat([self.real(spec.real), self.imag(spec.imag)], dim=-1)
        return self.head(h) * std + mean


class PatchTST(nn.Module):
    """Channel-independent patch Transformer trained from scratch. Not Granite PatchTST-FM."""

    def __init__(self, lookback=rc.LOOKBACK, horizon=rc.HORIZON, patch=16, d_model=256, n_heads=8, n_layers=4, dropout=0.1):
        super().__init__()
        if lookback % patch != 0:
            raise ValueError(lookback)
        self.patch = patch
        self.n_patches = lookback // patch
        self.embed = nn.Linear(patch, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_model * 4, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Linear(self.n_patches * d_model, horizon)

    def forward(self, x):
        z, mean, std = _revin_norm(x)
        patches = z.reshape(z.shape[0], self.n_patches, self.patch)
        h = self.encoder(self.embed(patches) + self.pos)
        y = self.head(h.reshape(z.shape[0], -1))
        return y * std + mean


def build(name: str) -> nn.Module:
    if name == "tide":
        return TiDE()
    if name == "timemixer":
        return TimeMixer()
    if name == "frets":
        return FreTS()
    if name == "patchtst":
        return PatchTST()
    raise ValueError(name)


SCRATCH_MODELS = ("tide", "timemixer", "frets", "patchtst")
