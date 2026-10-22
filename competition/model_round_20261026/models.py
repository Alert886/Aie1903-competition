"""TimeXer and TFT. Both read the known future calendar; neither was trained here before."""
from __future__ import annotations

import torch
from torch import nn

import round_common as rc


def _revin(x: torch.Tensor):
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True).clamp_min(1e-5)
    return (x - mean) / std, mean, std


class TimeXer(nn.Module):
    """Endogenous patches cross-attend to future calendar tokens, then forecast."""

    def __init__(self, lookback=rc.LOOKBACK, horizon=rc.HORIZON, patch=16, d_model=128, n_heads=4, n_layers=2, dropout=0.1):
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
        self.exog = nn.Linear(4, d_model)
        self.cross = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x, future_cov):
        z, mean, std = _revin(x)
        patches = z.reshape(z.shape[0], self.n_patches, self.patch)
        history = self.encoder(self.embed(patches) + self.pos)
        query = self.exog(future_cov)
        mixed, _ = self.cross(query, history, history, need_weights=False)
        y = self.head(self.norm(query + mixed)).squeeze(-1)
        return y * std + mean


class TFT(nn.Module):
    """LSTM encoder on the past, decoder stepped by known future calendar."""

    def __init__(self, lookback=rc.LOOKBACK, d_model=128, n_layers=2, dropout=0.1):
        super().__init__()
        self.past = nn.Linear(1, d_model)
        self.future = nn.Linear(4, d_model)
        self.encoder = nn.LSTM(d_model, d_model, n_layers, batch_first=True, dropout=dropout)
        self.decoder = nn.LSTM(d_model, d_model, n_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(self, x, future_cov):
        z, mean, std = _revin(x)
        _, state = self.encoder(self.past(z.unsqueeze(-1)))
        decoded, _ = self.decoder(self.future(future_cov), state)
        y = self.head(decoded).squeeze(-1)
        return y * std + mean


def build(name: str) -> nn.Module:
    if name == "timexer":
        return TimeXer()
    if name == "tft":
        return TFT()
    raise ValueError(name)


SCRATCH_MODELS = ("timexer", "tft")
