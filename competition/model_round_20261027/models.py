"""N-BEATS and TimesNet baselines. Neither architecture was trained in earlier rounds."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

import round_common as rc


def _revin(x: torch.Tensor):
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True).clamp_min(1e-5)
    return (x - mean) / std, mean, std


def _polynomial(length: int, degree: int) -> torch.Tensor:
    t = torch.linspace(0, 1, length)
    return torch.stack([t ** i for i in range(degree + 1)], dim=0)


def _fourier(length: int, harmonics: int) -> torch.Tensor:
    t = torch.linspace(0, 1, length)
    waves = []
    for k in range(1, harmonics + 1):
        waves.append(torch.cos(2 * math.pi * k * t))
        waves.append(torch.sin(2 * math.pi * k * t))
    return torch.stack(waves, dim=0)


class BasisBlock(nn.Module):
    def __init__(self, lookback: int, hidden: int, backcast: torch.Tensor, forecast: torch.Tensor):
        super().__init__()
        self.register_buffer("backcast_basis", backcast)
        self.register_buffer("forecast_basis", forecast)
        theta = backcast.shape[0]
        self.fc = nn.Sequential(
            nn.Linear(lookback, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, theta),
        )

    def forward(self, x):
        theta = self.fc(x)
        return theta @ self.backcast_basis, theta @ self.forecast_basis


class NBeats(nn.Module):
    """Interpretable N-BEATS: polynomial trend stack plus Fourier seasonality stack."""

    def __init__(self, lookback=rc.LOOKBACK, horizon=rc.HORIZON, hidden=512, trend_blocks=2, season_blocks=2, degree=2, harmonics=6):
        super().__init__()
        trend_b = _polynomial(lookback, degree)
        trend_f = _polynomial(horizon, degree)
        season_b = _fourier(lookback, harmonics)
        season_f = _fourier(horizon, harmonics)
        blocks = [BasisBlock(lookback, hidden, trend_b, trend_f) for _ in range(trend_blocks)]
        blocks += [BasisBlock(lookback, hidden, season_b, season_f) for _ in range(season_blocks)]
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        z, mean, std = _revin(x)
        residual = z
        forecast = torch.zeros(z.shape[0], self.blocks[0].forecast_basis.shape[1], device=z.device, dtype=z.dtype)
        for block in self.blocks:
            backcast, piece = block(residual)
            residual = residual - backcast
            forecast = forecast + piece
        return forecast * std + mean


class Inception(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.ops = nn.ModuleList([nn.Conv2d(channels, channels, kernel_size=k, padding=k // 2) for k in (1, 3, 5)])

    def forward(self, x):
        return sum(op(x) for op in self.ops) / len(self.ops)


class TimesNet(nn.Module):
    """TimesNet period folding. Top periods come from the batch spectrum, then a 2D inception mixes them."""

    def __init__(self, lookback=rc.LOOKBACK, horizon=rc.HORIZON, d_model=64, top_k=3, n_layers=2):
        super().__init__()
        self.lookback = lookback
        self.top_k = top_k
        self.embed = nn.Linear(1, d_model)
        self.mixers = nn.ModuleList([Inception(d_model) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.head = nn.Linear(lookback * d_model, horizon)

    def _fold(self, hidden, mixer):
        batch, length, _ = hidden.shape
        spectrum = torch.fft.rfft(hidden.detach().mean(-1), dim=1).abs().mean(0)
        spectrum[0] = 0
        k = min(self.top_k, int(spectrum.numel()) - 1)
        freqs = torch.topk(spectrum, k).indices
        mixed = torch.zeros_like(hidden)
        used = 0
        for freq in freqs.tolist():
            if freq <= 0:
                continue
            period = max(1, min(length, length // int(freq)))
            pad = (period - length % period) % period
            field = F.pad(hidden.transpose(1, 2), (0, pad))
            rows = field.shape[-1] // period
            field = mixer(field.reshape(batch, -1, rows, period))
            mixed = mixed + field.reshape(batch, -1, rows * period)[:, :, :length].transpose(1, 2)
            used += 1
        return hidden if used == 0 else mixed / used

    def forward(self, x):
        z, mean, std = _revin(x)
        hidden = self.embed(z.unsqueeze(-1))
        for mixer, norm in zip(self.mixers, self.norms):
            hidden = norm(hidden + self._fold(hidden, mixer))
        y = self.head(hidden.reshape(hidden.shape[0], -1))
        return y * std + mean


def build(name: str) -> nn.Module:
    if name == "nbeats":
        return NBeats()
    if name == "timesnet":
        return TimesNet()
    raise ValueError(name)


SCRATCH_MODELS = ("nbeats", "timesnet")
