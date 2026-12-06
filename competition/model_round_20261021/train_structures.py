"""Self-trained structure baselines: DLinear, N-HiTS-inspired, iTransformer-lite.

CPU-friendly shared-weight models on competition prefixes only (no external teachers).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import round_common as rc
from fuse_alpha import fuse_track

ROOT = Path(__file__).resolve().parent
DEVICE = "cpu"
SEEDS = [42]
UPDATES = 300
LOOKBACK = 288


class DLinear(nn.Module):
    def __init__(self, lookback=LOOKBACK, horizon=rc.HORIZON):
        super().__init__()
        self.season = nn.Linear(lookback, horizon)
        self.trend = nn.Linear(lookback, horizon)
        k = 25
        self.register_buffer("avg", torch.ones(1, 1, k) / k)

    def forward(self, x):
        # x: (B, lookback)
        t = F.pad(x.unsqueeze(1), (12, 12), mode="replicate")
        trend = F.conv1d(t, self.avg).squeeze(1)
        season = x - trend
        return self.season(season) + self.trend(trend)


class NHITSBlock(nn.Module):
    def __init__(self, lookback, horizon, hidden=128, pool=1):
        super().__init__()
        self.pool = pool
        self.mlp = nn.Sequential(
            nn.Linear(lookback // pool, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x):
        if self.pool > 1:
            x = F.avg_pool1d(x.unsqueeze(1), self.pool).squeeze(1)
        return self.mlp(x)


class NHITS(nn.Module):
    def __init__(self, lookback=LOOKBACK, horizon=rc.HORIZON):
        super().__init__()
        self.blocks = nn.ModuleList(
            [NHITSBlock(lookback, horizon, pool=p) for p in (1, 2, 4)]
        )

    def forward(self, x):
        y = 0
        for b in self.blocks:
            y = y + b(x)
        return y / len(self.blocks)


class iTransformerLite(nn.Module):
    """Cell-as-token attention over recent window (shared); lightweight CPU variant."""

    def __init__(self, lookback=LOOKBACK, horizon=rc.HORIZON, d=64, n_heads=4):
        super().__init__()
        self.proj = nn.Linear(lookback, d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.head = nn.Linear(d, horizon)

    def forward(self, x):
        # x: (B, C, lookback) — here B=1 windows, C=217
        h = self.proj(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm1(h + a)
        h = self.norm2(h + self.ff(h))
        return self.head(h)  # (B, C, horizon)


def _encode(history):
    return np.log1p(history).astype(np.float32)


def _decode(pred):
    return np.maximum(np.expm1(pred), 0.0)


def build_model(name: str):
    if name == "dlinear":
        return DLinear()
    if name == "nhits":
        return NHITS()
    if name == "itransformer":
        return iTransformerLite()
    raise ValueError(name)


def train_univariate(name: str, origin: int, seed: int = 42):
    out = ROOT / f"runs/structures/{name}/seed{seed}/{origin}"
    pred_path = out / "prediction.npy"
    if pred_path.exists() and (out / "complete.json").exists():
        return rc.read(out / "complete.json")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = rc.Data()
    raw = data.values[:origin].copy()
    enc = _encode(raw)
    model = build_model(name).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # sliding windows with full labels
    starts = list(range(LOOKBACK, origin - rc.HORIZON, 6))
    if not starts:
        starts = [LOOKBACK] if origin > LOOKBACK + 10 else []
    start_t = time.perf_counter()
    model.train()
    for step in range(1, UPDATES + 1):
        if name == "itransformer":
            # one random cutoff with partial mask
            cut = int(np.random.choice(starts)) if starts else LOOKBACK
            x = torch.tensor(enc[cut - LOOKBACK : cut].T[None], device=DEVICE)  # (1,217,L)
            y = torch.tensor(enc[cut : cut + rc.HORIZON].T[None], device=DEVICE)
            mask = torch.ones_like(y)
            if cut + rc.HORIZON > origin:
                continue
            pred = model(x)
            loss = ((pred - y).abs() * mask).mean()
        else:
            if not starts:
                break
            batch_idx = np.random.choice(starts, size=min(8, len(starts)), replace=True)
            xs, ys = [], []
            for s in batch_idx:
                # train per-cell by stacking cells as batch
                xs.append(enc[s - LOOKBACK : s].T)  # (217, L)
                ys.append(enc[s : s + rc.HORIZON].T)
            x = torch.tensor(np.concatenate(xs), device=DEVICE)
            y = torch.tensor(np.concatenate(ys), device=DEVICE)
            pred = model(x)
            loss = (pred - y).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        if name == "itransformer":
            x = torch.tensor(enc[-LOOKBACK:].T[None], device=DEVICE)
            pred = model(x).squeeze(0).cpu().numpy().T  # (289,217)
        else:
            x = torch.tensor(enc[-LOOKBACK:].T, device=DEVICE)
            pred = model(x).cpu().numpy().T
    arr = _decode(pred)
    assert arr.shape == (rc.HORIZON, 217)
    np.save(pred_path, arr)
    meta = {
        "name": name,
        "origin": origin,
        "seed": seed,
        "updates": UPDATES,
        "seconds": time.perf_counter() - start_t,
        "params": int(sum(p.numel() for p in model.parameters())),
        "sha256": rc.sha(pred_path),
    }
    rc.write(out / "complete.json", meta)
    torch.save(model.state_dict(), out / "model.pt")
    print("TRAIN", name, origin, "params", meta["params"], "sec", round(meta["seconds"], 1), flush=True)
    return meta


def register():
    path = ROOT / "protocol_structures.json"
    assert not path.exists()
    rc.write(
        path,
        {
            "created_unix": time.time(),
            "track": "dlinear_nhits_itransformer",
            "models": ["dlinear", "nhits", "itransformer"],
            "updates": UPDATES,
            "lookback": LOOKBACK,
            "dev": rc.DEV,
            "device": DEVICE,
            "status": rc.status_snapshot(),
        },
    )
    print("REGISTERED structures", flush=True)


def run():
    assert (ROOT / "protocol_structures.json").exists()
    names = ["dlinear", "nhits", "itransformer"]
    for name in names:
        for origin in rc.DEV:
            train_univariate(name, origin, seed=42)

    def loader(name, origin):
        return np.load(ROOT / f"runs/structures/{name}/seed42/{origin}/prediction.npy")

    fuse_track("structures", loader, names)
    # also score vs seasonal for pure research
    data = rc.Data()
    rows = []
    for name in names:
        folds = []
        for origin in rc.DEV:
            pred = loader(name, origin)
            y = data.values[origin : origin + rc.HORIZON]
            seasonal = rc.seasonal_geometric(data.values[:origin], origin)
            folds.append({"origin": origin, **rc.report_vs_reference(y, pred, seasonal)})
        rows.append({"name": name, **rc.aggregate_dev(folds)})
    rc.write(ROOT / "runs/structures/vs_seasonal.json", rows)
    print("VS_SEASONAL", [{k: r[k] for k in ("name", "mean_gain_percent", "metric_wins")} for r in rows], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["register", "train"])
    a = p.parse_args()
    if a.command == "register":
        register()
    else:
        run()
