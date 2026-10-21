"""Train TimeXer and TFT on prefix windows only."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

import models
import round_common as rc

UPDATES = 4000
BATCH_WINDOWS = 4
LR = 3e-4
SEED = 42


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _windows(origin: int) -> np.ndarray:
    starts = np.arange(rc.LOOKBACK, origin - rc.HORIZON + 1)
    if len(starts) < 1:
        raise RuntimeError(f"no windows at origin {origin}")
    return starts


def train_one(name: str, origin: int, updates: int = UPDATES):
    out_npy = rc.pred_path("scratch", name, origin)
    done = out_npy.with_suffix(".json")
    if out_npy.exists() and done.exists():
        print("SKIP", name, origin, flush=True)
        return rc.read(done)
    device = _device()
    torch.manual_seed(SEED + origin)
    np.random.seed(SEED + origin)
    raw = rc.dataset().values[:origin]
    enc = np.log1p(raw).astype(np.float32)
    cov = rc.calendar()
    starts = _windows(origin)
    model = models.build(name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates)
    t0 = time.perf_counter()
    model.train()
    last_loss = None
    for step in range(1, updates + 1):
        choose = np.random.choice(starts, size=min(BATCH_WINDOWS, len(starts)), replace=True)
        xs, ys, fs = [], [], []
        for s in choose:
            xs.append(enc[s - rc.LOOKBACK : s].T)
            ys.append(enc[s : s + rc.HORIZON].T)
            fs.append(np.broadcast_to(cov[s : s + rc.HORIZON], (217, rc.HORIZON, 4)))
        x = torch.tensor(np.concatenate(xs), device=device)
        y = torch.tensor(np.concatenate(ys), device=device)
        future = torch.tensor(np.concatenate(fs), device=device)
        pred = model(x, future)
        loss = (pred - y).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.detach())
        if step % 1000 == 0 or step == 1:
            print(f"STEP {name} {origin} {step}/{updates} loss {last_loss:.5f}", flush=True)
    model.eval()
    with torch.no_grad():
        x = torch.tensor(enc[-rc.LOOKBACK :].T, device=device)
        future = torch.tensor(np.broadcast_to(cov[origin : origin + rc.HORIZON], (217, rc.HORIZON, 4)).copy(), device=device)
        pred = model(x, future).detach().cpu().numpy().T
    arr = np.maximum(np.expm1(pred), 0.0).astype(np.float64)
    if arr.shape != (rc.HORIZON, 217) or not np.isfinite(arr).all():
        raise RuntimeError(f"bad prediction {name} {origin}")
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, arr)
    meta = {
        "name": name,
        "origin": origin,
        "updates": updates,
        "seconds": time.perf_counter() - t0,
        "params": int(sum(p.numel() for p in model.parameters())),
        "last_loss": last_loss,
        "device": str(device),
        "sha256": rc.sha(out_npy),
    }
    rc.write(done, meta)
    print("TRAIN", name, origin, "params", meta["params"], "sec", round(meta["seconds"], 1), flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def run(updates: int = UPDATES, origins=None, names=None):
    origins = list(origins or rc.TRAIN_ORIGINS)
    names = list(names or models.SCRATCH_MODELS)
    errors = {}
    for name in names:
        for origin in origins:
            try:
                train_one(name, origin, updates=updates)
            except Exception as exc:
                errors[f"{name}:{origin}"] = str(exc)
                print("SCRATCH_FAIL", name, origin, exc, flush=True)
    if errors:
        rc.write(rc.ROOT / "runs" / "scratch_errors.json", errors)
    return errors
