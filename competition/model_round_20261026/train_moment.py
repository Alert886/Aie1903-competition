"""Fine-tune the MOMENT-1-small forecasting head. Encoder stays frozen.

Native context is 512 and the head is trained for 64 steps, then rolled to 289.
Each origin reloads the public checkpoint, so a later origin cannot leak backward.
"""
from __future__ import annotations

import time

import numpy as np
import torch

import round_common as rc

MODEL_ID = "AutonLab/MOMENT-1-small"
CONTEXT = 512
NATIVE = 64
STEPS = 300
BATCH = 32
LR = 1e-4
MODES = ("moment_zeroshot", "moment_head")


def _load():
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(
        MODEL_ID,
        model_kwargs={
            "task_name": "forecasting",
            "forecast_horizon": NATIVE,
            "head_dropout": 0.1,
            "weight_decay": 0,
            "freeze_encoder": True,
            "freeze_embedder": True,
            "freeze_head": False,
        },
    )
    model.init()
    model.to("cuda")
    return model


def _forecast_forward(model, context: torch.Tensor) -> torch.Tensor:
    try:
        out = model(x_enc=context)
    except TypeError:
        out = model(context)
    forecast = out.forecast if hasattr(out, "forecast") else out
    return forecast


def _roll(model, history: np.ndarray) -> np.ndarray:
    """history: (origin, 217) raw counts. Returns (289, 217)."""
    device = next(model.parameters()).device
    series = [history[:, c].astype(np.float32) for c in range(217)]
    chunks = []
    remain = rc.HORIZON
    step = 0
    while remain > 0:
        take = min(NATIVE, remain)
        pred = np.empty((217, take), dtype=np.float32)
        for start in range(0, 217, 32):
            batch = []
            for col in series[start : start + 32]:
                ctx = col[-CONTEXT:]
                if len(ctx) < CONTEXT:
                    ctx = np.pad(ctx, (CONTEXT - len(ctx), 0), mode="edge")
                batch.append(ctx)
            x = torch.tensor(np.stack(batch)[:, None, :], device=device)
            with torch.no_grad():
                piece = _forecast_forward(model, x)[:, 0, :take].detach().cpu().numpy()
            pred[start : start + len(batch)] = piece
        pred = np.maximum(pred, 0.0)
        for c in range(217):
            series[c] = np.concatenate([series[c], pred[c]])
        chunks.append(pred.T)
        remain -= take
        step += 1
        if step > 8:
            raise RuntimeError("roll did not finish")
    arr = np.concatenate(chunks, axis=0).astype(np.float64)
    if arr.shape != (rc.HORIZON, 217) or not np.isfinite(arr).all():
        raise RuntimeError(f"bad moment forecast {arr.shape}")
    return arr


def _finetune(model, history: np.ndarray, origin: int):
    head_params = [p for p in model.parameters() if p.requires_grad]
    if not head_params:
        raise RuntimeError("MOMENT head has no trainable parameters")
    opt = torch.optim.AdamW(head_params, lr=LR)
    rng = np.random.default_rng(42 + origin)
    latest = origin - NATIVE
    if latest < CONTEXT:
        raise RuntimeError(f"origin {origin} shorter than MOMENT context")
    device = next(model.parameters()).device
    model.train()
    last = None
    for step in range(1, STEPS + 1):
        ends = rng.integers(CONTEXT, latest + 1, size=BATCH)
        cells = rng.integers(0, 217, size=BATCH)
        xs, ys = [], []
        for end, cell in zip(ends, cells):
            xs.append(history[end - CONTEXT : end, cell])
            ys.append(history[end : end + NATIVE, cell])
        context = torch.tensor(np.stack(xs)[:, None, :], dtype=torch.float32, device=device)
        target = torch.tensor(np.stack(ys)[:, None, :], dtype=torch.float32, device=device)
        pred = _forecast_forward(model, context)
        loss = (pred - target).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        opt.step()
        last = float(loss.detach())
        if step % 100 == 0 or step == 1:
            print(f"MOMENT head {origin} {step}/{STEPS} loss {last:.5f}", flush=True)
    model.eval()
    return last


def _run_mode(mode: str, origin: int, history: np.ndarray):
    path = rc.pred_path("foundation", mode, origin)
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        print("SKIP", mode, origin, flush=True)
        return
    t0 = time.perf_counter()
    model = _load()
    last_loss = None
    if mode == "moment_head":
        last_loss = _finetune(model, history, origin)
    elif mode != "moment_zeroshot":
        raise ValueError(mode)
    model.eval()
    arr = _roll(model, history)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    rc.write(
        meta_path,
        {
            "name": mode,
            "origin": origin,
            "model_id": MODEL_ID,
            "seconds": time.perf_counter() - t0,
            "last_loss": last_loss,
            "sha256": rc.sha(path),
        },
    )
    print("MOMENT", mode, origin, "sec", round(time.perf_counter() - t0, 1), flush=True)
    del model
    torch.cuda.empty_cache()


def run(origins=None):
    origins = list(origins or rc.TRAIN_ORIGINS)
    values = rc.dataset().values
    errors = {}
    for origin in origins:
        history = np.asarray(values[:origin], dtype=np.float64)
        for mode in MODES:
            try:
                _run_mode(mode, origin, history)
            except Exception as exc:
                errors[f"{mode}:{origin}"] = str(exc)
                print("MOMENT_FAIL", mode, origin, exc, flush=True)
                torch.cuda.empty_cache()
    if errors:
        rc.write(rc.ROOT / "runs" / "moment_errors.json", errors)
    return errors
