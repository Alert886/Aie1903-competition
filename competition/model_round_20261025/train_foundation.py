"""Chronos-Bolt fine-tunes. This family was not trained in earlier rounds.

Chronos-2 and TimesFM were already used, so they are not repeated here.
Bolt's native horizon is 64; predict() rolls that forward to 289.
"""
from __future__ import annotations

import time

import numpy as np
import torch

import round_common as rc

MODEL_ID = "amazon/chronos-bolt-small"
CONTEXT = 512
NATIVE = 64
HEAD_STEPS = 500
FULL_STEPS = 500
BATCH = 16
LR_HEAD = 1e-4
LR_FULL = 1e-5
MODES = ("bolt_zeroshot", "bolt_head", "bolt_full")


def _load():
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained(MODEL_ID, device_map="cuda", torch_dtype=torch.float32)
    pipe.model.train()
    return pipe


def _median_index(quantiles) -> int:
    q = [float(v) for v in quantiles]
    return int(np.argmin([abs(v - 0.5) for v in q]))


def _predict_all(pipe, history: np.ndarray) -> np.ndarray:
    mid = _median_index(pipe.quantiles)
    cols = []
    # Recursive 289-step forecasts expand the batch by the quantile count.
    chunk = 8
    for start in range(0, 217, chunk):
        series = [torch.tensor(history[:, c], dtype=torch.float32) for c in range(start, min(217, start + chunk))]
        with torch.no_grad():
            pred = pipe.predict(series, prediction_length=rc.HORIZON)
        point = pred[:, mid, : rc.HORIZON].detach().cpu().numpy()
        cols.append(point)
        del pred
        torch.cuda.empty_cache()
    arr = np.concatenate(cols, axis=0).T
    arr = np.maximum(arr, 0.0).astype(np.float64)
    if arr.shape != (rc.HORIZON, 217) or not np.isfinite(arr).all():
        raise RuntimeError(f"bad bolt forecast {arr.shape}")
    return arr


def _sample_batch(history: np.ndarray, batch: int, rng: np.random.Generator):
    n = history.shape[0]
    ctxs, tgts = [], []
    latest = n - NATIVE
    earliest = min(CONTEXT, latest)
    for _ in range(batch):
        cell = int(rng.integers(0, history.shape[1]))
        end = int(rng.integers(earliest, latest + 1))
        ctx = history[max(0, end - CONTEXT) : end, cell]
        tgt = history[end : end + NATIVE, cell]
        ctxs.append(ctx.astype(np.float32))
        tgts.append(tgt.astype(np.float32))
    width = max(len(c) for c in ctxs)
    packed = np.full((batch, width), np.nan, dtype=np.float32)
    for i, ctx in enumerate(ctxs):
        packed[i, -len(ctx) :] = ctx
    target = np.stack(tgts).astype(np.float32)
    return packed, target


def _loss_from_model(model, context, target):
    try:
        out = model(context=context, target=target)
        if getattr(out, "loss", None) is not None:
            return out.loss
    except TypeError:
        out = model(context=context)
    pred = out.quantile_preds
    quantiles = torch.tensor(model.config.chronos_config["quantiles"], device=pred.device, dtype=pred.dtype)
    err = target.unsqueeze(1) - pred
    q = quantiles.view(1, -1, 1)
    return torch.maximum(q * err, (q - 1) * err).mean()


def _finetune(pipe, history: np.ndarray, mode: str, steps: int):
    model = pipe.model
    if mode == "bolt_head":
        for p in model.parameters():
            p.requires_grad_(False)
        for module_name in ("output_patch_embedding",):
            module = getattr(model, module_name, None)
            if module is None:
                raise AttributeError("Chronos-Bolt has no output_patch_embedding")
            for p in module.parameters():
                p.requires_grad_(True)
        lr = LR_HEAD
    elif mode == "bolt_full":
        for p in model.parameters():
            p.requires_grad_(True)
        lr = LR_FULL
    else:
        raise ValueError(mode)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(42 + history.shape[0] + (0 if mode == "bolt_head" else 17))
    model.train()
    device = next(model.parameters()).device
    last = None
    for step in range(1, steps + 1):
        ctx_np, tgt_np = _sample_batch(history, BATCH, rng)
        context = torch.tensor(ctx_np, device=device)
        target = torch.tensor(tgt_np, device=device)
        loss = _loss_from_model(model, context, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last = float(loss.detach())
        if step % 100 == 0 or step == 1:
            print(f"BOLT {mode} step {step}/{steps} loss {last:.5f}", flush=True)
    model.eval()
    return last


def _run_mode(mode: str, origin: int, history: np.ndarray):
    path = rc.pred_path("foundation", mode, origin)
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        print("SKIP", mode, origin, flush=True)
        return
    t0 = time.perf_counter()
    pipe = _load()
    last_loss = None
    if mode == "bolt_head":
        last_loss = _finetune(pipe, history, mode, HEAD_STEPS)
    elif mode == "bolt_full":
        last_loss = _finetune(pipe, history, mode, FULL_STEPS)
    elif mode != "bolt_zeroshot":
        raise ValueError(mode)
    arr = _predict_all(pipe, history)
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
    print("FOUNDATION", mode, origin, "sec", round(time.perf_counter() - t0, 1), flush=True)
    del pipe
    torch.cuda.empty_cache()


def run(origins=None):
    origins = list(origins or rc.TRAIN_ORIGINS)
    data = rc.dataset().values
    errors = {}
    for origin in origins:
        history = np.asarray(data[:origin], dtype=np.float64)
        for mode in MODES:
            try:
                _run_mode(mode, origin, history)
            except Exception as exc:
                errors[f"{mode}:{origin}"] = str(exc)
                print("FOUNDATION_FAIL", mode, origin, exc, flush=True)
                torch.cuda.empty_cache()
    if errors:
        rc.write(rc.ROOT / "runs" / "foundation_errors.json", errors)
    return errors
