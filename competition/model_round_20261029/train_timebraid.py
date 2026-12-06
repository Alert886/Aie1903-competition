"""TimeBraid-2.5B zero-shot. One cell at a time, 289 steps in one forecast."""
from __future__ import annotations

import time

import numpy as np
import torch

import round_common as rc

MODEL_ID = "XinyueWangg/TimeBraid-2.5B"
CONTEXT = 512
NATIVE = 289
_PACK = None


def _install_attention_shim():
    """TimeBraid calls FlashAttention. This GPU build has no flash-attn wheel, so use SDPA."""
    import importlib.machinery
    import sys
    import types

    import torch.nn.functional as F

    def _attend(q_lhd, k_lhd, v_lhd, scale, causal):
        query = q_lhd.transpose(0, 1).unsqueeze(0)
        key = k_lhd.transpose(0, 1).unsqueeze(0)
        value = v_lhd.transpose(0, 1).unsqueeze(0)
        if query.shape[1] != key.shape[1]:
            repeat = query.shape[1] // key.shape[1]
            key = key.repeat_interleave(repeat, dim=1)
            value = value.repeat_interleave(repeat, dim=1)
        mask = None
        if causal:
            length_q = query.shape[2]
            length_k = key.shape[2]
            q_idx = (length_k - length_q) + torch.arange(length_q, device=query.device)
            k_idx = torch.arange(length_k, device=query.device)
            mask = k_idx.unsqueeze(0) <= q_idx.unsqueeze(1)
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=scale
        )
        return out.squeeze(0).transpose(0, 1).contiguous()

    def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
        del max_seqlen_q, max_seqlen_k, dropout_p, kwargs
        pieces = []
        q_bounds = cu_seqlens_q.detach().to(device="cpu", dtype=torch.long).tolist()
        k_bounds = cu_seqlens_k.detach().to(device="cpu", dtype=torch.long).tolist()
        for start_q, end_q, start_k, end_k in zip(q_bounds[:-1], q_bounds[1:], k_bounds[:-1], k_bounds[1:]):
            pieces.append(_attend(q[start_q:end_q], k[start_k:end_k], v[start_k:end_k], softmax_scale, causal))
        return torch.cat(pieces, dim=0)

    def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, softmax_scale=None, causal=False, **kwargs):
        del kwargs
        outputs = []
        for index in range(q.shape[0]):
            old = int(cache_seqlens[index])
            if k is not None:
                new = k.shape[1]
                k_cache[index, old : old + new] = k[index]
                v_cache[index, old : old + new] = v[index]
                length = old + new
            else:
                length = old
            outputs.append(_attend(q[index], k_cache[index, :length], v_cache[index, :length], softmax_scale, causal))
        return torch.stack(outputs, dim=0)

    module = types.ModuleType("flash_attn")
    module.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
    module.flash_attn_varlen_func = flash_attn_varlen_func
    module.flash_attn_with_kvcache = flash_attn_with_kvcache
    sys.modules["flash_attn"] = module


def _load():
    global _PACK
    if _PACK is not None:
        return _PACK
    from transformers import AutoModelForCausalLM, AutoProcessor

    _install_attention_shim()
    try:
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, fix_mistral_regex=False)
    except TypeError:
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    last = None
    model = None
    used = None
    for attn in ("sdpa", "eager"):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                attn_implementation=attn,
                device_map={"": "cuda:0"},
            ).eval()
            used = attn
            break
        except Exception as exc:
            last = exc
            print("TIMEBRAID_ATTN_FAIL", attn, exc, flush=True)
    if model is None:
        raise RuntimeError(f"TimeBraid load failed: {last}")
    print("TIMEBRAID_ATTN", used, flush=True)
    _PACK = (processor, model, used)
    return _PACK


def _one(series: np.ndarray, horizon: int) -> np.ndarray:
    processor, model, _attn = _load()
    ctx = np.asarray(series[-CONTEXT:], dtype=np.float64)
    inputs = processor(
        messages=[
            {
                "role": "user",
                "content": f"The values are 5-minute traffic counts for one cell. Forecast the next {horizon} steps.",
            }
        ],
        timeseries=[ctx.tolist()],
        horizon=horizon,
        return_tensors="pt",
    )
    device_inputs = {key: value.to(model.device) if isinstance(value, torch.Tensor) else value for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**device_inputs, max_new_tokens=512, do_sample=False)
    result = processor.post_process_generation(output, model_inputs=inputs)
    values = result.get("timeseries", {}).get("values")
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape != (horizon,) or not np.isfinite(arr).all():
        raise RuntimeError(f"bad timebraid step {None if values is None else arr.shape}")
    return np.maximum(arr, 0.0)


def _roll(history: np.ndarray) -> np.ndarray:
    out = np.empty((rc.HORIZON, 217), dtype=np.float64)
    for cell in range(217):
        series = history[:, cell].astype(np.float64)
        chunks = []
        remain = rc.HORIZON
        while remain > 0:
            take = min(NATIVE, remain)
            step = _one(series, take)
            chunks.append(step)
            series = np.concatenate([series, step])
            remain -= take
        pred = np.concatenate(chunks)
        if pred.shape != (rc.HORIZON,):
            raise RuntimeError(f"bad timebraid cell {cell} {pred.shape}")
        out[:, cell] = pred
        if cell % 32 == 0:
            print("TIMEBRAID cell", cell, flush=True)
    return out


def run(origins=None):
    origins = list(origins or rc.TRAIN_ORIGINS)
    errors = {}
    try:
        _load()
    except Exception as exc:
        errors["load"] = str(exc)
        rc.ROOT.joinpath("runs").mkdir(parents=True, exist_ok=True)
        rc.write(rc.ROOT / "runs" / "timebraid_errors.json", errors)
        print("TIMEBRAID_FAIL load", exc, flush=True)
        return errors
    values = rc.dataset().values
    for origin in origins:
        path = rc.pred_path("foundation", "timebraid", origin)
        meta = path.with_suffix(".json")
        if path.exists() and meta.exists():
            print("SKIP timebraid", origin, flush=True)
            continue
        history = np.asarray(values[:origin], dtype=np.float64)
        t0 = time.perf_counter()
        try:
            arr = _roll(history)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, arr)
            rc.write(
                meta,
                {
                    "name": "timebraid",
                    "origin": origin,
                    "model_id": MODEL_ID,
                    "context": CONTEXT,
                    "native": NATIVE,
                    "attn": _PACK[2],
                    "seconds": round(time.perf_counter() - t0, 3),
                },
            )
            print("TIMEBRAID", origin, "sec", round(time.perf_counter() - t0, 1), flush=True)
        except Exception as exc:
            errors[str(origin)] = str(exc)
            print("TIMEBRAID_FAIL", origin, exc, flush=True)
            torch.cuda.empty_cache()
    if errors:
        rc.write(rc.ROOT / "runs" / "timebraid_errors.json", errors)
    return errors
