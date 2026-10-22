"""Lag-Llama zero-shot. Short native forecasts are rolled forward to 289 steps."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import round_common as rc

REPO = "time-series-foundation-models/Lag-Llama"
CKPT_NAME = "lag-llama.ckpt"
CONTEXT = 128
NATIVE = 32
_PREDICTOR = None


def _prepare_imports():
    import sys
    import types

    vendor = rc.ROOT / "vendor" / "lag-llama"
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    if "gluonts.torch.modules.loss" not in sys.modules:
        loss_mod = types.ModuleType("gluonts.torch.modules.loss")

        class DistributionLoss:
            def __call__(self, *args, **kwargs):
                raise NotImplementedError

        class NegativeLogLikelihood(DistributionLoss):
            def __init__(self, beta: float = 0.0):
                self.beta = beta

        loss_mod.DistributionLoss = DistributionLoss
        loss_mod.NegativeLogLikelihood = NegativeLogLikelihood
        sys.modules["gluonts.torch.modules.loss"] = loss_mod


def _predictor():
    global _PREDICTOR
    if _PREDICTOR is not None:
        return _PREDICTOR
    _prepare_imports()
    import torch

    original_load = torch.load

    def trusted_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_load(*args, **kwargs)

    torch.load = trusted_load
    from gluonts.dataset.common import ListDataset
    from huggingface_hub import hf_hub_download
    from lag_llama.gluon.estimator import LagLlamaEstimator

    path = hf_hub_download(REPO, CKPT_NAME)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = ckpt["hyper_parameters"]["model_kwargs"]
    estimator = LagLlamaEstimator(
        ckpt_path=path,
        prediction_length=NATIVE,
        context_length=CONTEXT,
        input_size=args["input_size"],
        n_layer=args["n_layer"],
        n_embd_per_head=args["n_embd_per_head"],
        n_head=args["n_head"],
        scaling=args["scaling"],
        time_feat=args["time_feat"],
        rope_scaling=None,
        batch_size=32,
        num_parallel_samples=16,
        device=torch.device("cuda"),
    )
    module = estimator.create_lightning_module()
    module.eval()
    transform = estimator.create_transformation()
    _PREDICTOR = (estimator.create_predictor(transform, module), ListDataset)
    return _PREDICTOR


def _one_step(history: np.ndarray, start: pd.Timestamp) -> np.ndarray:
    predictor, list_dataset = _predictor()
    frame = [
        {"start": start, "target": history[-CONTEXT:, c].astype(np.float32)}
        for c in range(history.shape[1])
    ]
    dataset = list_dataset(frame, freq="5min")
    forecasts = list(predictor.predict(dataset))
    step = np.stack([np.asarray(item.median, dtype=np.float64)[:NATIVE] for item in forecasts], axis=1)
    if step.shape != (NATIVE, 217):
        raise RuntimeError(f"bad lag-llama step {step.shape}")
    return np.maximum(step, 0.0)


def _roll(history: np.ndarray, origin: int) -> np.ndarray:
    start = pd.Timestamp("2024-11-30 23:00") + pd.Timedelta(minutes=5 * (origin - history.shape[0]))
    pieces = []
    current = history.astype(np.float64)
    remain = rc.HORIZON
    while remain > 0:
        step = _one_step(current, start)
        take = min(NATIVE, remain)
        pieces.append(step[:take])
        current = np.concatenate([current, step[:take]], axis=0)
        start = start + pd.Timedelta(minutes=5 * take)
        remain -= take
    arr = np.concatenate(pieces, axis=0)
    if arr.shape != (rc.HORIZON, 217) or not np.isfinite(arr).all():
        raise RuntimeError(f"bad lag-llama forecast {arr.shape}")
    return arr


def run(origins=None):
    origins = list(origins or rc.TRAIN_ORIGINS)
    values = rc.dataset().values
    errors = {}
    for origin in origins:
        path = rc.pred_path("foundation", "lagllama", origin)
        meta = path.with_suffix(".json")
        if path.exists() and meta.exists():
            print("SKIP lagllama", origin, flush=True)
            continue
        t0 = time.perf_counter()
        try:
            history = np.asarray(values[max(0, origin - CONTEXT) : origin], dtype=np.float64)
            arr = _roll(history, origin)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, arr)
            rc.write(
                meta,
                {
                    "name": "lagllama",
                    "origin": origin,
                    "model": REPO,
                    "context": CONTEXT,
                    "native": NATIVE,
                    "seconds": time.perf_counter() - t0,
                    "sha256": rc.sha(path),
                },
            )
            print("LAGLLAMA", origin, "sec", round(time.perf_counter() - t0, 1), flush=True)
        except Exception as exc:
            errors[str(origin)] = str(exc)
            print("LAGLLAMA_FAIL", origin, exc, flush=True)
            rc.write(rc.ROOT / "runs" / "lagllama_errors.json", errors)
            break
    return errors
