"""Timestral-209M zero-shot. The release is inference-only, and 289 steps fit in one pass."""
from __future__ import annotations

import sys
import time

import numpy as np

import round_common as rc

MODEL_ID = "mistralai/Timestral-209M"
_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        src = rc.ROOT / "vendor" / "timestral" / "src"
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from timestral import TimestralForecaster

        _MODEL = TimestralForecaster.from_pretrained(MODEL_ID, device="cuda")
        if not _MODEL.supports_known_covariates:
            raise RuntimeError("Timestral-209M checkpoint cannot use known calendar covariates")
    return _MODEL


def _calendar(origin: int) -> np.ndarray:
    ts = rc.dataset().timestamps[: origin + rc.HORIZON]
    hour = (ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0) * (2 * np.pi / 24.0)
    dow = ts.dayofweek.to_numpy().astype(np.float64) * (2 * np.pi / 7.0)
    rows = np.stack([np.sin(hour), np.cos(hour), np.sin(dow), np.cos(dow)], axis=0)
    return rows[None].astype(np.float32)


def predict_origin(origin: int) -> np.ndarray:
    ctx = rc.dataset().values[:origin].T[None].astype(np.float32)
    out = _model().forecast(ctx, prediction_length=rc.HORIZON, known_covariates=_calendar(origin))
    pred = np.maximum(out.median[0].detach().cpu().numpy().T.astype(np.float64), 0.0)
    if pred.shape != (rc.HORIZON, 217) or not np.isfinite(pred).all():
        raise RuntimeError(f"bad timestral forecast {pred.shape}")
    return pred


def run():
    rc.ROOT.joinpath("runs", "foundation", "timestral").mkdir(parents=True, exist_ok=True)
    model = _model()
    for origin in rc.TRAIN_ORIGINS:
        npy = rc.pred_path("foundation", "timestral", origin)
        meta = npy.with_suffix(".json")
        if npy.exists() and meta.exists():
            print("SKIP timestral", origin, flush=True)
            continue
        t0 = time.perf_counter()
        pred = predict_origin(origin)
        np.save(npy, pred)
        rc.write(
            meta,
            {
                "name": "timestral",
                "origin": origin,
                "model_id": MODEL_ID,
                "params": int(sum(p.numel() for p in model.model.parameters())),
                "context": int(origin),
                "horizon": rc.HORIZON,
                "known_covariates": ["sin_hour", "cos_hour", "sin_dow", "cos_dow"],
                "seconds": round(time.perf_counter() - t0, 3),
            },
        )
        print("TIMESTRAL", origin, "sec", round(time.perf_counter() - t0, 1), flush=True)
