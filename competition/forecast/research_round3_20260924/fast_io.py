"""Lower-overhead input/output conversion, retaining the original model semantics.

Real-model prediction equivalence MUST be tested on the 5090 before adoption.
No multivariate target matrix is passed to Chronos: each cell is a separate task.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def clock_values(timestamps):
    ts = pd.DatetimeIndex(timestamps)
    slots = ts.hour.to_numpy() * 12 + ts.minute.to_numpy() // 5
    angle = 2 * np.pi * slots / 288
    return {"sin_tod": np.sin(angle), "cos_tod": np.cos(angle)}


def chronos_inputs(history, history_ts, future_ts):
    values = np.asarray(history)
    if values.ndim != 2 or len(history_ts) != len(values):
        raise ValueError("history and timestamps differ")
    past, future = clock_values(history_ts), clock_values(future_ts)
    return [{"target": values[:, c], "past_covariates": dict(past), "future_covariates": dict(future)}
            for c in range(values.shape[1])]


def quantiles_to_matrix(quantiles, horizon, n_quantiles):
    out = []
    for item in quantiles:
        a = item.detach().cpu().numpy() if hasattr(item, "detach") else np.asarray(item)
        if a.shape != (1, horizon, n_quantiles):
            raise ValueError(f"unexpected univariate quantile shape: {a.shape}")
        out.append(a[0])
    if not out:
        raise ValueError("empty prediction list")
    arr = np.stack(out, axis=1).astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite predictions")
    return np.clip(arr, 0, None)


def predict_chronos_array(pipeline, history, history_ts, future_ts, quantile_levels=(0.4, 0.5)):
    inputs = chronos_inputs(history, history_ts, future_ts)
    pieces = []
    # Retain the existing seven explicit groups and all inference switches.
    for start in range(0, len(inputs), 32):
        q, _point_named_mean = pipeline.predict_quantiles(
            inputs[start:start + 32], prediction_length=len(future_ts), quantile_levels=list(quantile_levels),
            batch_size=96, context_length=2048, cross_learning=False)
        # Chronos currently calls its median output "mean"; do not mistake it for E[Y].
        pieces.append(quantiles_to_matrix(q, len(future_ts), len(quantile_levels)))
    return np.concatenate(pieces, axis=1)


def vectorized_history_cube(values, target_index, origin):
    values = np.asarray(values)
    targets = np.asarray(target_index, dtype=int)
    first_lag = np.maximum(1, (targets - origin) // 288 + 1)
    nearest = targets - 288 * first_lag
    layers = int(np.max(np.maximum(nearest // 288 + 1, 0), initial=0))
    if not layers:
        raise ValueError("no observed same-clock history")
    sources = nearest[None, :] - 288 * np.arange(layers)[:, None]
    valid = sources >= 0
    output = values[np.maximum(sources, 0)].astype(np.float64, copy=True)
    output[~valid] = np.nan
    return output
