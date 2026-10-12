"""Direct PreparedInput tensors matching predict_df's target/sin/cos order.

The dictionary API sorts covariate names, whereas predict_df preserves its
column order. Preserve tensor order too, to avoid GPU summation differences.
"""
from __future__ import annotations
import numpy as np
from fast_io import clock_values, quantiles_to_matrix


def prepared_inputs(history, history_ts, future_ts):
    import torch
    values = np.asarray(history)
    if values.ndim != 2 or len(history_ts) != len(values) or not np.isfinite(values).all():
        raise ValueError("invalid history")
    past, future = clock_values(history_ts), clock_values(future_ts)
    future_array = np.stack([np.full(len(future_ts), np.nan), future["sin_tod"], future["cos_tod"]]).astype(np.float32)
    inputs = []
    for col in range(values.shape[1]):
        context = np.stack([values[:, col], past["sin_tod"], past["cos_tod"]]).astype(np.float32)
        inputs.append({"context": torch.from_numpy(context), "future_covariates": torch.from_numpy(future_array.copy()),
                       "n_targets": 1, "n_covariates": 2, "n_future_covariates": 2})
    return inputs


def predict_chronos_exact(pipeline, history, history_ts, future_ts, quantile_levels=(.4, .5)):
    inputs = prepared_inputs(history, history_ts, future_ts)
    pieces = []
    for start in range(0, len(inputs), 32):
        quantiles, _ = pipeline.predict_quantiles(inputs[start:start+32], prediction_length=len(future_ts),
                        quantile_levels=list(quantile_levels), batch_size=96, context_length=2048, cross_learning=False)
        pieces.append(quantiles_to_matrix(quantiles, len(future_ts), len(quantile_levels)))
    return np.concatenate(pieces, axis=1)
