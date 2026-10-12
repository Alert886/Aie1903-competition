"""A fixed Bayes-action approximation for the project's five metric ratios.

Only the earlier, matured forecast errors define normalization constants.
The quadratic term is a local RMSE surrogate, not the exact batch RMSE.
"""
from __future__ import annotations
import numpy as np


def quadrature_weights(levels):
    levels = np.asarray(levels, dtype=np.float64)
    if levels.ndim != 1 or not np.all(np.diff(levels) > 0) or levels[0] <= 0 or levels[-1] >= 1:
        raise ValueError("quantile levels must strictly increase inside (0, 1)")
    return np.diff(np.r_[0.0, (levels[:-1] + levels[1:]) / 2, 1.0])


def historical_scales(actual, predicted):
    y, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all() or np.any(y < 1):
        raise ValueError("invalid historical pairs")
    err = np.abs(p - y)
    scales = {"mae": float(np.mean(err)), "rmse": float(np.sqrt(np.mean(err ** 2))),
              "mape": float(np.mean(err / y))}
    for name, threshold in [("m3", 3e5), ("m6", 1e6)]:
        mask = y >= threshold
        if not mask.any():
            raise ValueError("cannot estimate a masked objective without historical positives")
        scales[name] = float(np.mean((err / y)[mask]))
        scales["prevalence_" + name] = float(mask.mean())
    if any(not np.isfinite(x) or x <= 0 for x in scales.values()):
        raise ValueError("strictly positive historical loss scales required")
    return scales


def objective_terms(quantiles, levels, scales):
    q = np.maximum(np.asarray(quantiles, dtype=np.float64), 1.0)
    w = quadrature_weights(levels)
    if q.shape[-1] != len(w) or not np.isfinite(q).all():
        raise ValueError("invalid forecast support")
    coeff = np.full_like(q, 1 / scales["mae"]) + 1 / (q * scales["mape"])
    for name, threshold in [("m3", 3e5), ("m6", 1e6)]:
        coeff += (q >= threshold) / (q * scales["prevalence_" + name] * scales[name])
    return q, w, coeff * w, np.sum(q * w, axis=-1)


def bayes_action(quantiles, levels, scales, steps=40):
    q, _, coeff, mean = objective_terms(quantiles, levels, scales)
    lo, hi = q.min(axis=-1), q.max(axis=-1)
    for _ in range(steps):
        mid = (lo + hi) / 2
        derivative = (mid - mean) / scales["rmse"] ** 2 + np.sum(coeff * np.sign(mid[..., None] - q), axis=-1)
        lo = np.where(derivative < 0, mid, lo)
        hi = np.where(derivative >= 0, mid, hi)
    return (lo + hi) / 2


def prediction(quantiles, levels, scales, base, plan):
    action = bayes_action(quantiles, levels, scales, plan["bisection_steps"])
    lower, upper = plan["action_clip_relative_to_base"]
    bounded = np.clip(action, lower * base, upper * base)
    weight = plan["final_weight"]
    return (1 - weight) * base + weight * bounded, action


def matured_pairs(cache, values, origin):
    """One forecast per known target timestamp; later origins win overlaps."""
    by_timestamp = {}
    for past in [288, 576, 864, 1152]:
        if past >= origin:
            break
        pred = cache.raw_base(past)
        for h in range(len(pred)):
            t = past + h
            if t < origin:
                by_timestamp[t] = pred[h]
    times = np.array(sorted(by_timestamp), dtype=int)
    if not len(times):
        raise ValueError("no matured forecast labels")
    return values[times], np.stack([by_timestamp[t] for t in times]), times
