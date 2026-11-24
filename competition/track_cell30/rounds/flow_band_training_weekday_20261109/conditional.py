"""Predict flow-band probabilities and mix conditional distributions."""

import lightgbm as lgb
import numpy as np

from flow_heads import CUTS, completed_rows


PARAMS = {"learning_rate": .06, "max_depth": 4, "num_leaves": 11, "min_data_in_leaf": 130,
          "lambda_l2": 15., "num_threads": 4, "seed": 1903, "deterministic": True,
          "force_col_wise": True, "verbosity": -1}


def median(values, weights, fallback):
    order = np.argsort(values, axis=0)
    values = np.take_along_axis(values, order, axis=0)
    weights = np.take_along_axis(weights, order, axis=0)
    total = weights.sum(axis=0)
    centers = weights.cumsum(axis=0) - .5 * weights
    indices = np.arange(len(values))[:, None, None]
    target = .5 * total
    left = np.where((weights > 0) & (centers <= target), indices, -1).max(axis=0)
    idx = np.where((weights > 0) & (centers >= target), indices, len(values)).min(axis=0)
    left = np.where(left < 0, idx, left).clip(0, len(values) - 1)
    idx = np.where(idx == len(values), left, idx)
    upper_value = np.take_along_axis(values, idx[None], axis=0)[0]
    lower_value = np.take_along_axis(values, left[None], axis=0)[0]
    upper_cdf = np.take_along_axis(centers, idx[None], axis=0)[0]
    lower_cdf = np.take_along_axis(centers, left[None], axis=0)[0]
    portion = np.clip((.5 * total - lower_cdf) / np.maximum(upper_cdf - lower_cdf, 1e-12), 0., 1.)
    return np.where(total > 1e-12, lower_value + portion * (upper_value - lower_value), fallback)


def predict(w, history):
    x_now, x, tp, y = completed_rows(w, history)
    p = w.incumbent
    band = np.searchsorted(CUTS, y, side="right")
    count = np.bincount(band, minlength=4)
    dataset = lgb.Dataset(x, label=band)
    classifier = lgb.train({**PARAMS, "objective": "multiclass", "num_class": 4}, dataset, num_boost_round=65)
    posterior = classifier.predict(x_now, num_threads=4).reshape(*p.shape, 4)
    deciles = np.concatenate(list(w.quantiles.values()), axis=0)
    cdf = np.stack([(deciles < cut).mean(axis=0) for cut in CUTS], axis=-1)
    prior = np.diff(np.concatenate((np.zeros((*p.shape, 1)), cdf, np.ones((*p.shape, 1))), axis=-1), axis=-1)

    train_scale, future_scale = np.maximum(tp, 5e4), np.maximum(p, 5e4)
    ratio = np.clip(y / train_scale, 0., 15.)
    lower, upper = np.r_[0., CUTS], np.r_[np.nextafter(CUTS, -np.inf), np.inf]
    means, points = [], []
    for k, (lo, hi) in enumerate(zip(lower, upper)):
        take = band == k
        if not take.any():
            raise ValueError("Causal training lacks an observed flow band")
        use = lgb.Dataset(x[take], label=ratio[take])
        shrink = count[k] / (count[k] + 750.)
        conditional = []
        for quantile in (None, .14, .50, .86):
            config = {"objective": "regression"} if quantile is None else {"objective": "quantile", "alpha": quantile}
            fixed = float(np.mean(ratio[take]) if quantile is None else np.quantile(ratio[take], quantile))
            prediction = fixed
            if count[k] >= 420:
                model = lgb.train({**PARAMS, **config}, use, num_boost_round=52)
                prediction = fixed + shrink * (model.predict(x_now, num_threads=4).reshape(p.shape) - fixed)
            conditional.append(np.clip(future_scale * prediction, lo, hi))
        means.append(conditional[0])
        points.extend(np.sort(conditional[1:], axis=0))
    means, points = np.asarray(means), np.asarray(points)
    forecasts = {}
    for name, trust in (("probability", .85), ("probability_shrunk", .50)):
        prob = (trust * posterior + (1 - trust) * prior).transpose(2, 0, 1)
        mass = (prob[:, None] * np.array([.27, .46, .27])[None, :, None, None]).reshape(points.shape)
        inverse = mass / np.maximum(points, 8e3)
        forecasts[name] = {"rmse": (prob * means).sum(axis=0) - p, "mae": median(points, mass, p) - p,
                           "mape": median(points, inverse, p) - p,
                           "mask1": median(points, inverse * (points >= CUTS[0]), p) - p,
                           "mask2": median(points, inverse * (points >= CUTS[1]), p) - p}
    return forecasts, {"observed_bands": count.tolist()}
