"""Independent weekday heads trained on overlapping, causally truncated forecasts."""

import numpy as np
import lightgbm as lgb
from scipy.ndimage import gaussian_filter1d


DAY = 288
HORIZON = 289
STRIDE = 72
SEED = 1903


def views(history, horizon=HORIZON):
    end, n_cells = history.shape
    if end < DAY:
        raise ValueError("A complete weekday is required")
    clock = (end + np.arange(horizon)) % DAY
    offsets = np.arange(-6, 7, 2)
    days = np.arange((end + DAY - 1) // DAY)
    indices = DAY * days[:, None, None] + (clock[None, None, :] + offsets[None, :, None]) % DAY
    valid = indices < end
    samples = history[np.minimum(indices, end - 1)]
    weights = (valid * np.exp(-abs(offsets)[None, :, None] / 4.) * .87 ** (days[-1] - days[:, None, None]))
    weights = weights[..., None]
    w = weights / weights.sum(axis=(0, 1), keepdims=True)
    clock_mean = (w * samples).sum(axis=(0, 1))
    clock_geo = np.expm1((w * np.log1p(samples)).sum(axis=(0, 1)))
    sigma = np.sqrt((w * (samples - clock_mean) ** 2).sum(axis=(0, 1)))
    recent_day = gaussian_filter1d(history[(end // DAY - 1) * DAY:end // DAY * DAY], sigma=2., axis=0,
                                  mode="wrap")[clock]
    smooth_history = gaussian_filter1d(history, sigma=2., axis=0, mode="nearest")
    recent_idx = end - 1 - (end - 1 - clock) % DAY
    recent_clock = smooth_history[recent_idx]
    reference = np.maximum(np.median(history, axis=0), 1.)
    scale = np.maximum(.75 * clock_mean + .25 * reference, 2e4)
    ratios = []
    for length in (24, 72, DAY):
        width = min(length, end - DAY)
        if width:
            last = history[-width:].mean(axis=0)
            previous = history[-width - DAY:-DAY].mean(axis=0)
            trend = np.clip((last + 1.) / (previous + 1.), .35, 2.5)
        else:
            trend = np.ones(n_cells)
        ratios.append(trend)
    lead = np.arange(horizon)[:, None] / DAY
    phi = 2 * np.pi * clock[:, None] / DAY
    p1 = (w * (samples >= 3e5)).sum(axis=(0, 1))
    p2 = (w * (samples >= 1e6)).sum(axis=(0, 1))
    p3 = (w * (samples >= 3e6)).sum(axis=(0, 1))
    z = [np.log1p(scale), np.log1p(reference), clock_mean / scale, clock_geo / scale, sigma / scale,
         recent_day / scale, recent_clock / scale, p1, p2, p3, *ratios,
         *(np.median(trend) for trend in ratios),
         np.log1p(clock_mean.mean(axis=1, keepdims=True)), lead,
         *(fn(k * phi) for k in (1, 2, 3, 4) for fn in (np.sin, np.cos))]
    features = np.stack([np.broadcast_to(x, (horizon, n_cells)) for x in z], axis=-1).astype(np.float32)
    recent_mix = .55 * recent_clock + .45 * clock_mean
    trend_clock = recent_mix * (1 + .40 * (ratios[1] - 1) * np.exp(-2 * lead))
    return features, scale, {"clock_mean": clock_mean, "clock_geo": clock_geo, "recent_mix": recent_mix,
                             "trend_clock": trend_clock, "p1": p1, "p2": p2, "p3": p3}


def heads(history):
    current, scale, priors = views(history)
    prefix_rows = []
    targets = []
    scales = []
    # Each pseudo-forecast sees its own prefix. Its label block ends before this forecast starts.
    for cut in range(DAY, len(history) - 95, STRIDE):
        y = history[cut:cut + HORIZON]
        z, s, _ = views(history[:cut], len(y))
        prefix_rows.append(z.reshape(-1, z.shape[-1]))
        targets.append(y.ravel())
        scales.append(s.ravel())
    output = {"calendar_mean": priors["clock_mean"], "calendar_geo": priors["clock_geo"],
              "calendar_recent": priors["recent_mix"], "calendar_trend": priors["trend_clock"]}
    if not targets:
        output.update({"cal_mae": priors["clock_mean"], "cal_rmse": priors["clock_mean"],
                       "cal_mape": priors["clock_geo"], "cal_mask1": priors["clock_geo"],
                       "cal_mask2": priors["clock_mean"]})
        return output, priors
    x, y, train_scale = [np.concatenate(x) for x in (prefix_rows, targets, scales)]
    scaled = np.clip(y / train_scale, 0., 9.)
    scale_weight = np.minimum(train_scale / 1e6, 7.)
    relative = np.clip(train_scale / np.maximum(y, 1e4), .04, 8.)
    configs = (("cal_mae", "regression_l1", scale_weight, y >= 0),
               ("cal_rmse", "regression", scale_weight ** 1.7, y >= 0),
               ("cal_mape", "regression_l1", relative, y > 0),
               ("cal_mask1", "regression_l1", relative, y >= 3e5),
               ("cal_mask2", "regression_l1", relative, y >= 1e6))
    for name, objective, weights, use in configs:
        d = lgb.Dataset(x[use], label=scaled[use], weight=weights[use])
        model = lgb.train({"objective": objective, "max_depth": 4, "num_leaves": 13,
                           "min_data_in_leaf": 190, "lambda_l2": 10., "learning_rate": .055,
                           "feature_fraction": .9, "seed": SEED, "num_threads": 4,
                           "deterministic": True, "force_col_wise": True, "verbosity": -1}, d, num_boost_round=67)
        output[name] = np.maximum(model.predict(current.reshape(-1, current.shape[-1]), num_threads=4)
                                  .reshape(scale.shape) * scale, 0.)
    return output, priors
