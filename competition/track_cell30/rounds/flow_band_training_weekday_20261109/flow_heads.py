"""Train shared and flow-routed residual heads on completed weekday forecasts."""

import lightgbm as lgb
import numpy as np


CUTS = np.array([3e5, 1e6, 3e6])
HEADS = ("mae", "rmse", "mape", "mask1", "mask2")
MODES = ("shared", "hard", "soft")


def membership(p, mode):
    if mode == "hard":
        levels = np.searchsorted(CUTS, p, side="right")
        return np.eye(4)[levels]
    if mode != "soft":
        raise ValueError(mode)
    ramps = np.clip((p[..., None] / CUTS - .72) / .56, 0., 1.)
    return np.concatenate((1 - ramps[..., :1], ramps[..., :-1] - ramps[..., 1:], ramps[..., -1:]), axis=-1)


def design(window):
    p, snapshot = window.incumbent, window.snapshot
    reference = np.maximum(np.median(window.history, axis=0), 1.)
    scale = np.maximum(p, 4e4)
    ordinary = np.median([q[4] for q in window.quantiles.values()], axis=0)
    spread = np.median([q[7] - q[1] for q in window.quantiles.values()], axis=0)
    heads = window.heads["shared"]
    extra = np.stack((np.log1p(p), p / reference, ordinary / scale, spread / scale,
                      heads["median"] / scale, heads["mean"] / scale), axis=-1)
    return np.concatenate((snapshot["x"], extra), axis=-1).astype(np.float32)


def completed_rows(window, previous):
    rows = [w for w in previous.values() if w.origin < window.origin]
    if not rows or any(w.truth is None or w.origin + len(w.truth) > window.origin for w in rows):
        raise ValueError("Specialists require completed, causal weekday forecasts")
    target_x = design(window)
    train_x, train_p, train_y = [], [], []
    for old in rows:
        n = len(old.truth)
        x = design(old)[:n]
        train_x.append(x.reshape(-1, x.shape[-1]))
        train_p.append(old.incumbent[:n].ravel())
        train_y.append(old.truth.ravel())
    x, tp, y = map(np.concatenate, (train_x, train_p, train_y))
    return target_x.reshape(-1, target_x.shape[-1]), x, tp, y


def predict_all(window, previous):
    flat_x, x, tp, y = completed_rows(window, previous)
    p = window.incumbent
    scale = np.maximum(tp, 4e4)
    residual = np.clip((y - tp) / scale, -.95, 2.6)
    relative = np.minimum(scale / np.maximum(y, 8e3), 12.)
    mass = np.minimum(scale / 1e6, 9.)
    train_membership = {name: membership(tp, name) for name in ("hard", "soft")}
    future_membership = {name: membership(p, name) for name in ("hard", "soft")}
    configs = (("mae", "regression_l1", mass), ("rmse", "regression", mass ** 1.7),
               ("mape", "regression_l1", relative * (y > 0)),
               ("mask1", "regression_l1", relative * (y >= 3e5)),
               ("mask2", "regression_l1", relative * (y >= 1e6)))
    output = {name: {} for name in MODES}
    counts = {name: train_membership[name].sum(axis=0).tolist() for name in ("hard", "soft")}

    def estimate(objective, weight):
        use = weight > 0
        data = lgb.Dataset(x[use], label=residual[use], weight=weight[use])
        config = {"objective": objective, "learning_rate": .05, "num_leaves": 9, "max_depth": 4,
                  "min_data_in_leaf": 130, "lambda_l2": 16., "num_threads": 4, "seed": 1903,
                  "deterministic": True, "force_col_wise": True, "verbosity": -1}
        fit = lgb.train(config, data, num_boost_round=54)
        return fit.predict(flat_x, num_threads=4).reshape(p.shape) * np.maximum(p, 4e4)

    for name, objective, metric_weight in configs:
        shared = estimate(objective, metric_weight)
        output["shared"][name] = shared
        for mode in ("hard", "soft"):
            mixture = np.zeros_like(p)
            for b in range(4):
                route = train_membership[mode][:, b]
                effective = float(route[metric_weight > 0].sum())
                local = shared
                if effective >= 420:
                    fitted = estimate(objective, route * metric_weight)
                    shrink = effective / (effective + 900.)
                    local = shared + shrink * (fitted - shared)
                mixture += future_membership[mode][..., b] * local
            output[mode][name] = mixture
    return output, counts
