"""Metric-oriented residual LightGBM experts fused with small alpha onto G."""
from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

import round_common as rc
from fuse_alpha import fuse_track

ROOT = Path(__file__).resolve().parent


def _features(history: np.ndarray, origin: int) -> np.ndarray:
    phase = (origin + np.arange(rc.HORIZON)) % rc.PERIOD / rc.PERIOD * 2 * np.pi
    log = np.log1p(history)
    season = np.log1p(rc.seasonal_geometric(history, origin))
    mu = log.mean(0)
    rows = []
    for h in range(rc.HORIZON):
        for c in range(217):
            rows.append(
                [
                    c,
                    h / rc.HORIZON,
                    np.sin(phase[h]),
                    np.cos(phase[h]),
                    np.sin(2 * phase[h]),
                    np.cos(2 * phase[h]),
                    float(mu[c]),
                    float(season[h, c]),
                    float(log[-1, c]),
                    float(log[-12:, c].mean()),
                    float(log[-72:, c].mean()),
                    float(log[-288:, c].mean()) if origin >= 288 else float(log[:, c].mean()),
                ]
            )
    return np.asarray(rows, dtype=np.float32)


def _fit_predict(origin: int, objective: str, name: str) -> np.ndarray:
    out = ROOT / f"runs/metric_residual/{name}/{origin}"
    path = out / "prediction.npy"
    if path.exists():
        return np.load(path)
    out.mkdir(parents=True, exist_ok=True)
    data = rc.Data()
    # prefix-safe residual bank: use last available full day before origin as pseudo-target vs seasonal
    # Train on origins strictly < current origin using seasonal residual to G-unavailable past.
    # Practical limited recipe: fit residual of seasonal vs true on history windows ending before origin.
    hist = data.values[:origin]
    # build training from one previous day window if possible
    train_end = origin - rc.HORIZON
    if train_end < rc.PERIOD + rc.HORIZON:
        # fallback: residual zeros = G unchanged when fused
        pred = rc.load_G(origin).copy()
        np.save(path, pred)
        return pred
    train_origin = train_end
    y_true = data.values[train_origin : train_origin + rc.HORIZON]
    base = rc.seasonal_geometric(data.values[:train_origin], train_origin)
    g_now = rc.load_G(origin)
    # residual targets
    if objective == "mape_log":
        target = (np.log1p(y_true) - np.log1p(base)).reshape(-1)
    else:  # mae_level
        target = (y_true - base).reshape(-1)
    Xtr = _features(data.values[:train_origin], train_origin)
    dtrain = lgb.Dataset(Xtr, label=target)
    params = {
        "objective": "regression",
        "metric": "l2",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbosity": -1,
        "seed": 42,
    }
    booster = lgb.train(params, dtrain, num_boost_round=200)
    Xte = _features(hist, origin)
    resid = booster.predict(Xte).reshape(rc.HORIZON, 217)
    if objective == "mape_log":
        # apply residual in log space around G
        expert = np.expm1(np.log1p(np.maximum(g_now, 0)) + resid)
    else:
        expert = g_now + resid
    expert = np.maximum(expert, 0)
    np.save(path, expert)
    rc.write(out / "complete.json", {"origin": origin, "objective": objective, "train_origin": train_origin})
    print("METRIC_EXPERT", name, origin, flush=True)
    return expert


def run():
    names = []
    for objective, name in [("mape_log", "resid_mape_log"), ("mae_level", "resid_mae_level")]:
        names.append(name)
        for origin in rc.DEV:
            _fit_predict(origin, objective, name)

    def loader(name, origin):
        return np.load(ROOT / f"runs/metric_residual/{name}/{origin}/prediction.npy")

    return fuse_track("metric_residual", loader, names)


if __name__ == "__main__":
    run()
