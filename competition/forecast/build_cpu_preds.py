"""Build day-ahead CPU forecasts. Does not look at a final selection."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from common import PERIOD, day_slices, history_cube, history_lag_steps, load_cell217, reduce_cube, slot_of

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def cube_stats(cube: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        gmean = reduce_cube(cube, "gmean")
        median = reduce_cube(cube, "median")
        mean = reduce_cube(cube, "mean")
        log_std = np.nanstd(np.log(np.clip(cube, 1.0, None)), axis=0)
    lag_count = np.sum(np.isfinite(cube), axis=0)
    return gmean, median, mean, log_std, lag_count


def design(values: np.ndarray, origin: int, target_index: np.ndarray):
    cube = history_cube(values, target_index, origin)
    gmean, median, mean, log_std, lag_count = cube_stats(cube)
    lag1 = cube[0]
    lag2 = cube[1] if cube.shape[0] > 1 else np.full_like(lag1, np.nan)
    lag3 = cube[2] if cube.shape[0] > 2 else np.full_like(lag1, np.nan)
    first_lag_days = history_lag_steps(target_index, origin)[0] / PERIOD
    fallback = np.where(np.isfinite(lag1), lag1, median)
    gmean = np.where(np.isfinite(gmean), gmean, fallback)
    slots = slot_of(target_index)
    angle = 2 * np.pi * slots / PERIOD
    n_time, n_series = lag1.shape
    series = np.broadcast_to(np.arange(n_series), (n_time, n_series))
    series_median = np.median(values[:origin], axis=0)
    frame = pd.DataFrame(
        {
            "slot_sin": np.repeat(np.sin(angle), n_series),
            "slot_cos": np.repeat(np.cos(angle), n_series),
            "series": series.ravel().astype(np.int32),
            "log_lag1": np.log1p(np.nan_to_num(lag1, nan=0.0)).ravel(),
            "log_lag2": np.log1p(np.nan_to_num(lag2, nan=0.0)).ravel(),
            "log_lag3": np.log1p(np.nan_to_num(lag3, nan=0.0)).ravel(),
            "miss_lag1": np.isnan(lag1).ravel().astype(np.int8),
            "miss_lag2": np.isnan(lag2).ravel().astype(np.int8),
            "miss_lag3": np.isnan(lag3).ravel().astype(np.int8),
            "first_lag_days": np.broadcast_to(first_lag_days[:, None], lag1.shape).ravel().astype(np.float32),
            "log_gmean": np.log1p(gmean).ravel(),
            "log_gap": (np.log1p(np.nan_to_num(lag1, nan=0.0)) - np.log1p(gmean)).ravel(),
            "log_std": np.nan_to_num(log_std, nan=0.0).ravel(),
            "lag_count": lag_count.ravel().astype(np.float32),
            "log_median": np.log1p(np.broadcast_to(series_median, (n_time, n_series))).ravel(),
        }
    )
    return frame, gmean, lag1, median, mean


def level_adjust(gmean, lag1, alpha: float, how: str) -> np.ndarray:
    if how == "mean":
        scale = np.nanmean(lag1, axis=0) / np.maximum(np.nanmean(gmean, axis=0), 1.0)
    else:
        scale = np.nanmedian(lag1 / np.maximum(gmean, 1.0), axis=0)
    scale = np.clip(scale, 0.55, 1.8) ** alpha
    return gmean * scale


def train_models(values, origin: int):
    import lightgbm as lgb

    frames, targets, weights_mape, weights_rmse, gmeans = [], [], [], [], []
    stamps = pd.date_range("2024-11-30 23:00:00", periods=len(values), freq="5min")
    for _, index in day_slices(stamps):
        if index[0] < PERIOD or index[0] >= origin:
            continue
        usable = index[index < origin]
        if len(usable) < 200:
            continue
        frame, gmean, _, _, _ = design(values, int(usable[0]), usable)
        y = values[usable].ravel()
        frames.append(frame)
        targets.append(y)
        gmeans.append(gmean.ravel())
        weights_mape.append(1.0 / np.sqrt(np.maximum(y, 1.0)))
        weights_rmse.append(np.sqrt(np.maximum(y, 1.0)))
    if not frames:
        raise RuntimeError("no training days")
    train_x = pd.concat(frames, ignore_index=True)
    y = np.concatenate(targets)
    log_y = np.log1p(y)
    log_g = np.log1p(np.concatenate(gmeans))
    params = {
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 80,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.9,
        "lambda_l2": 1.0,
        "verbose": -1,
        "num_threads": 8,
    }
    models = {}
    specs = {
        "lgb_l1": (log_y, "regression_l1", None),
        "lgb_l2": (log_y, "regression", None),
        "lgb_resid": (log_y - log_g, "regression_l1", None),
        "lgb_mape": (log_y, "regression_l1", np.concatenate(weights_mape)),
        "lgb_rmse": (log_y, "regression", np.concatenate(weights_rmse)),
    }
    for name, (label, objective, weight) in specs.items():
        dataset = lgb.Dataset(
            train_x,
            label=label,
            weight=weight,
            categorical_feature=["series"],
        )
        models[name] = lgb.train({**params, "objective": objective}, dataset, num_boost_round=500)
    return models


def predict_models(models, values, origin: int, target_index: np.ndarray) -> dict[str, np.ndarray]:
    frame, gmean, lag1, median, mean = design(values, origin, target_index)
    out = {
        "gmean": gmean,
        "median": median,
        "mean": mean,
        "trim_gmean": reduce_cube(history_cube(values, target_index, origin), "trim_gmean"),
        "level_med_0.5": level_adjust(gmean, lag1, 0.5, "median"),
        "level_med_1": level_adjust(gmean, lag1, 1.0, "median"),
        "level_mean_0.5": level_adjust(gmean, lag1, 0.5, "mean"),
    }
    log_g = np.log1p(gmean).ravel()
    for name, model in models.items():
        raw = model.predict(frame)
        if name == "lgb_resid":
            pred = np.expm1(log_g + raw)
            pred_s = np.expm1(log_g + 0.5 * raw)
            out["lgb_resid_half"] = np.clip(pred_s, 0, None).reshape(gmean.shape)
        else:
            pred = np.expm1(raw)
        out[name] = np.clip(pred, 0, None).reshape(gmean.shape)
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train, test, cols, values = load_cell217(ROOT / "data")
    slices = [(name, index) for name, index in day_slices(train["timestamp"]) if index[0] >= PERIOD and len(index) >= 200]
    arrays = {}
    for name, index in slices:
        origin = int(index[0])
        try:
            models = train_models(values, origin)
        except RuntimeError:
            frame, gmean, lag1, median, mean = design(values, origin, index)
            preds = {"gmean": gmean, "median": median, "mean": mean}
        else:
            preds = predict_models(models, values, origin, index)
        for method, pred in preds.items():
            arrays[f"{name}__{method}"] = pred
        print(name, "methods", len(preds), flush=True)
    origin = len(values)
    horizon = np.arange(origin, origin + len(test))
    models = train_models(values, origin)
    preds = predict_models(models, values, origin, horizon)
    for method, pred in preds.items():
        arrays[f"test__{method}"] = pred
    np.savez_compressed(OUT / "cpu_preds.npz", **arrays)
    print("saved", len(arrays), flush=True)


if __name__ == "__main__":
    main()
