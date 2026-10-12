"""Zero-shot TiRex-2 and TimesFM-3 forecasts for the 217-cell track."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/aie1903")
DATA = ROOT / "data"
OUT = ROOT / "results"
DAYS = ["2024-12-03", "2024-12-04", "2024-12-05", "2024-12-06"]


def day_index(timestamps: pd.DatetimeIndex, day: str) -> np.ndarray:
    return np.flatnonzero(np.array([str(ts.date()) == day for ts in timestamps])).astype(int)


def covariates(timestamps: pd.DatetimeIndex) -> np.ndarray:
    slot = timestamps.hour * 12 + timestamps.minute // 5
    angle = 2 * np.pi * slot.to_numpy() / 288.0
    return np.stack([np.sin(angle), np.cos(angle)], axis=0).astype(np.float32)


def save(name: str, arrays: dict[str, np.ndarray]) -> None:
    np.savez_compressed(OUT / name, **arrays)
    print("saved", name, len(arrays), flush=True)


def dump_tirex(train, test, cols, values, timestamps) -> None:
    import torch
    from tirex2 import TimeseriesType, load_model

    device = "cpu"
    if torch.cuda.is_available():
        free, _total = torch.cuda.mem_get_info()
        if free > 8 * 1024**3:
            device = "cuda"
    print("TIREX_DEVICE", device, flush=True)
    model = load_model("/root/aie1903/models/TiRex-2", device=device)
    saved = {}

    def run(context: np.ndarray, future_ts: pd.DatetimeIndex, label: str) -> None:
        history_ts = timestamps[: context.shape[0]]
        full_ts = history_ts.append(future_ts)
        future = torch.tensor(covariates(full_ts), dtype=torch.float32)
        target = torch.tensor(context.T, dtype=torch.float32)
        try:
            series = TimeseriesType(target=target, past_covariates=None, future_covariates=future)
            forecast = model.forecast([series], prediction_length=len(future_ts), output_type="numpy")[0]
        except Exception as exc:
            print("TIREX_RETRY", type(exc).__name__, exc, flush=True)
            series = TimeseriesType(target=target, past_covariates=None, future_covariates=None)
            forecast = model.forecast([series], prediction_length=len(future_ts), output_type="numpy")[0]
        forecast = np.asarray(forecast)
        print(label, "tirex", forecast.shape, flush=True)
        # (n_targets, n_quantiles, horizon) with quantiles 0.1 ... 0.9
        saved[f"{label}__q40"] = np.clip(forecast[:, 3, :].T, 0, None)
        saved[f"{label}__q50"] = np.clip(forecast[:, 4, :].T, 0, None)

    for day in DAYS:
        index = day_index(timestamps, day)
        run(values[: int(index[0])], timestamps[index], day)
        save("tirex_preds.npz", saved)
    future_ts = pd.DatetimeIndex(test["timestamp"])
    run(values, future_ts, "test")
    save("tirex_preds.npz", saved)
    print("TIREX_DONE", flush=True)


def dump_timesfm(train, test, cols, values, timestamps) -> None:
    import torch
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 8 * 1024**3 else "cpu"
    print("TIMESFM_DEVICE", device, flush=True)
    forecaster = TimesFM3Evaluator(
        ModelConfig(checkpoint_path="/root/aie1903/models/timesfm-3", per_core_batch_size=4, device=device)
    )
    saved = {}

    def run(context: np.ndarray, future_ts: pd.DatetimeIndex, label: str) -> None:
        history_ts = timestamps[: context.shape[0]]
        full_ts = history_ts.append(future_ts)
        cov = covariates(full_ts)
        target = np.ascontiguousarray(context.T, dtype=np.float32)
        outputs = list(
            forecaster.predict_batch(
                contexts=[target],
                horizon=len(future_ts),
                past_future_covariates=[cov],
                return_quantiles=True,
                use_symmetric_averaging=False,
            )
        )
        quantiles = np.asarray(outputs[0].quantiles)
        print(label, "timesfm", quantiles.shape, flush=True)
        # (n_variates, horizon, 9), median at index 4
        saved[f"{label}__q40"] = np.clip(quantiles[:, :, 3].T, 0, None)
        saved[f"{label}__q50"] = np.clip(quantiles[:, :, 4].T, 0, None)

    for day in DAYS:
        index = day_index(timestamps, day)
        run(values[: int(index[0])], timestamps[index], day)
        save("timesfm_preds.npz", saved)
    run(values, pd.DatetimeIndex(test["timestamp"]), "test")
    save("timesfm_preds.npz", saved)
    print("TIMESFM_DONE", flush=True)


def main() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    train = pd.read_csv(DATA / "cell_217_train.csv", parse_dates=["timestamp"])
    test = pd.read_csv(DATA / "cell_217_test.csv", parse_dates=["timestamp"])
    cols = [c for c in train.columns if c != "timestamp"]
    values = train[cols].to_numpy(dtype=np.float64)
    timestamps = pd.DatetimeIndex(train["timestamp"])
    which = os.environ.get("MODEL", "tirex")
    if which == "tirex":
        dump_tirex(train, test, cols, values, timestamps)
    else:
        dump_timesfm(train, test, cols, values, timestamps)


if __name__ == "__main__":
    main()
