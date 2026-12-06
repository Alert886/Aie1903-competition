"""Re-forecast with short context and a known lag-288 covariate.

Writes chronos_cov.npz, timesfm_short.npz, and t0_cov.npz when those jobs run.
December 6 labels are never read.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/aie1903")
DATA = ROOT / "data"
OUT = ROOT / "results"
DAYS = ["2024-12-03", "2024-12-04", "2024-12-05", "2024-12-06"]


def day_bounds(timestamps: pd.DatetimeIndex, day: str) -> np.ndarray:
    return np.flatnonzero(np.array([str(ts.date()) == day for ts in timestamps])).astype(int)


def clock_channels(timestamps: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    slot = timestamps.hour.to_numpy() * 12 + timestamps.minute.to_numpy() // 5
    angle = 2 * np.pi * slot / 288.0
    return np.sin(angle).astype(np.float32), np.cos(angle).astype(np.float32)


def known_lag(series: np.ndarray, start: int, length: int, origin: int):
    """Same-clock history known before origin, plus the actual lag in steps.

    A 289-step horizon's last point cannot use lag-288. That entry is lag-576,
    and lag_steps records 576 rather than pretending it is 288. lag_known is 0
    only when neither observation exists.
    """
    out = np.empty(length, dtype=np.float32)
    lag_steps = np.empty(length, dtype=np.float32)
    lag_known = np.empty(length, dtype=np.float32)
    fallback = float(np.median(series[max(0, origin - 288) : origin]))
    for offset in range(length):
        src = start + offset - 288
        if 0 <= src < origin:
            out[offset] = series[src]
            lag_steps[offset] = 288
            lag_known[offset] = 1
        elif 0 <= src - 288 < origin:
            out[offset] = series[src - 288]
            lag_steps[offset] = 576
            lag_known[offset] = 1
        else:
            out[offset] = fallback
            lag_steps[offset] = 0
            lag_known[offset] = 0
    return out, lag_steps, lag_known


def load_frames():
    train = pd.read_csv(DATA / "cell_217_train.csv", parse_dates=["timestamp"])
    test = pd.read_csv(DATA / "cell_217_test.csv", parse_dates=["timestamp"])
    cols = [c for c in train.columns if c != "timestamp"]
    values = train[cols].to_numpy(dtype=np.float64)
    timestamps = pd.DatetimeIndex(train["timestamp"])
    return train, test, cols, values, timestamps


def dump_timesfm() -> None:
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    _, test, cols, values, timestamps = load_frames()
    forecaster = TimesFM3Evaluator(
        ModelConfig(checkpoint_path="/root/aie1903/models/timesfm-3", per_core_batch_size=4, device="cpu")
    )
    saved = {}

    def run(origin: int, future_ts: pd.DatetimeIndex, label: str, window: int) -> None:
        start = max(0, origin - window)
        context = np.ascontiguousarray(values[start:origin].T, dtype=np.float32)
        hist_ts = timestamps[start:origin]
        full_ts = hist_ts.append(future_ts)
        sin, cos = clock_channels(full_ts)
        cov = np.stack([sin, cos], axis=0)
        outputs = list(
            forecaster.predict_batch(
                contexts=[context],
                horizon=len(future_ts),
                past_future_covariates=[cov],
                return_quantiles=True,
                use_symmetric_averaging=False,
            )
        )
        quantiles = np.asarray(outputs[0].quantiles)
        saved[f"{label}__w{window}__q50"] = np.clip(quantiles[:, :, 4].T, 0, None)
        print(label, "timesfm", window, quantiles.shape, flush=True)
        np.savez_compressed(OUT / "timesfm_short.npz", **saved)

    for window in (864, 576):
        for day in DAYS:
            index = day_bounds(timestamps, day)
            run(int(index[0]), timestamps[index], day, window)
        run(len(values), pd.DatetimeIndex(test["timestamp"]), "test", window)
    print("TIMESFM_SHORT_DONE", flush=True)


def dump_chronos() -> None:
    from chronos import Chronos2Pipeline

    _, test, cols, values, timestamps = load_frames()
    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    saved = {}

    def frame_pair(origin: int, future_ts: pd.DatetimeIndex, window: int):
        start = max(0, origin - window)
        hist_ts = timestamps[start:origin]
        full_ts = hist_ts.append(future_ts)
        sin, cos = clock_channels(full_ts)
        context_rows, future_rows = [], []
        for i, name in enumerate(cols):
            lag_hist, age_hist, known_hist = known_lag(values[:, i], start, origin - start, origin)
            lag_fut, age_fut, known_fut = known_lag(values[:, i], origin, len(future_ts), origin)
            context_rows.append(
                pd.DataFrame(
                    {
                        "id": name,
                        "timestamp": hist_ts,
                        "target": values[start:origin, i],
                        "lag288": lag_hist,
                        "lag_steps": age_hist,
                        "lag_known": known_hist,
                        "sin_tod": sin[: origin - start],
                        "cos_tod": cos[: origin - start],
                    }
                )
            )
            future_rows.append(
                pd.DataFrame(
                    {
                        "id": name,
                        "timestamp": future_ts,
                        "lag288": lag_fut,
                        "lag_steps": age_fut,
                        "lag_known": known_fut,
                        "sin_tod": sin[origin - start :],
                        "cos_tod": cos[origin - start :],
                    }
                )
            )
        return pd.concat(context_rows, ignore_index=True), pd.concat(future_rows, ignore_index=True)

    def run(origin: int, future_ts: pd.DatetimeIndex, label: str, window: int) -> None:
        context, future = frame_pair(origin, future_ts, window)
        pred = pipeline.predict_df(
            context,
            future_df=future,
            prediction_length=len(future_ts),
            quantile_levels=[0.4, 0.5, 0.6],
            id_column="id",
            timestamp_column="timestamp",
            target="target",
        )
        pred["timestamp"] = pd.to_datetime(pred["timestamp"]).astype("datetime64[ns]")
        index = pd.DatetimeIndex(pd.to_datetime(future_ts)).astype("datetime64[ns]")
        for column, key in (("0.4", "q40"), ("0.5", "q50"), ("0.6", "q60")):
            wide = pred.pivot(index="timestamp", columns="id", values=column)
            wide.index = pd.DatetimeIndex(wide.index).astype("datetime64[ns]")
            wide = wide.reindex(index=index, columns=list(cols))
            if wide.isna().any().any():
                raise RuntimeError(f"missing chronos values {label} {column}")
            saved[f"{label}__w{window}__{key}"] = np.clip(wide.to_numpy(dtype=np.float64), 0, None)
        print(label, "chronos", window, flush=True)
        np.savez_compressed(OUT / "chronos_cov.npz", **saved)

    for window in (1728, 864):
        for day in DAYS:
            index = day_bounds(timestamps, day)
            run(int(index[0]), timestamps[index], day, window)
        run(len(values), pd.DatetimeIndex(test["timestamp"]), "test", window)
    print("CHRONOS_COV_DONE", flush=True)


def dump_t0() -> None:
    import torch
    from t0 import T0Forecaster

    _, test, cols, values, timestamps = load_frames()
    model = T0Forecaster.from_pretrained("theforecastingcompany/t0-alpha").eval()
    saved = {}

    def run(origin: int, future_ts: pd.DatetimeIndex, label: str) -> None:
        window = min(1024, origin)
        start = origin - window
        context = torch.tensor(values[start:origin].T, dtype=torch.float32)
        hist_ts = timestamps[start:origin]
        full_ts = hist_ts.append(future_ts)
        sin, cos = clock_channels(full_ts)
        lag_pack = [known_lag(values[:, i], start, window + len(future_ts), origin) for i in range(values.shape[1])]
        lags = np.stack([item[0] for item in lag_pack])
        lag_steps = np.stack([item[1] for item in lag_pack])
        lag_known = np.stack([item[2] for item in lag_pack])
        future = torch.tensor(np.stack([
            np.repeat(sin[None, :], values.shape[1], axis=0),
            np.repeat(cos[None, :], values.shape[1], axis=0),
            lags,
            lag_steps,
            lag_known,
        ], axis=1), dtype=torch.float32)
        # predict expects future covariates [B, F, context+horizon] when context is [B, T]
        out = model.predict(context, horizon=len(future_ts), quantile_levels=[0.4, 0.5, 0.6], future_covariates=future)
        median = out.median.detach().cpu().numpy().T
        quantiles = out.quantiles.detach().cpu().numpy()
        saved[f"{label}__q50"] = np.clip(median, 0, None)
        saved[f"{label}__q40"] = np.clip(quantiles[:, :, 0].T, 0, None)
        saved[f"{label}__q60"] = np.clip(quantiles[:, :, 2].T, 0, None)
        print(label, "t0", median.shape, flush=True)
        np.savez_compressed(OUT / "t0_cov.npz", **saved)

    for day in DAYS:
        index = day_bounds(timestamps, day)
        run(int(index[0]), timestamps[index], day)
    run(len(values), pd.DatetimeIndex(test["timestamp"]), "test")
    print("T0_DONE", flush=True)


def main() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    job = os.environ.get("JOB", "timesfm")
    if job == "timesfm":
        dump_timesfm()
    elif job == "chronos":
        dump_chronos()
    elif job == "t0":
        dump_t0()
    else:
        raise SystemExit(f"unknown job {job}")


if __name__ == "__main__":
    main()
