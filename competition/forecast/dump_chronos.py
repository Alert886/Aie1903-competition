"""Save Chronos-2 quantile forecasts for several origins. No model selection."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import PERIOD

ROOT = Path("/root/aie1903")
DATA = ROOT / "data"
OUT = ROOT / "results"
QUANTILES = [0.3, 0.4, 0.5, 0.6, 0.7]


def tod(frame: pd.DataFrame) -> pd.DataFrame:
    slot = frame["timestamp"].dt.hour * 12 + frame["timestamp"].dt.minute // 5
    angle = 2 * np.pi * slot.to_numpy() / PERIOD
    frame = frame.copy()
    frame["sin_tod"] = np.sin(angle)
    frame["cos_tod"] = np.cos(angle)
    return frame


def context_frame(values, timestamps, cols, end: int) -> pd.DataFrame:
    pieces = []
    ts = timestamps[:end]
    for i, name in enumerate(cols):
        pieces.append(pd.DataFrame({"id": name, "timestamp": ts, "target": values[:end, i]}))
    return tod(pd.concat(pieces, ignore_index=True))


def future_frame(timestamps, cols) -> pd.DataFrame:
    pieces = [pd.DataFrame({"id": name, "timestamp": timestamps}) for name in cols]
    return tod(pd.concat(pieces, ignore_index=True))


def matrices(pred: pd.DataFrame, timestamps, cols) -> dict[str, np.ndarray]:
    out = {}
    frame = pred.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"]).astype("datetime64[ns]")
    index = pd.DatetimeIndex(pd.to_datetime(timestamps)).astype("datetime64[ns]")
    numeric = [column for column in frame.columns if pd.api.types.is_numeric_dtype(frame[column])]
    for column in numeric:
        wide = frame.pivot(index="timestamp", columns="id", values=column)
        wide.index = pd.DatetimeIndex(wide.index).astype("datetime64[ns]")
        wide = wide.reindex(index=index, columns=list(cols))
        if wide.isna().any().any():
            raise RuntimeError(f"missing values in Chronos column {column}")
        key = str(column).replace(".", "p")
        out[key] = np.clip(wide.to_numpy(dtype=np.float64), 0, None)
    if not out:
        raise RuntimeError(f"no numeric columns in {list(pred.columns)}")
    return out


def forecast(pipeline, values, timestamps, cols, origin: int, future_ts):
    pred = pipeline.predict_df(
        context_frame(values, timestamps, cols, origin),
        future_df=future_frame(future_ts, cols),
        prediction_length=len(future_ts),
        quantile_levels=QUANTILES,
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )
    return matrices(pred, future_ts, cols)


def main() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from chronos import Chronos2Pipeline

    train = pd.read_csv(DATA / "cell_217_train.csv", parse_dates=["timestamp"])
    test = pd.read_csv(DATA / "cell_217_test.csv", parse_dates=["timestamp"])
    cols = [c for c in train.columns if c != "timestamp"]
    values = train[cols].to_numpy(dtype=np.float64)
    timestamps = pd.DatetimeIndex(train["timestamp"])
    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    saved = {}
    normalized = timestamps.normalize()
    for day in pd.unique(normalized):
        label = str(pd.Timestamp(day).date())
        if label < "2024-12-03":
            continue
        index = np.flatnonzero(normalized == day).astype(int)
        if index[0] < 288 or len(index) < 200:
            continue
        packs = forecast(pipeline, values, timestamps, cols, int(index[0]), timestamps[index])
        for key, arr in packs.items():
            saved[f"{label}__{key}"] = arr
        print(label, list(packs), flush=True)
        np.savez_compressed(OUT / "chronos_preds.npz", **saved)
    future_ts = pd.DatetimeIndex(test["timestamp"])
    packs = forecast(pipeline, values, timestamps, cols, len(values), future_ts)
    for key, arr in packs.items():
        saved[f"test__{key}"] = arr
    np.savez_compressed(OUT / "chronos_preds.npz", **saved)
    print("CHRONOS_DUMP_DONE", len(saved), flush=True)


if __name__ == "__main__":
    main()
