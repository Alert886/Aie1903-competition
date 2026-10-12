"""Zero-shot Chronos-2 on the 5090, compared with the frozen CPU forecast.

The blend weight is chosen on 2024-12-05 only. 2024-12-06 can veto the blend
when its MAPE is materially worse than the CPU forecast. This script does not
submit anything.
"""
from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from common import PERIOD, refuse_calendar_adoption, score_flat

ROOT = Path("/root/aie1903")
DATA = ROOT / "data"
OUT = ROOT / "results"
SELECT_DAY = "2024-12-05"
QUASI_DAY = "2024-12-06"


def tod_features(frame: pd.DataFrame) -> pd.DataFrame:
    slot = frame["timestamp"].dt.hour * 12 + frame["timestamp"].dt.minute // 5
    angle = 2 * np.pi * slot.to_numpy() / PERIOD
    frame = frame.copy()
    frame["sin_tod"] = np.sin(angle)
    frame["cos_tod"] = np.cos(angle)
    return frame


def long_context(values, timestamps, cols, start: int, end: int) -> pd.DataFrame:
    pieces = []
    ts = timestamps[start:end]
    for i, name in enumerate(cols):
        pieces.append(pd.DataFrame({"id": name, "timestamp": ts, "target": values[start:end, i]}))
    return tod_features(pd.concat(pieces, ignore_index=True))


def long_future(timestamps, cols) -> pd.DataFrame:
    pieces = []
    for name in cols:
        pieces.append(pd.DataFrame({"id": name, "timestamp": timestamps}))
    return tod_features(pd.concat(pieces, ignore_index=True))


def quantile_column(frame: pd.DataFrame) -> str:
    for name in ("0.5", "target", "mean", "predictions"):
        if name in frame.columns:
            return name
    numeric = [c for c in frame.columns if c not in ("id", "timestamp", "item_id")]
    if not numeric:
        raise RuntimeError(f"no prediction column in {list(frame.columns)}")
    return numeric[len(numeric) // 2]


def to_matrix(pred: pd.DataFrame, timestamps, cols) -> np.ndarray:
    column = quantile_column(pred)
    wide = pred.pivot(index="timestamp", columns="id", values=column)
    wide = wide.reindex(index=pd.DatetimeIndex(timestamps), columns=list(cols))
    if wide.isna().any().any():
        raise RuntimeError(f"Chronos prediction has missing values in column {column}")
    return wide.to_numpy(dtype=np.float64)


def predict_block(pipeline, values, timestamps, cols, context_end: int, future_ts, use_cov: bool):
    context = long_context(values, timestamps, cols, 0, context_end)
    future = long_future(future_ts, cols)
    if not use_cov:
        context = context[["id", "timestamp", "target"]]
        future = future[["id", "timestamp"]]
    pred = pipeline.predict_df(
        context,
        future_df=future,
        prediction_length=len(future_ts),
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )
    return np.clip(to_matrix(pred, future_ts, cols), 0, None)


def predict(pipeline, values, timestamps, cols, context_end: int, future_ts, use_cov: bool):
    try:
        return predict_block(pipeline, values, timestamps, cols, context_end, future_ts, use_cov)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower() and "CUDA" not in str(exc):
            raise
        import torch

        torch.cuda.empty_cache()
        batches = []
        size = 40
        for start in range(0, len(cols), size):
            block_cols = cols[start : start + size]
            block_values = values[:, start : start + size]
            batches.append(
                predict_block(pipeline, block_values, timestamps, block_cols, context_end, future_ts, use_cov)
            )
        return np.concatenate(batches, axis=1)


def metric_wins(challenger: dict, baseline: dict) -> int:
    return sum(challenger[name] < baseline[name] for name in ("MAE", "RMSE", "MAPE", "M3", "M6"))


def main() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from chronos import Chronos2Pipeline

    train = pd.read_csv(DATA / "cell_217_train.csv", parse_dates=["timestamp"])
    test = pd.read_csv(DATA / "cell_217_test.csv", parse_dates=["timestamp"])
    cols = [c for c in train.columns if c != "timestamp"]
    values = train[cols].to_numpy(dtype=np.float64)
    timestamps = pd.DatetimeIndex(train["timestamp"])
    lgb_test = np.load(OUT / "cpu_test.npy")
    lgb_holdout = {
        SELECT_DAY: np.load(OUT / "lgb_l1_2024-12-05.npy"),
        QUASI_DAY: np.load(OUT / "lgb_l1_2024-12-06.npy"),
    }

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    use_cov = True
    chronos_holdout = {}
    actual = {}
    normalized = timestamps.normalize()
    day_index = {
        str(pd.Timestamp(day).date()): np.flatnonzero(normalized == day).astype(int)
        for day in pd.unique(normalized)
    }
    for day in (SELECT_DAY, QUASI_DAY):
        index = day_index[day]
        origin = int(index[0])
        future_ts = timestamps[index]
        print(day, "origin", timestamps[origin], "n", len(index))
        try:
            pred = predict(pipeline, values, timestamps, cols, origin, future_ts, use_cov)
        except Exception:
            traceback.print_exc()
            use_cov = False
            pred = predict(pipeline, values, timestamps, cols, origin, future_ts, use_cov)
        chronos_holdout[day] = pred
        actual[day] = values[index]
        print(day, "chronos", {k: round(v, 3) for k, v in score_flat(values[index], pred).items() if not k.endswith("_n")})
        print(day, "cpu", {k: round(v, 3) for k, v in score_flat(values[index], lgb_holdout[day]).items() if not k.endswith("_n")})

    weights = [0.0, 0.25, 0.5, 0.75, 1.0]
    select_scores = {}
    for weight in weights:
        mixed = weight * chronos_holdout[SELECT_DAY] + (1.0 - weight) * lgb_holdout[SELECT_DAY]
        select_scores[weight] = score_flat(actual[SELECT_DAY], mixed)
        print("select weight", weight, {k: round(select_scores[weight][k], 3) for k in ("MAE", "RMSE", "MAPE", "M3", "M6")})
    baseline = select_scores[0.0]
    best_weight = max(weights, key=lambda w: (metric_wins(select_scores[w], baseline), -select_scores[w]["MAPE"]))
    if metric_wins(select_scores[best_weight], baseline) < 3:
        best_weight = 0.0

    quasi_mix = best_weight * chronos_holdout[QUASI_DAY] + (1.0 - best_weight) * lgb_holdout[QUASI_DAY]
    quasi_score = score_flat(actual[QUASI_DAY], quasi_mix)
    quasi_cpu = score_flat(actual[QUASI_DAY], lgb_holdout[QUASI_DAY])
    if quasi_score["MAPE"] > quasi_cpu["MAPE"] * 1.15 or metric_wins(quasi_score, quasi_cpu) < 3:
        best_weight = 0.0
        quasi_score = quasi_cpu

    future_ts = pd.DatetimeIndex(test["timestamp"])
    chronos_test = predict(pipeline, values, timestamps, cols, len(values), future_ts, use_cov)
    final = best_weight * chronos_test + (1.0 - best_weight) * lgb_test
    submission = pd.concat(
        [test[["timestamp"]].reset_index(drop=True), pd.DataFrame(np.clip(final, 0, None), columns=cols)],
        axis=1,
    )
    path = OUT / "cell_217_candidate.csv"
    refuse_calendar_adoption()
    submission.to_csv(path, index=False)
    summary = {
        "chronos_weight": best_weight,
        "used_time_covariates": use_cov,
        "select_day": {str(k): select_scores[k] for k in select_scores},
        "quasi_cpu": quasi_cpu,
        "quasi_chosen": quasi_score,
        "submission": str(path),
    }
    (OUT / "gpu_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("GPU_DONE", json.dumps({"weight": best_weight, "quasi_mape": quasi_score["MAPE"]}))


if __name__ == "__main__":
    main()
