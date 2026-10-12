"""Shared metrics and seasonal reducers for the 217-cell track."""
from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["MAE", "RMSE", "MAPE", "M3", "M6"]
PERIOD = 288
START_SLOT = 23 * 12  # series starts at 23:00


def score_flat(y, yhat) -> dict:
    y = np.asarray(y, dtype=np.float64)
    yhat = np.clip(np.asarray(yhat, dtype=np.float64), 0, None)
    err = yhat - y
    abs_err = np.abs(err)
    out = {
        "MAE": float(np.mean(abs_err)),
        "RMSE": float(np.sqrt(np.mean(err * err))),
    }
    pos = y > 0
    out["MAPE"] = float(np.mean(abs_err[pos] / y[pos]) * 100.0)
    for name, thr in (("M3", 3e5), ("M6", 1e6)):
        mask = y >= thr
        out[name] = float(np.mean(abs_err[mask] / y[mask]) * 100.0) if mask.any() else np.nan
        out[name + "_n"] = int(mask.sum())
    return out


def average_rank(rows: list[dict], methods: list[str], days: list[str]) -> dict[str, float]:
    """Mean rank across days and the five official metrics. Lower is better."""
    totals = {m: 0.0 for m in methods}
    used = 0
    by_day = {}
    for row in rows:
        by_day.setdefault(row["day"], {})[row["method"]] = row
    for day in days:
        block = by_day.get(day)
        if not block:
            continue
        for metric in METRICS:
            values = np.array([block[m][metric] for m in methods], dtype=np.float64)
            order = np.argsort(values, kind="mergesort")
            ranks = np.empty(len(methods), dtype=np.float64)
            ranks[order] = np.arange(1, len(methods) + 1)
            # Average exact ties.
            for value in np.unique(values):
                idx = np.flatnonzero(values == value)
                if len(idx) > 1:
                    ranks[idx] = ranks[idx].mean()
            for i, method in enumerate(methods):
                totals[method] += ranks[i]
            used += 1
    if used == 0:
        raise ValueError(f"no rows for days {days}")
    return {m: totals[m] / used for m in methods}


def load_cell217(data_dir):
    from pathlib import Path

    root = Path(data_dir)
    train = pd.read_csv(root / "cell_217_train.csv", parse_dates=["timestamp"])
    test = pd.read_csv(root / "cell_217_test.csv", parse_dates=["timestamp"])
    cols = [c for c in train.columns if c != "timestamp"]
    if cols != [f"Cell_{i:03d}" for i in range(1, 218)]:
        raise ValueError("unexpected cell columns")
    if list(test.columns) != list(train.columns):
        raise ValueError("test columns differ from train")
    values = train[cols].to_numpy(dtype=np.float64)
    if values.shape != (1728, 217):
        raise ValueError(f"unexpected train shape {values.shape}")
    if (values < 1).any() or not np.isfinite(values).all():
        raise ValueError("training values must be finite and at least 1")
    return train, test, cols, values


def day_slices(timestamps) -> list[tuple[str, np.ndarray]]:
    ts = pd.DatetimeIndex(timestamps)
    grouped = pd.Series(np.arange(len(ts))).groupby(ts.normalize()).groups
    out = []
    for day, idx in grouped.items():
        out.append((str(pd.Timestamp(day).date()), np.asarray(sorted(idx), dtype=int)))
    return out


def slot_of(index: np.ndarray) -> np.ndarray:
    return (START_SLOT + np.asarray(index, dtype=int)) % PERIOD


def _same_clock_sources(target_index: np.ndarray, origin: int) -> list[np.ndarray]:
    """Same-clock indexes strictly before origin, most recent first.

    The last forecast step cannot see lag-288 once that index falls inside the
    unknown horizon, so the next older same-clock point (lag-576, and so on)
    is kept instead. Callers must not treat layer 0 as physical lag-288.
    """
    sources = []
    for target in np.asarray(target_index, dtype=int):
        indexes = np.arange(int(target) - PERIOD, -1, -PERIOD, dtype=int)
        sources.append(indexes[indexes < origin])
    return sources


def history_cube(values: np.ndarray, target_index: np.ndarray, origin: int) -> np.ndarray:
    """Recent-first available same-clock history. Shape (lags, targets, series)."""
    values = np.asarray(values)
    target_index = np.asarray(target_index, dtype=int)
    sources = _same_clock_sources(target_index, origin)
    max_lag = max((len(source) for source in sources), default=0)
    if max_lag == 0:
        raise ValueError("no observed same-clock history")
    cube = np.full((max_lag, len(target_index), values.shape[1]), np.nan, dtype=np.float64)
    for i, indexes in enumerate(sources):
        if len(indexes):
            cube[: len(indexes), i] = values[indexes]
    return cube


def history_lag_steps(target_index: np.ndarray, origin: int) -> np.ndarray:
    """Actual age, in steps, of each history_cube layer. Zero means that layer is absent."""
    target_index = np.asarray(target_index, dtype=int)
    sources = _same_clock_sources(target_index, origin)
    max_lag = max((len(source) for source in sources), default=0)
    steps = np.zeros((max_lag, len(target_index)), dtype=np.int32)
    for i, indexes in enumerate(sources):
        if len(indexes):
            steps[: len(indexes), i] = int(target_index[i]) - indexes
    return steps


def relative_mean(score: dict, reference: dict) -> float:
    """Mean of metric ratios. Identical scores return 1, not 5."""
    ratios = []
    for name in METRICS:
        base = reference[name]
        if not np.isfinite(score[name]) or not np.isfinite(base) or base <= 0:
            raise ValueError(f"bad metric {name}")
        ratios.append(score[name] / base)
    return float(np.mean(ratios))


def accept_candidate(score: dict, reference: dict, min_relative_gain: float = 0.0, max_relative_regression: float = 0.02) -> bool:
    """Require a better average, at least three strict wins, and no metric worse than the cap."""
    ratios = [score[name] / reference[name] for name in METRICS]
    return (
        relative_mean(score, reference) < 1.0 - min_relative_gain
        and sum(score[name] < reference[name] for name in METRICS) >= 3
        and max(ratios) <= 1.0 + max_relative_regression
    )


def aligned_origins(timestamps) -> list[dict]:
    """289-step windows that start at 23:00 and stay inside the given timestamps.

    Calendar-day slices are a different task: 2024-12-06 in the training file is
    00:00–22:55 (276 steps). The submission starts at 2024-12-06 23:00 and has 289 steps.
    """
    stamps = pd.DatetimeIndex(timestamps)
    windows = []
    for start in ("2024-12-01 23:00", "2024-12-02 23:00", "2024-12-03 23:00", "2024-12-04 23:00"):
        origin = int(stamps.get_indexer([pd.Timestamp(start)])[0])
        if origin < PERIOD or origin + 289 > len(stamps):
            raise ValueError(f"{start} does not have a full 289-step label window")
        index = np.arange(origin, origin + 289)
        if stamps[origin].hour != 23 or stamps[origin].minute != 0:
            raise ValueError(f"{start} is not a 23:00 origin")
        windows.append(
            {
                "origin_index": origin,
                "origin": str(stamps[origin]),
                "horizon": 289,
                "label_end": str(stamps[index[-1]]),
                "context_points": origin,
                "target_index": index,
            }
        )
    return windows


def calendar_block(chosen: str, confirm_passes: bool, **extra) -> dict:
    """A calendar-day script may record a result, but it cannot claim adoption."""
    return {
        "chosen": chosen,
        "confirm_passes": bool(confirm_passes),
        "eligible_by_metrics": bool(confirm_passes),
        "blocked_reason": "calendar-day backtest cannot replace the candidate" if confirm_passes else None,
        "adopted": False,
        **extra,
    }


def refuse_calendar_adoption() -> None:
    raise RuntimeError(
        "日历日回测不能替换候选文件。2024-12-06 在训练集里只有 00:00–22:55 的 276 步，"
        "正式预测从 2024-12-06 23:00 起共 289 步。请先用 aligned_origins 重跑预测。"
    )


def load_namespaced(paths) -> dict[str, np.ndarray]:
    """Prefix each array with its file stem so identical suffixes cannot overwrite each other."""
    from pathlib import Path

    result = {}
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as pack:
            for key in pack.files:
                day, sep, suffix = key.partition("__")
                if not sep:
                    raise ValueError(f"unrecognized key {key}")
                name = f"{day}__{path.stem}__{suffix}"
                if name in result:
                    raise ValueError(f"duplicate cache key {name}")
                result[name] = pack[key]
    return result


def reduce_cube(cube: np.ndarray, how: str) -> np.ndarray:
    if how == "lag1":
        return cube[0]
    if how == "mean":
        return np.nanmean(cube, axis=0)
    if how == "median":
        return np.nanmedian(cube, axis=0)
    if how == "gmean":
        return np.exp(np.nanmean(np.log(np.clip(cube, 1.0, None)), axis=0))
    if how.startswith("gmean") and how[5:].isdigit():
        k = int(how[5:])
        return np.exp(np.nanmean(np.log(np.clip(cube[:k], 1.0, None)), axis=0))
    if how == "trim_gmean":
        n_lag, n_time, n_series = cube.shape
        out = np.empty((n_time, n_series), dtype=np.float64)
        for i in range(n_time):
            block = cube[:, i, :]
            for n in range(n_series):
                obs = block[:, n]
                obs = obs[np.isfinite(obs)]
                if obs.size >= 4:
                    obs = np.sort(obs)[1:-1]
                out[i, n] = np.exp(np.mean(np.log(np.clip(obs, 1.0, None))))
        return out
    raise KeyError(how)


def blend(left: np.ndarray, right: np.ndarray, weight: float) -> np.ndarray:
    return weight * left + (1.0 - weight) * right
