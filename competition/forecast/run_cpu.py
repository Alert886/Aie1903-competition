"""Day-ahead search for the 217-cell submission.

Selection uses 2024-12-03 and 2024-12-04 only. 2024-12-05 confirms the choice.
2024-12-06 is scored once and can veto a method whose MAPE is much worse than
the geometric-mean seasonal profile.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    METRICS,
    PERIOD,
    average_rank,
    blend,
    day_slices,
    history_cube,
    history_lag_steps,
    load_cell217,
    refuse_calendar_adoption,
    reduce_cube,
    score_flat,
    slot_of,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
SELECT_DAYS = ["2024-12-03", "2024-12-04"]
CONFIRM_DAYS = ["2024-12-05"]
QUASI_DAYS = ["2024-12-06"]
BASE_METHODS = ["lag1", "mean", "median", "gmean", "gmean2", "gmean3", "gmean4", "trim_gmean"]


def seasonal_methods(values: np.ndarray, index: np.ndarray, origin: int) -> dict[str, np.ndarray]:
    cube = history_cube(values, index, origin)
    pred = {name: reduce_cube(cube, name) for name in BASE_METHODS}
    for weight in (0.95, 0.9, 0.8, 0.7):
        pred[f"gmean_mean_{weight}"] = blend(pred["gmean"], pred["mean"], weight)
    for weight in (0.9, 0.7, 0.5):
        pred[f"gmean_median_{weight}"] = blend(pred["gmean"], pred["median"], weight)
    return pred


def per_series_choice(store, days: list[str], methods: list[str]) -> np.ndarray:
    """Pick one base method per series using average metric rank on `days`."""
    n_series = next(iter(store.values()))[days[0]].shape[1]
    totals = np.zeros((len(methods), n_series), dtype=np.float64)
    used = np.zeros(n_series, dtype=np.float64)
    for day in days:
        actual = store["actual"][day]
        for metric_name, thr in (
            ("MAE", None),
            ("RMSE", None),
            ("MAPE", 0.0),
            ("M3", 3e5),
            ("M6", 1e6),
        ):
            columns = []
            for method in methods:
                pred = store[method][day]
                err = np.abs(pred - actual)
                if thr is None and metric_name == "MAE":
                    columns.append(err.mean(axis=0))
                elif metric_name == "RMSE":
                    columns.append(np.sqrt(np.mean((pred - actual) ** 2, axis=0)))
                else:
                    mask = actual >= thr if thr else actual > 0
                    col = np.full(n_series, np.nan)
                    for n in range(n_series):
                        m = mask[:, n]
                        if m.any():
                            col[n] = np.mean(err[m, n] / actual[m, n])
                    columns.append(col)
            block = np.vstack(columns)
            for n in range(n_series):
                values = block[:, n]
                finite = np.isfinite(values)
                if not finite.any():
                    continue
                order = np.argsort(np.where(finite, values, np.inf), kind="mergesort")
                ranks = np.empty(len(methods))
                ranks[order] = np.arange(1, len(methods) + 1)
                ranks[~finite] = len(methods)
                totals[:, n] += ranks
                used[n] += 1
    totals /= np.maximum(used, 1)
    return np.argmin(totals, axis=0)


def apply_choice(store, day: str, methods: list[str], choice: np.ndarray) -> np.ndarray:
    out = np.empty_like(store[methods[0]][day])
    for method_id, method in enumerate(methods):
        cols = choice == method_id
        if cols.any():
            out[:, cols] = store[method][day][:, cols]
    return out


def lgb_matrix(values: np.ndarray, origin: int, target_index: np.ndarray):
    cube = history_cube(values, target_index, origin)
    gmean = reduce_cube(cube, "gmean")
    series_median = np.median(values[:origin], axis=0)
    lag1 = cube[0]
    lag2 = cube[1] if cube.shape[0] > 1 else np.full_like(lag1, np.nan)
    lag3 = cube[2] if cube.shape[0] > 2 else np.full_like(lag1, np.nan)
    first_lag_days = history_lag_steps(target_index, origin)[0] / PERIOD
    slots = slot_of(target_index)
    n_time, n_series = lag1.shape
    series = np.broadcast_to(np.arange(n_series), (n_time, n_series))
    frame = pd.DataFrame(
        {
            "slot": np.repeat(slots, n_series),
            "series": series.ravel().astype(np.int32),
            "log_lag1": np.log1p(np.nan_to_num(lag1, nan=0.0)).ravel(),
            "log_lag2": np.log1p(np.nan_to_num(lag2, nan=0.0)).ravel(),
            "log_lag3": np.log1p(np.nan_to_num(lag3, nan=0.0)).ravel(),
            "miss_lag1": np.isnan(lag1).ravel().astype(np.int8),
            "miss_lag2": np.isnan(lag2).ravel().astype(np.int8),
            "miss_lag3": np.isnan(lag3).ravel().astype(np.int8),
            "first_lag_days": np.broadcast_to(first_lag_days[:, None], lag1.shape).ravel().astype(np.float32),
            "log_gmean": np.log1p(gmean).ravel(),
            "log_median": np.log1p(np.broadcast_to(series_median, (n_time, n_series))).ravel(),
        }
    )
    return frame, gmean


def train_lgb(values, origin, objective: str):
    import lightgbm as lgb

    pieces_x = []
    pieces_y = []
    for name, index in day_slices(pd.date_range("2024-11-30 23:00:00", periods=len(values), freq="5min")):
        if index[0] < PERIOD or index[0] >= origin:
            continue
        usable = index[index < origin]
        if len(usable) < 200:
            continue
        frame, _ = lgb_matrix(values, int(usable[0]), usable)
        y = values[usable].ravel()
        pieces_x.append(frame)
        pieces_y.append(y)
    if not pieces_x:
        raise RuntimeError("no complete days before this origin")
    train_x = pd.concat(pieces_x, ignore_index=True)
    train_y = np.log1p(np.concatenate(pieces_y))
    dataset = lgb.Dataset(train_x, label=train_y, categorical_feature=["series"])
    params = {
        "objective": "regression_l1" if objective == "l1" else "regression",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 200,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.9,
        "lambda_l2": 1.0,
        "verbose": -1,
        "num_threads": 8,
    }
    return lgb.train(params, dataset, num_boost_round=350)


def predict_lgb(model, values, origin, target_index) -> np.ndarray:
    frame, _ = lgb_matrix(values, origin, target_index)
    pred = np.expm1(model.predict(frame))
    return np.clip(pred, 0, None).reshape(len(target_index), values.shape[1])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, test, cols, values = load_cell217(DATA)
    slices = day_slices(train["timestamp"])
    eval_days = [(name, index) for name, index in slices if index[0] >= PERIOD and len(index) >= 200]
    print("eval days", [(n, len(i)) for n, i in eval_days])

    store = {"actual": {}}
    rows = []
    seasonal_names = None
    for name, index in eval_days:
        origin = int(index[0])
        preds = seasonal_methods(values, index, origin)
        seasonal_names = list(preds)
        store["actual"][name] = values[index]
        for method, pred in preds.items():
            store.setdefault(method, {})[name] = pred
            row = score_flat(values[index], pred)
            row.update(day=name, method=method)
            rows.append(row)
        print(name, "seasonal done", len(index))

    choice = per_series_choice(store, SELECT_DAYS, BASE_METHODS)
    for name, _ in eval_days:
        pred = apply_choice(store, name, BASE_METHODS, choice)
        store.setdefault("per_series", {})[name] = pred
        row = score_flat(store["actual"][name], pred)
        row.update(day=name, method="per_series")
        rows.append(row)
    print("per-series methods", {BASE_METHODS[i]: int((choice == i).sum()) for i in range(len(BASE_METHODS))})

    import lightgbm  # noqa: F401

    for objective, method in (("l1", "lgb_l1"), ("l2", "lgb_l2")):
        for name, index in eval_days:
            origin = int(index[0])
            try:
                model = train_lgb(values, origin, objective)
            except RuntimeError:
                pred = store["gmean"][name]
            else:
                pred = predict_lgb(model, values, origin, index)
            store.setdefault(method, {})[name] = pred
            row = score_flat(values[index], pred)
            row.update(day=name, method=method)
            rows.append(row)
            print(name, method, {k: round(row[k], 3) for k in METRICS})

    methods = seasonal_names + ["per_series", "lgb_l1", "lgb_l2"]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "backtest_days.csv", index=False)

    ranks = {
        "select": average_rank(rows, methods, SELECT_DAYS),
        "confirm": average_rank(rows, methods, CONFIRM_DAYS),
        "quasi": average_rank(rows, methods, QUASI_DAYS),
    }
    chosen = min(methods, key=lambda m: ranks["select"][m])
    if ranks["confirm"][chosen] > ranks["confirm"]["gmean"] + 0.05:
        chosen = "gmean"
    quasi_mape = table[(table.day == "2024-12-06") & (table.method == chosen)]["MAPE"].iloc[0]
    gmean_mape = table[(table.day == "2024-12-06") & (table.method == "gmean")]["MAPE"].iloc[0]
    if quasi_mape > gmean_mape * 1.15:
        chosen = "gmean"

    print("CHOSEN", chosen)
    for split, ranking in ranks.items():
        ordered = sorted(ranking, key=ranking.get)
        print(split, [(m, round(ranking[m], 3)) for m in ordered[:8]])

    # Refit the chosen global method on the full training history for the real horizon.
    horizon = np.arange(len(values), len(values) + len(test))
    origin = len(values)
    if chosen in ("lgb_l1", "lgb_l2"):
        model = train_lgb(values, origin, "l1" if chosen == "lgb_l1" else "l2")
        final = predict_lgb(model, values, origin, horizon)
    elif chosen == "per_series":
        full = seasonal_methods(values, horizon, origin)
        final = np.empty((len(horizon), values.shape[1]))
        for method_id, method in enumerate(BASE_METHODS):
            cols_on = choice == method_id
            if cols_on.any():
                final[:, cols_on] = full[method][:, cols_on]
    else:
        full = seasonal_methods(values, horizon, origin)
        final = full[chosen]

    submission = pd.concat(
        [test[["timestamp"]].reset_index(drop=True), pd.DataFrame(final, columns=cols)],
        axis=1,
    )
    if submission[cols].isna().any().any():
        raise RuntimeError("submission contains NaN")
    np.save(OUT / "lgb_l1_2024-12-05.npy", store["lgb_l1"]["2024-12-05"])
    np.save(OUT / "lgb_l1_2024-12-06.npy", store["lgb_l1"]["2024-12-06"])
    np.save(OUT / "cpu_test.npy", final)
    out_path = OUT / "cell_217_candidate.csv"
    refuse_calendar_adoption()
    submission.to_csv(out_path, index=False)
    summary = {
        "chosen": chosen,
        "ranks": ranks,
        "quasi_2024_12_06": table[table.day == "2024-12-06"]
        .set_index("method")[METRICS]
        .round(4)
        .to_dict(orient="index"),
        "submission": str(out_path),
        "rows": int(len(submission)),
        "negative_clipped": True,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
