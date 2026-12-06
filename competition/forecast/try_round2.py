"""Score short context, lag covariates, t0, and peak-hour quantile swaps.

Selection uses 2024-12-04. 2024-12-05 confirms. --commit scores 2024-12-06 once.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import METRICS, accept_candidate, calendar_block, load_cell217, load_namespaced, relative_mean, score_flat

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIT, TUNE, CONFIRM, QUASI = "2024-12-03", "2024-12-04", "2024-12-05", "2024-12-06"
INCUMBENT = {"MAE": 303128.264, "RMSE": 728216.706, "MAPE": 46.909, "M3": 34.204, "M6": 33.326}


def wins(score: dict, ref: dict) -> int:
    return sum(score[name] < ref[name] for name in METRICS)


def loss(score: dict, ref: dict) -> float:
    return relative_mean(score, ref)


def load_optional(name: str) -> dict[str, np.ndarray]:
    path = OUT / name
    if not path.exists():
        return {}
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def slots_of(timestamps: pd.DatetimeIndex) -> np.ndarray:
    return timestamps.hour.to_numpy() * 12 + timestamps.minute.to_numpy() // 5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", action="store_true")
    args = parser.parse_args()
    train, test, cols, values = load_cell217(ROOT / "data")
    chronos = load_optional("chronos_preds.npz")
    timesfm = load_optional("timesfm_preds.npz")
    extra = load_namespaced(
        [OUT / "chronos_cov.npz", OUT / "timesfm_short.npz", OUT / "t0_cov.npz"]
    )
    stamps = pd.DatetimeIndex(train["timestamp"])
    actual, day_slots = {}, {}
    for day in (FIT, TUNE, CONFIRM, QUASI):
        mask = np.array([str(ts.date()) == day for ts in stamps])
        actual[day] = values[mask]
        day_slots[day] = slots_of(stamps[mask])
    future = pd.date_range("2024-12-06 23:00:00", periods=289, freq="5min")
    day_slots["test"] = slots_of(pd.DatetimeIndex(future))

    def base(day: str) -> np.ndarray:
        chronos_avg = 0.5 * chronos[f"{day}__0p4"] + 0.5 * chronos[f"{day}__0p5"]
        times_avg = 0.5 * timesfm[f"{day}__q40"] + 0.5 * timesfm[f"{day}__q50"]
        return 0.5 * chronos_avg + 0.5 * times_avg

    def slot_fix(day: str, pred: np.ndarray, train_days: list[str], shrink: float = 0.5) -> np.ndarray:
        correction = np.zeros(288)
        buckets = [[] for _ in range(288)]
        for source in train_days:
            resid = np.log(np.maximum(actual[source], 1.0)) - np.log(np.maximum(base(source), 1.0))
            for slot in range(288):
                chosen = day_slots[source] == slot
                if np.any(chosen):
                    buckets[slot].append(resid[chosen])
        for slot, parts in enumerate(buckets):
            if parts:
                correction[slot] = shrink * np.median(np.concatenate(parts, axis=0))
        return pred * np.exp(correction[day_slots[day]][:, None])

    past = {TUNE: [FIT], CONFIRM: [FIT, TUNE], QUASI: [FIT, TUNE, CONFIRM], "test": [FIT, TUNE, CONFIRM, QUASI]}
    forecasts: dict[str, dict[str, np.ndarray]] = {}

    def put(name: str, day: str, pred: np.ndarray) -> None:
        forecasts.setdefault(name, {})[day] = np.clip(pred, 0, None)

    high = chronos
    for day in (TUNE, CONFIRM, QUASI, "test"):
        current = base(day)
        put("current_blend", day, current)
        put("slot_0.5", day, slot_fix(day, current, past[day]))
        # Peak hours: slots with the largest absolute residual on earlier days, swapped to Chronos 0.6.
        if f"{day}__0p6" not in high and day != "test":
            continue
        resid_scale = np.zeros(288)
        counts = np.zeros(288)
        for source in past[day]:
            if f"{source}__0p6" not in high:
                continue
            resid = np.abs(np.log(np.maximum(actual[source], 1.0)) - np.log(np.maximum(base(source), 1.0)))
            for slot in range(288):
                chosen = day_slots[source] == slot
                if np.any(chosen):
                    resid_scale[slot] += resid[chosen].mean()
                    counts[slot] += 1
        order = np.argsort(-(resid_scale / np.maximum(counts, 1.0)))
        q60 = high.get(f"{day}__0p6")
        if q60 is None:
            continue
        for k in (12, 24, 48):
            pred = current.copy()
            pred[np.isin(day_slots[day], order[:k])] = q60[np.isin(day_slots[day], order[:k])]
            put(f"peak{k}", day, pred)

    for key, pred in extra.items():
        put(key, key.split("__")[0] if False else key[: key.rfind("__")] if "__w" in key or key.startswith("2024") or key.startswith("test") else key, pred)
    # extra keys are already day__suffix. Rebuild cleanly.
    forecasts = {name: series for name, series in forecasts.items() if not name.startswith("2024") and name != "test"}
    grouped: dict[str, dict[str, np.ndarray]] = {}
    for key, pred in extra.items():
        day, _, suffix = key.partition("__")
        grouped.setdefault(suffix, {})[day] = pred
    for suffix, series in grouped.items():
        if all(day in series for day in (TUNE, CONFIRM, QUASI, "test")):
            forecasts[suffix] = series

    ref = score_flat(actual[TUNE], forecasts["slot_0.5"][TUNE])
    ranked = []
    for name, series in forecasts.items():
        if TUNE not in series or CONFIRM not in series:
            continue
        score = score_flat(actual[TUNE], series[TUNE])
        ranked.append((loss(score, ref), name, score))
    ranked.sort()
    print("Dec 4 vs current slot correction")
    for item in ranked[:12]:
        print(f"  {item[1]:20} loss {item[0]:.4f} MAPE {item[2]['MAPE']:.2f} RMSE {item[2]['RMSE']:.0f}")

    chosen = ranked[0][1]
    print("FROZEN", chosen)
    if not args.commit:
        print("PENDING", chosen, "extra", sorted(extra)[:8], "n_extra", len(extra))
        return

    score = score_flat(actual[CONFIRM], forecasts[chosen][CONFIRM])
    base_score = score_flat(actual[CONFIRM], forecasts["slot_0.5"][CONFIRM])
    passed = chosen != "slot_0.5" and accept_candidate(score, base_score)
    print("CONFIRM", chosen, "pass" if passed else "fail", {k: round(score[k], 3) for k in METRICS})
    (OUT / "round2_summary.json").write_text(
        json.dumps(calendar_block(chosen, passed), indent=2, default=float),
        encoding="utf-8",
    )
    print("KEEP")


if __name__ == "__main__":
    main()
