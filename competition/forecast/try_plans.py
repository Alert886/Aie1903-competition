"""Try residual correction, quantile mixes, a two-head blend, and a linear adapter.

Weights and shrinkage are chosen on 2024-12-04 using fits that do not see that day.
2024-12-05 confirms. Pass --commit to score 2024-12-06 once and maybe replace the candidate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import METRICS, accept_candidate, calendar_block, load_cell217, relative_mean, score_flat

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIT = "2024-12-03"
TUNE = "2024-12-04"
CONFIRM = "2024-12-05"
QUASI = "2024-12-06"
PAST = {
    TUNE: [FIT],
    CONFIRM: [FIT, TUNE],
    QUASI: [FIT, TUNE, CONFIRM],
    "test": [FIT, TUNE, CONFIRM, QUASI],
}
INCUMBENT = {
    "MAE": 305632.461,
    "RMSE": 731277.189,
    "MAPE": 46.681,
    "M3": 34.092,
    "M6": 33.807,
}


def wins(score: dict, ref: dict) -> int:
    return sum(score[name] < ref[name] for name in METRICS)


def loss(score: dict, ref: dict) -> float:
    return relative_mean(score, ref)


def slots_for(timestamps: pd.DatetimeIndex) -> np.ndarray:
    return timestamps.hour.to_numpy() * 12 + timestamps.minute.to_numpy() // 5


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    gram = x.T @ x
    gram.flat[:: x.shape[1] + 1] += alpha
    return np.linalg.solve(gram, x.T @ y)


def design_rows(pred: np.ndarray, chronos: np.ndarray, timesfm: np.ndarray, lag1: np.ndarray, slot: np.ndarray) -> np.ndarray:
    angle = 2 * np.pi * slot / 288.0
    sin = np.repeat(np.sin(angle), pred.shape[1])
    cos = np.repeat(np.cos(angle), pred.shape[1])
    flat_pred = np.log(np.maximum(pred, 1.0)).ravel()
    gap = (np.log(np.maximum(timesfm, 1.0)) - np.log(np.maximum(chronos, 1.0))).ravel()
    level = np.log(np.maximum(lag1, 1.0)).ravel() - flat_pred
    return np.column_stack([np.ones(flat_pred.size), sin, cos, flat_pred, gap, level])


class Bundle:
    def __init__(self, chronos, timesfm, cpu, stamps, values):
        self.chronos = chronos
        self.timesfm = timesfm
        self.cpu = cpu
        self.values = values
        self.day_slots = {}
        self.actual = {}
        normalized = stamps.normalize()
        for day in [FIT, TUNE, CONFIRM, QUASI]:
            mask = np.array([str(ts.date()) == day for ts in stamps])
            self.actual[day] = values[mask]
            self.day_slots[day] = slots_for(stamps[mask])
        future = pd.date_range("2024-12-06 23:00:00", periods=289, freq="5min")
        self.day_slots["test"] = slots_for(pd.DatetimeIndex(future))

    def current(self, day: str) -> np.ndarray:
        chronos = 0.5 * self.chronos[f"{day}__0p4"] + 0.5 * self.chronos[f"{day}__0p5"]
        timesfm = 0.5 * self.timesfm[f"{day}__q40"] + 0.5 * self.timesfm[f"{day}__q50"]
        return 0.5 * chronos + 0.5 * timesfm

    def chronos_q(self, day: str, name: str) -> np.ndarray:
        return self.chronos[f"{day}__{name}"]

    def lag1(self, day: str) -> np.ndarray:
        if day == "test":
            return self.cpu["test__gmean"]
        return self.cpu[f"{day}__gmean"]


def slot_correction(bundle: Bundle, train_days: list[str]) -> np.ndarray:
    residual = []
    for day in train_days:
        pred = bundle.current(day)
        resid = np.log(np.maximum(bundle.actual[day], 1.0)) - np.log(np.maximum(pred, 1.0))
        residual.append((bundle.day_slots[day], resid))
    correction = np.zeros(288)
    for slot in range(288):
        parts = [resid[slots == slot] for slots, resid in residual if np.any(slots == slot)]
        if parts:
            correction[slot] = np.median(np.concatenate(parts, axis=0))
    return correction


def apply_slot(pred: np.ndarray, slots: np.ndarray, correction: np.ndarray, shrink: float) -> np.ndarray:
    return pred * np.exp(shrink * correction[slots][:, None])


def ridge_correction(bundle: Bundle, train_days: list[str], alpha: float) -> np.ndarray:
    rows, targets = [], []
    for day in train_days:
        pred = bundle.current(day)
        chronos = 0.5 * bundle.chronos_q(day, "0p4") + 0.5 * bundle.chronos_q(day, "0p5")
        timesfm = 0.5 * bundle.timesfm[f"{day}__q40"] + 0.5 * bundle.timesfm[f"{day}__q50"]
        rows.append(design_rows(pred, chronos, timesfm, bundle.lag1(day), bundle.day_slots[day]))
        targets.append((np.log(np.maximum(bundle.actual[day], 1.0)) - np.log(np.maximum(pred, 1.0))).ravel())
    x = np.vstack(rows)
    scale = np.std(x[:, 1:], axis=0)
    scale[scale < 1e-6] = 1.0
    x[:, 1:] /= scale
    weight = ridge_fit(x, np.concatenate(targets), alpha)
    weight[1:] /= scale
    return weight


def apply_ridge(bundle: Bundle, day: str, weight: np.ndarray) -> np.ndarray:
    pred = bundle.current(day)
    chronos = 0.5 * bundle.chronos_q(day, "0p4") + 0.5 * bundle.chronos_q(day, "0p5")
    timesfm = 0.5 * bundle.timesfm[f"{day}__q40"] + 0.5 * bundle.timesfm[f"{day}__q50"]
    x = design_rows(pred, chronos, timesfm, bundle.lag1(day), bundle.day_slots[day])
    resid = (x @ weight).reshape(pred.shape)
    resid = np.clip(resid, -0.7, 0.7)
    return pred * np.exp(resid)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", action="store_true")
    args = parser.parse_args()
    train, test, cols, values = load_cell217(ROOT / "data")
    bundle = Bundle(
        dict(np.load(OUT / "chronos_preds.npz")),
        dict(np.load(OUT / "timesfm_preds.npz")),
        dict(np.load(OUT / "cpu_preds.npz")),
        pd.DatetimeIndex(train["timestamp"]),
        values,
    )
    toto_path = OUT / "toto_preds.npz"
    toto = dict(np.load(toto_path)) if toto_path.exists() else {}

    forecasts: dict[str, dict[str, np.ndarray]] = {}

    def put(name: str, day: str, pred: np.ndarray) -> None:
        forecasts.setdefault(name, {})[day] = pred

    for day in [TUNE, CONFIRM, QUASI, "test"]:
        current = bundle.current(day)
        put("current", day, current)
        chronos_parts = {q: bundle.chronos_q(day, q) for q in ("0p3", "0p4", "0p5", "0p6")}
        times_parts = {"q40": bundle.timesfm[f"{day}__q40"], "q50": bundle.timesfm[f"{day}__q50"]}
        for q, pred in {**chronos_parts, **times_parts}.items():
            put(q, day, pred)
        for left, right, weight in (
            ("0p3", "0p5", 0.5),
            ("0p4", "0p5", 0.5),
            ("0p4", "0p6", 0.5),
            ("q40", "q50", 0.5),
        ):
            source = chronos_parts if left.startswith("0p") else times_parts
            put(f"{left}+{right}", day, weight * source[left] + (1 - weight) * source[right])
        mape_head = bundle.cpu[f"{day}__lgb_mape"]
        rmse_head = times_parts["q50"]
        for weight in (0.25, 0.5, 0.75):
            put(f"twohead_{weight}", day, weight * mape_head + (1 - weight) * rmse_head)
            put(f"q30mix_{weight}", day, weight * chronos_parts["0p3"] + (1 - weight) * current)
        if f"{day}__q50" in toto:
            for weight in (0.25, 0.5, 0.75):
                put(f"toto_{weight}", day, weight * toto[f"{day}__q50"] + (1 - weight) * current)
        corr_cache = {}
        for shrink in (0.25, 0.5, 0.75):
            corr_cache[shrink] = slot_correction(bundle, PAST[day])
            put(f"slot_{shrink}", day, apply_slot(current, bundle.day_slots[day], corr_cache[shrink], shrink))
        for alpha in (1.0, 10.0, 100.0):
            weight = ridge_correction(bundle, PAST[day], alpha)
            put(f"ridge_{alpha}", day, apply_ridge(bundle, day, weight))

    ref = score_flat(bundle.actual[TUNE], forecasts["current"][TUNE])
    ranked = []
    for name, series in forecasts.items():
        if TUNE not in series:
            continue
        score = score_flat(bundle.actual[TUNE], series[TUNE])
        ranked.append((loss(score, ref), name, score))
    ranked.sort()
    print("Dec 4")
    for item in ranked[:15]:
        print(f"  {item[1]:16} loss {item[0]:.4f} MAPE {item[2]['MAPE']:.2f} RMSE {item[2]['RMSE']:.0f}")

    chosen = ranked[0][1]
    print("FROZEN", chosen)
    if not args.commit:
        print("CHOSEN_PENDING", chosen)
        return

    score = score_flat(bundle.actual[CONFIRM], forecasts[chosen][CONFIRM])
    base = score_flat(bundle.actual[CONFIRM], forecasts["current"][CONFIRM])
    passed = chosen != "current" and accept_candidate(score, base)
    print("CONFIRM", chosen, "pass" if passed else "fail", {k: round(score[k], 3) for k in METRICS})
    (OUT / "plans_summary.json").write_text(
        json.dumps(calendar_block(chosen, passed, dec4_top=[(n, s) for _, n, s in ranked[:10]]), indent=2, default=float),
        encoding="utf-8",
    )
    print("KEEP")


if __name__ == "__main__":
    main()
