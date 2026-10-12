"""Blend the current Chronos quantiles with seasonal level. Dec 6 is scored once."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import METRICS, accept_candidate, calendar_block, load_cell217, relative_mean, score_flat

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DAYS = ["2024-12-03", "2024-12-04", "2024-12-05", "2024-12-06"]
TUNE = "2024-12-04"
CONFIRM = "2024-12-05"
QUASI = "2024-12-06"
INCUMBENT = {
    "MAE": 304680.477,
    "RMSE": 727023.712,
    "MAPE": 51.128,
    "M3": 34.265,
    "M6": 33.723,
}


def wins(score, ref) -> int:
    return sum(score[name] < ref[name] for name in METRICS)


def loss(score, ref) -> float:
    return relative_mean(score, ref)


def main() -> None:
    train, test, cols, values = load_cell217(ROOT / "data")
    cpu = dict(np.load(OUT / "cpu_preds.npz"))
    chronos = dict(np.load(OUT / "chronos_preds.npz"))
    stamps = pd.DatetimeIndex(train["timestamp"])
    actual = {}
    for day in DAYS:
        actual[day] = values[np.array([str(ts.date()) == day for ts in stamps])]

    def chronos_blend(day: str) -> np.ndarray:
        return 0.5 * chronos[f"{day}__0p4"] + 0.5 * chronos[f"{day}__0p5"]

    library = {}
    for day in DAYS + ["test"]:
        base = chronos_blend(day)
        gmean = cpu[f"{day}__gmean"]
        ratio = base / np.maximum(gmean, 1.0)
        library.setdefault("chronos", {})[day] = base
        library.setdefault("lgb_mape", {})[day] = cpu[f"{day}__lgb_mape"]
        for alpha in (0.25, 0.5, 0.75):
            library.setdefault(f"season_x_{alpha}", {})[day] = gmean * np.clip(ratio, 0.4, 2.5) ** alpha
        for weight in (0.25, 0.5, 0.75):
            library.setdefault(f"chronos_{weight}", {})[day] = weight * base + (1.0 - weight) * cpu[f"{day}__lgb_mape"]

    origin = int(np.flatnonzero(np.array([str(ts.date()) == "2024-12-03" for ts in stamps]))[0])
    buckets = np.digitize(np.median(values[:origin], axis=0), np.quantile(np.median(values[:origin], axis=0), [1 / 3, 2 / 3]))
    for day in DAYS + ["test"]:
        pred = np.empty_like(library["chronos"][day])
        pred[:, buckets == 0] = library["lgb_mape"][day][:, buckets == 0]
        pred[:, buckets != 0] = library["chronos"][day][:, buckets != 0]
        library.setdefault("low_mape_high_chronos", {})[day] = pred

    ref = score_flat(actual[TUNE], library["chronos"][TUNE])
    ranked = []
    for name, series in library.items():
        score = score_flat(actual[TUNE], series[TUNE])
        ranked.append((loss(score, ref), name, score))
    ranked.sort()
    print("Dec 4")
    for item in ranked:
        print(f"  {item[1]:24} loss {item[0]:.4f} MAPE {item[2]['MAPE']:.2f} RMSE {item[2]['RMSE']:.0f}")

    chosen = ranked[0][1]
    print("FROZEN", chosen)
    score = score_flat(actual[CONFIRM], library[chosen][CONFIRM])
    base = score_flat(actual[CONFIRM], library["chronos"][CONFIRM])
    passed = chosen != "chronos" and accept_candidate(score, base)
    print("CONFIRM", chosen, "pass" if passed else "fail")
    (OUT / "hybrid_summary.json").write_text(
        json.dumps(calendar_block(chosen, passed), indent=2, default=float),
        encoding="utf-8",
    )
    print("KEEP")


if __name__ == "__main__":
    main()
