"""Add TimesFM-3 to the Chronos blend. December 6 is scored once."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import METRICS, accept_candidate, calendar_block, load_cell217, relative_mean, score_flat

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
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


def main() -> None:
    train, test, cols, values = load_cell217(ROOT / "data")
    chronos = dict(np.load(OUT / "chronos_preds.npz"))
    times = dict(np.load(OUT / "timesfm_preds.npz"))
    stamps = pd.DatetimeIndex(train["timestamp"])

    def actual(day: str) -> np.ndarray:
        return values[np.array([str(ts.date()) == day for ts in stamps])]

    def bundle(day: str) -> dict[str, np.ndarray]:
        base = 0.5 * chronos[f"{day}__0p4"] + 0.5 * chronos[f"{day}__0p5"]
        q50 = times[f"{day}__q50"]
        q40 = times[f"{day}__q40"]
        out = {
            "chronos": base,
            "tfm50": q50,
            "tfm40": q40,
            "tfm_avg": 0.5 * q40 + 0.5 * q50,
        }
        for weight in (0.25, 0.5, 0.75):
            out[f"tfm50_{weight}"] = weight * q50 + (1.0 - weight) * base
            out[f"tfm40_{weight}"] = weight * q40 + (1.0 - weight) * base
            out[f"tfmavg_{weight}"] = weight * out["tfm_avg"] + (1.0 - weight) * base
        return out

    days = [TUNE, CONFIRM, QUASI, "test"]
    library = {name: {} for name in bundle(TUNE)}
    for day in days:
        for name, pred in bundle(day).items():
            library[name][day] = pred

    ref = score_flat(actual(TUNE), library["chronos"][TUNE])
    ranked = []
    for name, series in library.items():
        score = score_flat(actual(TUNE), series[TUNE])
        ranked.append((relative_mean(score, ref), name, score))
    ranked.sort()
    print("Dec 4")
    for loss, name, score in ranked:
        print(f"  {name:16} loss {loss:.4f} MAPE {score['MAPE']:.2f} RMSE {score['RMSE']:.0f} MAE {score['MAE']:.0f}")

    chosen = ranked[0][1]
    print("FROZEN", chosen)
    score = score_flat(actual(CONFIRM), library[chosen][CONFIRM])
    base = score_flat(actual(CONFIRM), library["chronos"][CONFIRM])
    passed = chosen != "chronos" and accept_candidate(score, base)
    print("CONFIRM", chosen, "pass" if passed else "fail", "wins", wins(score, base))
    (OUT / "timesfm_summary.json").write_text(
        json.dumps(calendar_block(chosen, passed), indent=2, default=float),
        encoding="utf-8",
    )
    print("KEEP")


if __name__ == "__main__":
    main()
