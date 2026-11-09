"""Align Moirai validation inputs with existing Grid273 and Cell30 benchmarks."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
GRID = ROOT.parent / "grid273_score_upgrade_20261108"
CELL = ROOT.parent / "cell30_timegpt_20261109"
sys.path.insert(0, str(GRID))
from verify_grid_budget import replay, sha

ORIGINS = (861, 1150, 1439)
HORIZON = 289


def main():
    gridroot = GRID / "dependencies/gridroot"
    sources = {
        "grid273": gridroot / "input/data/grid_train.csv",
        "cell30": ROOT.parent / "cell30_score_upgrade_20261108/data/cell_30_train.csv",
    }
    grid_plan = json.loads((ROOT.parent / "grid273_timegpt_20261109/pilot_plan.json").read_text())
    cell_plan = json.loads((CELL / "pilot_plan.json").read_text())
    assert sha(sources["grid273"]) == grid_plan["data_sha256"]
    assert sha(sources["cell30"]) == cell_plan["data_sha256"]
    arrays = {}
    for track, source in sources.items():
        panel = pd.read_csv(source, parse_dates=["timestamp"])
        dates = pd.DatetimeIndex(panel.timestamp)
        assert dates.equals(pd.date_range(dates[0], periods=1728, freq="5min"))
        values = panel.iloc[:, 1:].to_numpy(float)
        assert np.isfinite(values).all() and (values >= 0).all()
        arrays[f"{track}_values"] = values
        arrays[f"{track}_series"] = panel.columns[1:].to_numpy(dtype=str)

    arrays["grid_pilot_indices"] = np.array([list(arrays["grid273_series"]).index(name) for name in grid_plan["series"]])
    grid_weights = json.loads((GRID / "r8_v5_budget_fusion/selection.json").read_text())["selected"]["weights"]
    cell_hashes = json.loads((CELL / "manifest.json").read_text())["prediction_hashes"]
    for origin in ORIGINS:
        v5 = np.load(gridroot / f"v5_reference_windows_20261107/prediction_{origin}.npy", allow_pickle=False)
        members = np.load(GRID / f"r8_budget_aligned/members_{origin}.npy", allow_pickle=False)
        arrays[f"grid273_baseline_{origin}"] = replay(v5, members, grid_weights)
        frozen = (CELL if origin == 1439 else ROOT) / f"prediction_{origin}.npy"
        assert sha(frozen) == cell_hashes[str(origin)]
        arrays[f"cell30_baseline_{origin}"] = np.load(frozen, allow_pickle=False)

    np.savez_compressed(ROOT / "validation_inputs.npz", **arrays)
    plan = dict(origins=list(ORIGINS), horizon=HORIZON, data_sha256={k: sha(v) for k, v in sources.items()},
                baselines={"grid273": "V12", "cell30": "Frozen"}, variants=["raw", "log1p"],
                forecast_quantile=0.5, input_sha256=sha(ROOT / "validation_inputs.npz"))
    (ROOT / "PLAN.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan))


if __name__ == "__main__":
    main()
