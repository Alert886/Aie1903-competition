"""Descriptive errors only; never selects or modifies a forecasting candidate."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import METRICS, load_cell217, score_flat, relative_mean


def main():
    _, _, _, values = load_cell217(ROOT / "data")
    output = {"purpose": "post-decision description; not a new selection or routing rule", "stages": {}}
    for stage in ["tune", "confirm"]:
        report = json.loads((HERE / f"distribution_run1/{stage}.json").read_text())
        origin = report["origin"]
        y = values[origin:origin+289]
        with np.load(HERE / f"distribution_run1/{stage}_predictions.npz", allow_pickle=False) as pack:
            base, pred = pack["base"], pack["candidate"]
        rows = []
        for name, start, end in [("h1-72", 0, 72), ("h73-144", 72, 144), ("h145-216", 144, 216), ("h217-289", 216, 289)]:
            ref = score_flat(y[start:end], base[start:end])
            score = score_flat(y[start:end], pred[start:end])
            rows.append({"horizons": name, "reference": ref, "candidate": score, "relative_mean": relative_mean(score, ref)})
        error_share = {}
        for name, mask in [("y_lt_300k", y < 3e5), ("y_300k_to_1m", (y >= 3e5) & (y < 1e6)), ("y_ge_1m", y >= 1e6)]:
            error_share[name] = {"n": int(mask.sum()),
              "contribution_to_delta_mae": float(np.sum((np.abs(pred-y)-np.abs(base-y))[mask]) / y.size),
              "contribution_to_delta_mse": float(np.sum(((pred-y)**2-(base-y)**2)[mask]) / y.size),
              "contribution_to_delta_mape_percentage_points": float(np.sum(((np.abs(pred-y)-np.abs(base-y))/y)[mask]) / y.size * 100)}
        output["stages"][stage] = {"horizon_slices": rows, "actual_value_slices": error_share}
    (HERE / "diagnostics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({s: {"horizon_R": [r["relative_mean"] for r in x["horizon_slices"]], "error_contributions": x["actual_value_slices"]} for s, x in output["stages"].items()}))


if __name__ == "__main__":
    main()
