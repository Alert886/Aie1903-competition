"""Verify the archived Cell30 pilot and recompute its five score rows."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PILOT = ROOT / "cell30_timegpt_20261109"
METRICS = ("MAE", "RMSE", "MAPE", "MAPE_ge_300000", "MAPE_ge_1000000")


def check_scores(truth, prediction, expected):
    error = np.abs(truth - prediction)
    scores = [error.mean(), np.sqrt(np.mean(error ** 2))]
    for mask in (truth > 0, truth >= 300_000, truth >= 1_000_000):
        scores.append(np.mean(100 * error[mask] / truth[mask]))
    np.testing.assert_allclose(scores, [expected[name] for name in METRICS], rtol=1e-12)


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["sha256"] or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Archive content mismatch: {entry['path']}")

    result = json.loads((PILOT / "pilot_results.json").read_text(encoding="utf-8"))
    plan = result["plan"]
    request = pd.read_csv(PILOT / "request_history.csv", parse_dates=["ds"])
    with np.load(PILOT / "evaluation_panel.npz", allow_pickle=False) as data:
        truth = data["truth"]
        assert truth.shape == (plan["horizon"], len(plan["series"]))
        assert data["series"].tolist() == plan["series"]
        assert len(request) == plan["input_points_per_arm"]
        assert request.ds.max() == pd.Timestamp(plan["latest_input"])
        assert request.ds.max() < pd.Timestamp(data["timestamps"][0])
        np.testing.assert_array_equal(data["frozen"], np.load(PILOT / f"prediction_{plan['origin']}.npy", allow_pickle=False))
        for name, expected in result["scores"].items():
            check_scores(truth, data[name], expected)

        rule = plan["blend"]
        lower, upper = np.log10([rule["lower"], rule["upper"]])
        scaled = (np.log10(np.maximum(data["frozen"], 1.0)) - lower) / (upper - lower)
        weight = rule["max_timegpt_weight"] * np.clip(scaled, 0, 1)
        for name, expected in result["blend_scores"].items():
            np.testing.assert_array_equal(data[name], np.load(PILOT / f"{plan['model']}_{name}.npy", allow_pickle=False))
            blended = data["frozen"] + weight * (data[name] - data["frozen"])
            np.testing.assert_array_equal(blended, data[f"blend_{name}"])
            check_scores(truth, blended, expected)
    print(f"Verified {len(manifest['files'])} archived files and all five score rows.")


if __name__ == "__main__":
    main()
