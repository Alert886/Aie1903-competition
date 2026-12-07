"""Verify the archived data and recompute the Grid273 TimeGPT metrics locally."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PILOT = ROOT / "grid273_timegpt_20261109"


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for row in manifest["files"]:
        path = ROOT / row["path"]
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise ValueError(f"Archive content mismatch: {row['path']}")

    results = json.loads((PILOT / "pilot_results.json").read_text(encoding="utf-8"))
    plan = results["plan"]
    history = pd.read_csv(PILOT / "request_history.csv", parse_dates=["ds"])
    with np.load(PILOT / "evaluation_panel.npz", allow_pickle=False) as data:
        truth = data["truth"]
        assert truth.shape == (plan["horizon"], len(plan["series"]))
        assert data["series"].tolist() == plan["series"]
        assert len(history) == plan["input_points_per_arm"]
        assert history.ds.max() == pd.Timestamp(plan["latest_input"])
        assert history.ds.max() < pd.Timestamp(data["timestamps"][0])
        for name, expected in results["scores"].items():
            prediction = data[name]
            if name in ("zero_shot", "finetuned"):
                np.testing.assert_array_equal(prediction, np.load(PILOT / f"{plan['model']}_{name}.npy", allow_pickle=False))
            check_scores(truth, prediction, expected)
        for name, row in results["exploratory_blend"]["arms"].items():
            weight = np.clip(np.log10(np.maximum(data["v12"], 1)) - 4, 0, 1) / 2
            blended = (1 - weight) * data["v12"] + weight * data[name]
            np.testing.assert_array_equal(blended, data[f"blend_{name}"])
            check_scores(truth, blended, row["scores"])
            positive = truth > 0
            relative = np.abs(truth[positive] - data[name][positive]) / truth[positive]
            share = relative[truth[positive] < 10_000].sum() / relative.sum()
            np.testing.assert_allclose(share, row["timegpt_mape_numerator_share_true_below_10000"], rtol=1e-12)
    print(f"Verified {len(manifest['files'])} archived files and all six metric rows.")


def check_scores(truth, prediction, expected):
    error = np.abs(truth - prediction)
    scores = [error.mean(), np.sqrt(np.mean(error ** 2))]
    for mask in (truth > 0, truth >= 10_000, truth >= 100_000):
        scores.append(np.mean(100 * error[mask] / truth[mask]))
    names = ("MAE", "RMSE", "MAPE", "MAPE_ge_10000", "MAPE_ge_100000")
    np.testing.assert_allclose(scores, [expected[name] for name in names], rtol=1e-12)


if __name__ == "__main__":
    main()
