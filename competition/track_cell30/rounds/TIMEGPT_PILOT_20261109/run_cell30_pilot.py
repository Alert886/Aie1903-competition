"""Compare TimeGPT and the historical Frozen baseline over all 30 cells."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK.parent / "grid273_timegpt_20261109"))
from run_pilot import FREQUENCY, HORIZON, MODEL, ORIGIN, STEPS, execute, sha, write_json


def score(truth, prediction):
    error = np.abs(truth - prediction)
    return {
        "MAE": float(error.mean()),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        **{
            name: float(100 * np.mean(error[mask] / truth[mask]))
            for name, mask in (("MAPE", truth > 0), ("MAPE_ge_300000", truth >= 300_000),
                               ("MAPE_ge_1000000", truth >= 1_000_000))
        },
    }


def prepare():
    source = WORK.parent / "cell30_score_upgrade_20261108/data/cell_30_train.csv"
    frame = pd.read_csv(source, parse_dates=["timestamp"])
    timestamps = pd.date_range(frame.timestamp.iloc[0], periods=len(frame), freq=FREQUENCY)
    if frame.shape != (ORIGIN + HORIZON, 31) or not pd.DatetimeIndex(frame.timestamp).equals(timestamps):
        raise ValueError("Unexpected Cell30 shape or timestamp grid")
    values = frame.iloc[:, 1:].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Cell traffic must be finite and nonnegative")
    aliases = [f"series_{i:02d}" for i in range(values.shape[1])]
    history = pd.DataFrame(values[:ORIGIN], columns=aliases)
    history.insert(0, "ds", timestamps[:ORIGIN])
    request = history.melt(id_vars="ds", var_name="unique_id", value_name="y")
    future = timestamps[ORIGIN:]
    truth = values[ORIGIN:]
    cache = WORK / f"prediction_{ORIGIN}.npy"
    manifest = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    if sha(cache) != manifest["prediction_hashes"][str(ORIGIN)]:
        raise ValueError("Frozen forecast hash mismatch")
    baseline = np.load(cache, allow_pickle=False)
    if baseline.shape != truth.shape or not np.isfinite(baseline).all():
        raise ValueError("Unexpected Frozen forecast")
    plan = dict(
        track="Cell30", model=MODEL, sdk="nixtla==0.9.0", finetune_steps=list(STEPS), finetune_depth=1,
        origin=ORIGIN, frequency=FREQUENCY, horizon=HORIZON, series=frame.columns[1:].tolist(),
        latest_input=str(timestamps[ORIGIN - 1]), first_validation=str(future[0]),
        data_sha256=sha(source), frozen_sha256=sha(cache), input_points_per_arm=len(request),
        output_points_per_arm=truth.size, historical_pilot=True,
        blend=dict(lower=300_000, upper=1_000_000, max_timegpt_weight=0.5),
    )
    return plan, request, aliases, future, truth, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    plan, request, aliases, future, truth, baseline = prepare()
    saved = WORK / "pilot_plan.json"
    if saved.exists() and json.loads(saved.read_text(encoding="utf-8")) != plan:
        raise ValueError("Pilot inputs changed since the saved plan")
    write_json("pilot_plan.json", plan, WORK)
    baselines = {"frozen": score(truth, baseline)}
    if not args.run:
        print(json.dumps(dict(plan=plan, scores=baselines), indent=2))
        return
    execute(plan, request, aliases, future, truth, baselines, output_dir=WORK, score_forecast=score)
    if json.loads((WORK / "status.json").read_text(encoding="utf-8"))["state"] != "completed":
        return
    result = json.loads((WORK / "pilot_results.json").read_text(encoding="utf-8"))
    lower = np.log10(plan["blend"]["lower"])
    upper = np.log10(plan["blend"]["upper"])
    weight = plan["blend"]["max_timegpt_weight"] * np.clip((np.log10(np.maximum(baseline, 1.0)) - lower) / (upper - lower), 0, 1)
    result["blend_scores"] = {}
    for arm in ("zero_shot", "finetuned"):
        prediction = np.load(WORK / f"{MODEL}_{arm}.npy", allow_pickle=False)
        result["blend_scores"][arm] = score(truth, baseline + weight * (prediction - baseline))
    write_json("pilot_results.json", result, WORK)


if __name__ == "__main__":
    main()
