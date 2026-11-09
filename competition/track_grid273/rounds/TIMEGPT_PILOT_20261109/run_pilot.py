"""Run a two-arm TimeGPT pilot on a historical Grid273 window."""

import argparse
import getpass
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


WORK = Path(__file__).resolve().parent
REFERENCE = WORK.parent / "grid273_score_upgrade_20261108"
sys.path.insert(0, str(REFERENCE))
from verify_grid_budget import NAMES, metrics, replay, sha

ORIGIN = 1439
HORIZON = 289
SERIES_COUNT = 24
MODEL = "timegpt-2.1"
STEPS = (0, 5)
FREQUENCY = "5min"


def write_json(name, payload, output_dir=WORK):
    destination = output_dir / name
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)


def prepare():
    grid = REFERENCE / "dependencies/gridroot"
    source = grid / "input/data/grid_train.csv"
    frame = pd.read_csv(source, parse_dates=["timestamp"])
    expected = pd.date_range(frame.timestamp.iloc[0], periods=len(frame), freq=FREQUENCY)
    if len(frame) < ORIGIN + HORIZON or not pd.DatetimeIndex(frame.timestamp).equals(expected):
        raise ValueError("Expected contiguous 5-minute history and a full validation window")

    values = frame.iloc[:, 1:].to_numpy(dtype=float)
    history = values[:ORIGIN]
    truth = values[ORIGIN:ORIGIN + HORIZON]
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Grid traffic must be finite and nonnegative")

    # Sample across the entire traffic range using only pre-cutoff observations.
    ordered = np.argsort(history.mean(axis=0), kind="stable")
    sample = ordered[np.linspace(0, len(ordered) - 1, SERIES_COUNT, dtype=int)]
    aliases = [f"series_{i:02d}" for i in range(SERIES_COUNT)]
    wide = pd.DataFrame(history[:, sample], columns=aliases)
    wide.insert(0, "ds", frame.timestamp.iloc[:ORIGIN].to_numpy())
    request = wide.melt(id_vars="ds", var_name="unique_id", value_name="y")
    future = expected[ORIGIN:ORIGIN + HORIZON]

    v5 = np.load(grid / f"v5_reference_windows_20261107/prediction_{ORIGIN}.npy", allow_pickle=False)
    members = np.load(REFERENCE / f"r8_budget_aligned/members_{ORIGIN}.npy", allow_pickle=False)
    selected = json.loads((REFERENCE / "r8_v5_budget_fusion/selection.json").read_text())["selected"]
    v12 = replay(v5, members, selected["weights"])
    np.testing.assert_allclose(v12, np.load(REFERENCE / "r8_v5_budget_fusion/overall_one_prediction_1439.npy", allow_pickle=False), rtol=1e-13, atol=1e-7)

    plan = dict(
        model=MODEL, sdk="nixtla==0.9.0", finetune_steps=list(STEPS), finetune_depth=1,
        origin=ORIGIN, frequency=FREQUENCY, horizon=HORIZON,
        latest_input=str(expected[ORIGIN - 1]), first_validation=str(future[0]),
        series=[str(frame.columns[i + 1]) for i in sample], data_sha256=sha(source),
        input_points_per_arm=len(request), output_points_per_arm=len(future) * len(aliases),
        historical_pilot=True,
    )
    return plan, request, aliases, future, truth[:, sample], v5[:, sample], v12[:, sample]


def align_response(response, aliases, future):
    response = response[["unique_id", "ds", "TimeGPT"]].copy()
    response["ds"] = pd.to_datetime(response["ds"])
    matrix = response.pivot(index="ds", columns="unique_id", values="TimeGPT")
    if not matrix.index.equals(future) or set(matrix.columns) != set(aliases):
        raise ValueError("Service returned unexpected series IDs or forecast timestamps")
    raw = matrix.loc[:, aliases].to_numpy(dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("Service returned non-finite forecasts")
    return np.maximum(raw, 0.0)


def score(truth, prediction):
    return dict(zip(NAMES, metrics(truth, prediction).tolist()))


def run(plan, request, aliases, future, truth, baselines, *, output_dir=WORK, score_forecast=score):
    from nixtla import NixtlaClient

    write_json("status.json", {"state": "awaiting_key"}, output_dir)
    print(f"TimeGPT pilot: {len(aliases)} historical series, up to two forecast calls.")
    print("Entering the key starts requests to Nixtla cloud using your account quota.")
    key = os.getenv("NIXTLA_API_KEY") or getpass.getpass("Nixtla API key (hidden): ")
    if not key.strip():
        write_json("status.json", {"state": "cancelled"}, output_dir)
        return
    client = NixtlaClient(api_key=key.strip(), base_url="https://api.nixtla.io", timeout=180, max_retries=1)

    result = dict(plan=plan, scores=dict(baselines))
    for steps in STEPS:
        label = "zero_shot" if steps == 0 else "finetuned"
        cache = output_dir / f"{MODEL}_{label}.npy"
        if cache.exists():
            prediction = np.load(cache, allow_pickle=False)
            if prediction.shape != truth.shape or not np.isfinite(prediction).all():
                raise ValueError("Invalid cached forecast")
        else:
            print(f"Requesting {label} forecast...", flush=True)
            write_json("status.json", {"state": "requesting", "arm": label}, output_dir)
            response = client.forecast(
                df=request, h=HORIZON, freq=FREQUENCY, model=MODEL,
                finetune_steps=steps, finetune_depth=1, num_partitions=1,
            )
            prediction = align_response(response, aliases, future)
            temporary = cache.with_suffix(".tmp.npy")
            np.save(temporary, prediction, allow_pickle=False)
            temporary.replace(cache)
        result["scores"][label] = score_forecast(truth, prediction)
        write_json("pilot_results.json", result, output_dir)
    write_json("status.json", {"state": "completed"}, output_dir)
    print(json.dumps(result["scores"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run the two Nixtla API forecasts")
    args = parser.parse_args()
    plan, request, aliases, future, truth, v5, v12 = prepare()
    baselines = dict(v5=score(truth, v5), v12=score(truth, v12))
    saved_plan = WORK / "pilot_plan.json"
    if saved_plan.exists() and json.loads(saved_plan.read_text(encoding="utf-8")) != plan:
        raise ValueError("Pilot inputs changed since the saved plan; keep the previous run separate")
    write_json("pilot_plan.json", plan)
    if not args.run:
        print(json.dumps(dict(plan=plan, baselines=baselines), indent=2))
        return

    execute(plan, request, aliases, future, truth, baselines)


def execute(plan, request, aliases, future, truth, baselines, *, output_dir=WORK, score_forecast=score):
    try:
        run(plan, request, aliases, future, truth, baselines, output_dir=output_dir, score_forecast=score_forecast)
    except (KeyboardInterrupt, EOFError):
        write_json("status.json", {"state": "cancelled"}, output_dir)
    except Exception as error:
        # Persist the error type and HTTP status without storing request credentials or payloads.
        status = getattr(error, "status_code", None)
        if status is None:
            status = getattr(getattr(error, "response", None), "status_code", None)
        write_json("status.json", {"state": "failed", "error_type": type(error).__name__, "http_status": status}, output_dir)
        print(f"Pilot failed: {type(error).__name__} (HTTP status {status})", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
