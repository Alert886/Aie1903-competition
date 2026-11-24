"""Run bounded TimeGPT requests on verified weekday-only Grid273 prefixes."""

import argparse
import getpass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WEEKDAY_SHA = "3741d4054b84a8f69bb9353ab89464fa80eaa0cba35564c0f1ca3a4bf2e40306"
ORIGINS = (576, 864, 1152)
FINAL = 1438
HORIZON = 289
MODEL = "timegpt-2.1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_grids(frame):
    # Selection is frozen by Monday alone, before any of the scored windows.
    rank = frame.iloc[:288].mean().sort_values(ascending=False, kind="stable").index
    remainder = rank[36:]
    return list(rank[:36]) + list(remainder[np.linspace(0, len(remainder) - 1, 12).round().astype(int)])


def read_weekdays(path):
    if digest(path) != WEEKDAY_SHA:
        raise ValueError("Expected the verified weekday-only file")
    frame = pd.read_csv(path, index_col=0)
    index = pd.to_datetime(frame.index)
    if (frame.shape != (1438, 273) or np.any(index.dayofweek >= 5)
            or not index.equals(pd.date_range(index[0], periods=len(index), freq="5min"))):
        raise ValueError("Input must contain contiguous Monday–Friday observations only")
    frame.index = index
    return frame


def request(client, frame, grids, origin):
    prefix = frame.iloc[:origin][grids]
    aliases = [f"series_{i:03}" for i in range(len(grids))]
    history = pd.DataFrame({
        "unique_id": np.repeat(aliases, len(prefix)),
        "ds": np.tile(prefix.index, len(aliases)),
        "y": prefix.to_numpy(float).T.ravel(),
    })
    expected = pd.date_range(pd.Timestamp(prefix.index[-1]) + pd.Timedelta(minutes=5), periods=HORIZON, freq="5min")
    print(f"Request origin={origin}, last input={prefix.index[-1]}, series={len(grids)}, points={len(history)}",
          flush=True)
    response = client.forecast(df=history, h=HORIZON, freq="5min", model=MODEL, finetune_steps=0,
                               finetune_depth=1, num_partitions=1)
    response = response.copy()
    response["ds"] = pd.to_datetime(response["ds"])
    if (len(response) != HORIZON * len(aliases)
            or set(response["unique_id"]) != set(aliases)
            or not pd.DatetimeIndex(response["ds"].unique()).sort_values().equals(expected)):
        raise ValueError("TimeGPT returned unexpected forecast coordinates")
    values = response.pivot(index="ds", columns="unique_id", values="TimeGPT").reindex(
        index=expected, columns=aliases).to_numpy(float)
    if values.shape != (HORIZON, len(grids)) or not np.isfinite(values).all():
        raise ValueError("Invalid TimeGPT point forecast")
    return np.maximum(values, 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weekday", type=Path, default=ROOT / "round66_grid273_sunday_protocol_20261104/weekday_train.csv")
    parser.add_argument("--output", type=Path, default=HERE / "inputs")
    parser.add_argument("--formal", action="store_true", help="Request the official horizon only after local acceptance")
    args = parser.parse_args()
    from nixtla import NixtlaClient
    frame = read_weekdays(args.weekday)
    grids = choose_grids(frame)
    origins = (FINAL,) if args.formal else ORIGINS
    if args.formal:
        acceptance = json.loads((HERE / "results/evaluation.json").read_text(encoding="utf-8"))
        if (not acceptance["eligible_for_formal"]
                or acceptance["selection_sha256"] != digest(HERE / "results/selection.json")):
            raise ValueError("Friday did not accept the blend")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    if manifest.exists():
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        if entries["grids"] != grids or entries["weekday_sha256"] != WEEKDAY_SHA or entries["model"] != MODEL:
            raise ValueError("Cached TimeGPT request identity changed")
    else:
        entries = {"model": MODEL, "weekday_sha256": WEEKDAY_SHA, "grids": grids, "origins": {}}
    todo = []
    for origin in origins:
        file = args.output / f"timegpt_{origin}.npy"
        previous = entries["origins"].get(str(origin))
        if previous is None:
            todo.append(origin)
        elif not file.exists() or digest(file) != previous["forecast_sha256"]:
            raise ValueError(f"Cached forecast changed at {origin}")
    if not todo:
        print("All requested forecasts are already cached")
        return
    key = getpass.getpass("Nixtla API key (hidden): ").strip()
    if not key:
        raise SystemExit("No credential supplied")
    client = NixtlaClient(api_key=key, base_url="https://api.nixtla.io", timeout=180, max_retries=1)
    del key
    for origin in todo:
        try:
            forecast = request(client, frame, grids, origin)
        except Exception as error:
            code = getattr(error, "status_code", None)
            if code is None and getattr(error, "response", None) is not None:
                code = getattr(error.response, "status_code", None)
            raise SystemExit(f"Request stopped at origin {origin}: {type(error).__name__}, HTTP {code}") from None
        file = args.output / f"timegpt_{origin}.npy"
        np.save(file, forecast, allow_pickle=False)
        entries["origins"][str(origin)] = {
            "forecast_sha256": digest(file), "input_points": origin * len(grids),
            "last_input": str(frame.index[origin - 1]),
            "forecast_start": str(pd.Timestamp(frame.index[origin - 1]) + pd.Timedelta(minutes=5)),
            "horizon": HORIZON,
        }
        manifest.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        print(f"Saved forecast origin={origin}", flush=True)


if __name__ == "__main__":
    main()
