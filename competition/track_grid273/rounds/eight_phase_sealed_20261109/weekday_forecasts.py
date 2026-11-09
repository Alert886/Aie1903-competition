"""Generate Grid273 foundation quantiles from physically weekday-only prefixes."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch


WEEKDAY_SHA = "3741d4054b84a8f69bb9353ab89464fa80eaa0cba35564c0f1ca3a4bf2e40306"
CELL30_SHA = "6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae"
ORIGINS = (288, 576, 864, 1152, 1438)
CELL30_ORIGINS = tuple(sorted((*ORIGINS, 571, 860, 1149)))
HORIZON = 289
LEVELS = [i / 10 for i in range(1, 10)]
SEED = 1903


def load_weekdays(path, weekday_sha, series):
    if hashlib.sha256(path.read_bytes()).hexdigest() != weekday_sha:
        raise ValueError("Expected the unchanged 1,438-row weekday-only file")
    frame = pd.read_csv(path, index_col=0)
    index = pd.to_datetime(frame.index)
    if (frame.shape != (1438, series) or (index.dayofweek >= 5).any()
            or not index.equals(pd.date_range(index[0], periods=len(index), freq="5min"))):
        raise ValueError("Weekday-only prefix schema or time boundary changed")
    return frame


def transformed(values, name):
    scale = np.maximum(values.mean(0), 1.)
    x = {"raw": lambda: values, "log": lambda: np.log1p(values),
         "asinh": lambda: np.arcsinh(values / scale)}[name]()
    return x.astype(np.float32), scale


def restored(values, name, scale):
    if name == "log":
        values = np.expm1(np.clip(values, -30, 23))
    elif name == "asinh":
        values = np.sinh(np.clip(values, -30, 30)) * scale[None, None, :]
    result = np.sort(np.maximum(values, 0.), axis=0).astype(np.float32)
    if result.shape != (9, HORIZON, len(scale)) or not np.isfinite(result).all():
        raise ValueError("Invalid foundation forecast")
    return result


def clock_data(start, origin):
    dates = pd.date_range(start, periods=origin + HORIZON, freq="5min")
    phase = (dates.hour * 60 + dates.minute) * (2 * np.pi / 1440)
    return dates, np.stack([np.sin(phase), np.cos(phase)]).astype(np.float32)


def chronos_forecast(model, x, dates, clock, origin):
    n = x.shape[1]
    ids = [str(i) for i in range(n)]
    def frame(index, time_features, values=None):
        data = {"id": np.repeat(ids, len(index)), "timestamp": np.tile(index, n),
                "sin_tod": np.tile(time_features[0], n), "cos_tod": np.tile(time_features[1], n)}
        if values is not None:
            data["target"] = values.T.ravel()
        return pd.DataFrame(data)
    res = model.predict_df(
        frame(dates[:origin], clock[:, :origin], x),
        future_df=frame(dates[origin:], clock[:, origin:]),
        prediction_length=HORIZON, quantile_levels=LEVELS, id_column="id",
        timestamp_column="timestamp", target="target", context_length=2048,
        batch_size=96, cross_learning=False,
    )
    return np.stack([res.pivot(index="timestamp", columns="id", values=str(q) if str(q) in res else q)
                     .reindex(index=dates[origin:], columns=ids).to_numpy() for q in LEVELS])


def times_forecast(model, x, clock):
    output = next(iter(model.predict_batch(
        contexts=[x.T], horizon=HORIZON, past_future_covariates=[clock],
        return_quantiles=True, use_symmetric_averaging=False, make_positive=True,
        sort_quantiles=True, use_znorm=False, padding_mode="none",
    )))
    return np.asarray(output.quantiles).transpose(2, 1, 0)


def toto_forecast(model, x):
    target = torch.as_tensor(x.T[None], device="cuda")
    output = model.forecast({
        "target": target, "target_mask": torch.ones_like(target, dtype=torch.bool),
        "series_ids": torch.zeros(target.shape[:2], dtype=torch.long, device="cuda"),
    }, horizon=HORIZON, decode_block_size=None, has_missing_values=False)
    return output.float().cpu().numpy().transpose(1, 2, 0, 3).reshape(-1, 9, HORIZON).transpose(1, 2, 0)


def run_family(name, folder, values, start, forecasts, origins):
    if name == "chronos":
        from chronos import Chronos2Pipeline
        model = Chronos2Pipeline.from_pretrained(str(folder / "chronos2"), local_files_only=True, device_map="cuda")
        transforms = ("raw", "log")
    elif name == "times":
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        model = TimesFM3Evaluator(ModelConfig(checkpoint_path=str(folder / "timesfm3"),
                                             per_core_batch_size=4, device="cuda"))
        transforms = ("raw", "asinh")
    else:
        from toto2 import Toto2Model
        model = Toto2Model.from_pretrained(folder / "toto1b", local_files_only=True, token=False).to("cuda").eval()
        transforms = ("raw", "asinh", "log")
    for origin in origins:
        prefix = values[:origin]
        dates, clock = clock_data(start, origin)
        for transform in transforms:
            raw = prefix if name != "toto" else prefix[origin % 32:]
            x, scale = transformed(raw, transform)
            with torch.inference_mode():
                if name == "chronos":
                    q = chronos_forecast(model, x, dates, clock, origin)
                elif name == "times":
                    q = times_forecast(model, x, clock)
                else:
                    q = toto_forecast(model, x)
            forecasts[f"{origin}_{name}_{transform}"] = restored(q, transform, scale)
            print(f"{origin} {name}_{transform} done", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weekday", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--track", choices=("grid273", "cell30"), default="grid273")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    weekday_sha, series, origins = (CELL30_SHA, 30, CELL30_ORIGINS) if args.track == "cell30" else (
        WEEKDAY_SHA, 273, ORIGINS)
    frame = load_weekdays(args.weekday, weekday_sha, series)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    values = frame.to_numpy(float)
    forecasts = {}
    for family in ("chronos", "times", "toto"):
        run_family(family, args.models, values, pd.Timestamp(frame.index[0]), forecasts, origins)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "weekday_bank.npz", **forecasts)
    (args.output / "weekday_bank.json").write_text(json.dumps({
        "weekday_file_sha256": weekday_sha, "track": args.track, "series": series,
        "seed": SEED, "device": torch.cuda.get_device_name(),
        "origins": {str(origin): {"max_observation": str(frame.index[origin - 1]),
                                   "forecast_start": str(pd.Timestamp(frame.index[origin - 1]) + pd.Timedelta(minutes=5))}
                    for origin in origins},
        "quantile_levels": LEVELS, "forecast_keys": sorted(forecasts), "torch": torch.__version__,
        "bank_sha256": hashlib.sha256((args.output / "weekday_bank.npz").read_bytes()).hexdigest(),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
