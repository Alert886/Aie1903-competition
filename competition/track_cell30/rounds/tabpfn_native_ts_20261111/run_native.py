"""Run the pinned native TabPFN-TS pipeline locally on raw perCell history."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TABPFN_NO_BROWSER", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
import torch
from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline

torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

HERE = Path(__file__).resolve().parent
HEADS = ("MAE", "RMSE", "MAPE", "MAPE_ge_300000", "MAPE_ge_1000000")
CHECKPOINT_ROOT = Path("/root/aie1903/tabpfn2_20261111/weights")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def weighted_median(support, weight, fallback):
    total = weight.sum(axis=0)
    index = (weight.cumsum(axis=0) < .5*total).sum(axis=0).clip(0, len(support)-1)
    selected = np.take_along_axis(support, index[None], axis=0)[0]
    return np.where(total > 1e-12, selected, fallback)


def heads(support, mean, levels):
    assert np.all(np.diff(support, axis=0) >= -1e-5)
    median = np.maximum(support[10], 0.)
    point = np.maximum(mean, 0.)
    mass = np.diff(np.r_[0., (levels[:-1]+levels[1:])/2, 1.])[:, None, None]
    inverse = mass/np.maximum(support, 1.)
    percentage = [weighted_median(support, inverse*mask, median)
                  for mask in (support > 0, support >= 3e5, support >= 1e6)]
    result = np.stack((median, point, *percentage))
    assert np.isfinite(result).all() and (result >= 0).all()
    return result


def frame(history, timestamps, cells):
    return pd.concat([pd.DataFrame({"item_id": f"c{i}", "timestamp": pd.to_datetime(timestamps),
                                     "target": history[:, i]}) for i in range(cells)], ignore_index=True)


def run(origin, output, smoke):
    path = HERE/"inputs"/f"{origin}.npz"
    metadata = read(path.with_suffix(".json"))
    assert metadata["input_sha256"] == sha(path) and metadata["plan_sha256"] == sha(HERE/"PLAN.json")
    assert not metadata["future_truth_present"] and not metadata["sunday_used"]
    assert metadata["max_label_weekday"] < origin-290
    checkpoint_meta = read(HERE/"checkpoint.json")
    checkpoint = CHECKPOINT_ROOT/checkpoint_meta["files"][0]["file"]
    assert sha(checkpoint) == checkpoint_meta["files"][0]["sha256"]
    levels = np.asarray(read(HERE/"PLAN.json")["quantiles"], dtype=float)
    with np.load(path, allow_pickle=False) as data:
        history, timestamps, future_times = [data[k].copy() for k in ("history", "timestamps", "future_timestamps")]
    cells = 1 if smoke else 30
    context = frame(history, timestamps, cells)
    future = frame(np.full((289, cells), np.nan), future_times, cells)
    assert future.target.isna().all()
    for seed in ((1903,) if smoke else (1903, 42)):
        file = output/f"{origin}_s{seed}.npz"
        if not smoke and file.exists():
            raise FileExistsError(file)
        started = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        config = {"model_path": str(checkpoint), "device": "cuda", "n_estimators": 2,
                  "random_state": seed, "fit_mode": "fit_with_cache", "inference_precision": torch.float32,
                  "enable_torch_compile": False, "n_preprocessing_jobs": 1, "show_progress_bar": False}
        pipeline = TabPFNTSPipeline(max_context_length=576, tabpfn_mode=TabPFNMode.LOCAL,
            tabpfn_output_selection="mean", tabpfn_model_config=config, num_workers_per_gpu=1, compile=False)
        print(origin, seed, "NATIVE_PIPELINE", len(history), cells, flush=True)
        prediction = pipeline.predict_df(context_df=context, future_df=future, quantiles=levels.tolist())
        table = prediction if {"item_id", "timestamp"}.issubset(prediction.columns) else prediction.reset_index()
        assert not table.duplicated(["item_id", "timestamp"]).any()
        support, means = [], []
        q_columns = [next(c for c in table.columns if c not in ("item_id", "timestamp", "target") and
                         abs(float(c)-level) < 1e-12) for level in levels]
        for i in range(cells):
            part = table.loc[table.item_id == f"c{i}"].sort_values("timestamp")
            assert len(part) == 289
            np.testing.assert_array_equal(pd.to_datetime(part.timestamp).astype("int64"), future_times)
            support.append(part[q_columns].to_numpy(float).T)
            means.append(part.target.to_numpy(float))
        support = np.stack(support, axis=-1)
        means = np.stack(means, axis=-1)
        output_heads = heads(support, means, levels)
        assert output_heads.shape == (5, 289, cells)
        if smoke:
            write(output/"smoke.json", {"input_sha256": sha(path), "script_sha256": sha(Path(__file__)),
                 "shape": list(output_heads.shape), "quantile_columns": [str(c) for c in q_columns],
                 "timestamps_aligned": True, "finite": True, "scored": False,
                 "seconds": time.perf_counter()-started})
            print("SMOKE_COMPLETE", flush=True)
        else:
            np.savez_compressed(file, cell30=output_heads, support=support, native_mean=np.maximum(means, 0.),
                                levels=levels, future_timestamps=future_times)
            write(file.with_suffix(".json"), {"origin": origin, "seed": seed, "heads": HEADS,
                 "input_sha256": sha(path), "forecast_sha256": sha(file), "script_sha256": sha(Path(__file__)),
                 "plan_sha256": sha(HERE/"PLAN.json"), "checkpoint_sha256": checkpoint_meta["files"][0]["sha256"],
                 "context_rows_perCell": len(history), "cells": cells, "max_label_weekday": metadata["max_label_weekday"],
                 "mode": "LOCAL", "point_selection": "mean", "seconds": time.perf_counter()-started,
                 "scored": False})
            print(origin, seed, "FINISHED", round(time.perf_counter()-started, 2), flush=True)
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins", type=int, nargs="+", default=[861, 1150])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.is_available()
    assert importlib.metadata.version("tabpfn") == "9.2.0"
    assert importlib.metadata.version("tabpfn-time-series") == "1.4.0"
    output = HERE/("smoke" if args.smoke else "trained")
    output.mkdir(exist_ok=True)
    write(output/"environment.json", {"python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "gpu": torch.cuda.get_device_name(0),
        "script_sha256": sha(Path(__file__)),
        "packages": {d.metadata["Name"]:d.version for d in importlib.metadata.distributions()}})
    for origin in args.origins:
        run(origin, output, args.smoke)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
