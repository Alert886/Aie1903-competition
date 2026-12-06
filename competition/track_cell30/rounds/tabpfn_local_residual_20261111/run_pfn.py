"""Offline TabPFN-v2 inference on fixed causal context and feature arrays."""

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

import numpy as np
import torch
from tabpfn import TabPFNRegressor
from torch.nn.attention import SDPBackend, sdpa_kernel


HERE = Path(__file__).resolve().parent
HEADS = ("MAE", "RMSE", "MAPE", "MAPE_ge_300000", "MAPE_ge_1000000")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def weighted_median(support, weights, fallback):
    assert np.all(np.diff(support, axis=0) >= -1e-6)
    total = weights.sum(axis=0)
    index = (weights.cumsum(axis=0) < .5*total).sum(axis=0).clip(0, len(support)-1)
    point = np.take_along_axis(support, index[None], axis=0)[0]
    return np.where(total > 1e-12, point, fallback)


def physical_heads(native, reference, scale, levels):
    support = reference[None]+scale[None]*np.asarray(native["quantiles"], dtype=float).reshape(len(levels), *reference.shape)
    mean = np.maximum(reference+scale*np.asarray(native["mean"], dtype=float).reshape(reference.shape), 0.)
    median = np.maximum(reference+scale*np.asarray(native["median"], dtype=float).reshape(reference.shape), 0.)
    mass = np.diff(np.r_[0., (levels[:-1]+levels[1:])/2, 1.])[:, None, None]
    assert np.isclose(mass.sum(), 1.)
    inverse = mass/np.maximum(support, 1.)
    actions = [weighted_median(support, inverse*mask, reference)
               for mask in (support > 0, support >= 3e5, support >= 1e6)]
    heads = np.stack((median, mean, *actions))
    assert heads.shape == (5, 289, 30) and np.isfinite(heads).all() and (heads >= 0).all()
    return heads, support, mean, median


def model(checkpoint, seed):
    return TabPFNRegressor(model_path=checkpoint, device="cuda", n_estimators=2,
        random_state=seed, fit_mode="fit_with_cache", inference_precision=torch.float32,
        enable_torch_compile=False, n_preprocessing_jobs=4, show_progress_bar=False)


def run(origin, output, smoke):
    path = HERE/"inputs"/f"{origin}.npz"
    info = read(path.with_suffix(".json"))
    assert info["input_sha256"] == sha(path) and info["plan_sha256"] == sha(HERE/"PLAN.json")
    assert not info["future_truth_present"] and not info["sunday_labels_used"]
    checkpoint_info = read(HERE/"checkpoint.json")
    file_info = checkpoint_info["files"][0]
    checkpoint = HERE/"weights"/file_info["file"]
    assert sha(checkpoint) == file_info["sha256"]
    levels = np.asarray(read(HERE/"PLAN.json")["quantiles"], dtype=float)
    with np.load(path, allow_pickle=False) as data:
        future_x = data["future_x"].copy()
        reference, scale = data["future_ref"].copy(), data["future_scale"].copy()
        contexts = {seed:(data[f"s{seed}_x"].copy(), data[f"s{seed}_target"].copy()) for seed in (1903, 42)}
    for seed, (x, target) in contexts.items():
        if smoke and seed != 1903:
            continue
        destination = output/f"{origin}_s{seed}.npz"
        if not smoke and destination.exists():
            raise FileExistsError(destination)
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        predictor = model(checkpoint, seed)
        current_x, current_y = (x[:128], target[:128]) if smoke else (x, target)
        query = future_x.reshape(-1, future_x.shape[-1])
        if smoke:
            query = query[:16]
        print(origin, seed, "FIT", current_x.shape, flush=True)
        with sdpa_kernel(SDPBackend.MATH):
            predictor.fit(current_x, current_y)
            print(origin, seed, "PREDICT", query.shape, flush=True)
            native = predictor.predict(query, output_type="main", quantiles=levels.tolist())
        if smoke:
            assert np.isfinite(np.asarray(native["mean"])).all()
            assert np.asarray(native["quantiles"]).shape == (21, 16)
            write(output/"smoke.json", {"input_sha256": sha(path), "script_sha256": sha(Path(__file__)),
                  "checkpoint_sha256": file_info["sha256"], "returned_keys": list(native),
                  "quantile_shape": list(np.asarray(native["quantiles"]).shape), "finite": True,
                  "seconds": time.perf_counter()-started, "scored": False})
            print("SMOKE_COMPLETE", flush=True)
        else:
            heads, support, mean, median = physical_heads(native, reference, scale, levels)
            np.savez_compressed(destination, cell30=heads, support=support, native_mean=mean,
                                native_median=median, levels=levels)
            write(destination.with_suffix(".json"), {"origin": origin, "seed": seed, "heads": HEADS,
                  "input_sha256": sha(path), "forecast_sha256": sha(destination),
                  "script_sha256": sha(Path(__file__)), "plan_sha256": sha(HERE/"PLAN.json"),
                  "checkpoint_sha256": file_info["sha256"], "context_rows": len(x),
                  "max_label_weekday": info["contexts"][str(seed)]["max_label_weekday"],
                  "context_fallback_used": False, "seconds": time.perf_counter()-started,
                  "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "scored": False})
            print(origin, seed, "FINISHED", round(time.perf_counter()-started, 2), flush=True)
        del predictor
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins", type=int, nargs="+", default=[861, 1150])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    output = HERE/("smoke" if args.smoke else "trained")
    output.mkdir(exist_ok=True)
    environment = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0), "script_sha256": sha(Path(__file__)),
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}
    write(output/"environment.json", environment)
    for origin in args.origins:
        run(origin, output, args.smoke)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
