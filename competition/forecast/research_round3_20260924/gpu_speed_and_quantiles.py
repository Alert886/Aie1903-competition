"""Use existing 5090 environment. Verify same-model fast I/O and export all quantiles.

No training, downloads, submission changes, or label-based selection takes place.
"""
from __future__ import annotations
import time
PROCESS_BEGIN = time.perf_counter()
import argparse
import hashlib
import inspect
import json
import os
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research_round2_20260924"))
from common import load_cell217
from dump_chronos import context_frame, future_frame, matrices
from dump_new_models import covariates
from fast_io import predict_chronos_array
from aligned_gpu import sha

LEVELS = [round(x / 10, 1) for x in range(1, 10)]


def old_chronos(model, history, hist_ts, future_ts, cols, levels):
    output = np.empty((len(future_ts), len(cols), len(levels)))
    for i in range(0, len(cols), 32):
        names = cols[i:i+32]
        frame = model.predict_df(context_frame(history[:, i:i+32], hist_ts, names, len(history)),
                                 future_df=future_frame(future_ts, names), prediction_length=len(future_ts),
                                 quantile_levels=levels, id_column="id", timestamp_column="timestamp", target="target",
                                 batch_size=96, context_length=2048, cross_learning=False)
        pack = matrices(frame, future_ts, names)
        for k, q in enumerate(levels):
            output[:, i:i+len(names), k] = pack[str(q).replace(".", "p")]
    return output


def run_timesfm(model, history, hist_ts, future_ts):
    predictions = list(model.predict_batch(contexts=[np.ascontiguousarray(history.T, dtype=np.float32)],
                       horizon=len(future_ts), past_future_covariates=[covariates(hist_ts.append(future_ts))],
                       return_quantiles=True, use_symmetric_averaging=False, make_positive=True,
                       sort_quantiles=True, use_znorm=False, padding_mode="none"))
    q = np.asarray(predictions[0].quantiles)
    if q.shape != (217, 289, 9):
        raise ValueError(q.shape)
    return np.clip(q.transpose(1, 0, 2).astype(np.float64), 0, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chronos-path", type=Path, required=True)
    parser.add_argument("--timesfm-path", type=Path, required=True)
    parser.add_argument("--origins", nargs="+", type=int, default=[288, 576])
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE / "gpu_run1")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for o in args.origins:
        if (args.out / f"quantiles_{o}.npz").exists():
            raise FileExistsError(f"origin {o} already exported")
        if o not in [288, 576, 864, 1152]:
            raise ValueError("only predefined full validation origins are exported")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from chronos import Chronos2Pipeline
    from timesfm3 import ModelConfig, TimesFM3Evaluator
    torch.manual_seed(20260924)
    np.random.seed(20260924)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        raise RuntimeError("need an available CUDA GPU with at least 10 GiB free; leave other jobs running")
    assert torch.ones(4, device="cuda").square().sum().item() == 4
    train, test, cols, values = load_cell217(ROOT / "data")
    timestamps = pd.DatetimeIndex(pd.concat([train.timestamp, test.timestamp], ignore_index=True))
    metadata = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "numpy": np.__version__, "pandas": pd.__version__, "gpu": torch.cuda.get_device_name(),
                "data_sha256": sha(ROOT / "data/cell_217_train.csv"), "columns": cols, "seed": 20260924,
                "script_sha256": sha(__file__), "fast_io_sha256": sha(HERE / "fast_io.py"),
                "runtime_sources": {"chronos": sha(inspect.getfile(Chronos2Pipeline)), "timesfm_evaluator": sha(inspect.getfile(TimesFM3Evaluator))}}
    checkpoints = {}
    hash_start = time.perf_counter()
    for name, path in [("chronos", args.chronos_path), ("timesfm", args.timesfm_path)]:
        if not path.is_dir():
            raise ValueError(f"missing local checkpoint {path}")
        checkpoints[name] = {"path": str(path.resolve()), "files": {str(p.relative_to(path)): sha(p) for p in sorted(path.rglob("*"))
                           if p.is_file() and p.suffix in [".json", ".safetensors", ".pt", ".pth", ".bin"]}}
    metadata["checkpoint_hash_seconds"] = time.perf_counter() - hash_start
    metadata["checkpoints"] = checkpoints
    load_start = time.perf_counter()
    chronos = Chronos2Pipeline.from_pretrained(str(args.chronos_path), device_map="cuda", local_files_only=True)
    torch.cuda.synchronize()
    metadata["chronos_load_seconds"] = time.perf_counter() - load_start
    load_start = time.perf_counter()
    timesfm = TimesFM3Evaluator(ModelConfig(checkpoint_path=str(args.timesfm_path), per_core_batch_size=4, device="cuda"))
    torch.cuda.synchronize()
    metadata["timesfm_load_seconds"] = time.perf_counter() - load_start
    metadata["process_start_to_models_ready_seconds"] = time.perf_counter() - PROCESS_BEGIN
    print(json.dumps({k: metadata[k] for k in ["gpu", "chronos_load_seconds", "timesfm_load_seconds", "process_start_to_models_ready_seconds"]}), flush=True)
    cache = ROOT / "research_round2_20260924/aligned_cache_run1"
    exports = []
    for origin in args.origins:
        hist, future = timestamps[:origin], timestamps[origin:origin + 289]
        start = time.perf_counter()
        qc = old_chronos(chronos, values[:origin], hist, future, cols, LEVELS)
        qt = run_timesfm(timesfm, values[:origin], hist, future)
        raw_checks = {}
        for name, arr in [("chronos", qc), ("timesfm", qt)]:
            old = cache / f"{name}_base_{origin}.npz"
            if old.exists():
                with np.load(old, allow_pickle=False) as pack:
                    for key, qi in [("q40", 3), ("q50", 4)]:
                        delta = float(np.max(np.abs(arr[:, :, qi] - pack[key])))
                        np.testing.assert_allclose(arr[:, :, qi], pack[key], rtol=1e-6, atol=1e-2)
                        raw_checks[f"{name}_{key}_max_difference"] = delta
        target = args.out / f"quantiles_{origin}.npz"
        np.savez_compressed(target, chronos=qc, timesfm=qt, quantile_levels=LEVELS)
        record = {"origin": origin, "horizon": 289, "timestamp": str(timestamps[origin]), "seconds": time.perf_counter() - start,
                  "file": target.name, "sha256": sha(target), "old_cache_checks": raw_checks, **metadata}
        target.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        exports.append({"origin": origin, "seconds": record["seconds"], "old_cache_checks": raw_checks})
        print(json.dumps(exports[-1]), flush=True)
    if args.benchmark:
        records = []
        for origin in [576, 1728]:
            hist, future = timestamps[:origin], timestamps[origin:origin + 289]
            def old():
                return old_chronos(chronos, values[:origin], hist, future, cols, [0.4, 0.5])
            def fast():
                return predict_chronos_array(chronos, values[:origin], hist, future)
            reference, proposed = old(), fast()
            delta = float(np.max(np.abs(reference - proposed)))
            equivalent = bool(np.allclose(reference, proposed, rtol=1e-6, atol=1e-2))
            timings = {"dataframe": [], "arrays": []}
            for rep in range(7):
                cases = [("dataframe", old), ("arrays", fast)]
                if rep % 2:
                    cases.reverse()
                for name, fn in cases:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    fn()
                    torch.cuda.synchronize()
                    timings[name].append(time.perf_counter() - start)
            medians = {k: float(np.median(v)) for k, v in timings.items()}
            record = {"origin": origin, "warm_repetitions": 7, "order_alternated": True, "cuda_synchronized": True,
                      "max_abs_difference": delta, "equivalent_rtol_1e6_atol_1e2": equivalent,
                      "timings_seconds": timings, "median_seconds": medians,
                      "speedup": medians["dataframe"] / medians["arrays"],
                      "fraction_time_saved": 1 - medians["arrays"] / medians["dataframe"]}
            records.append(record)
            print(json.dumps({k: record[k] for k in ["origin", "max_abs_difference", "equivalent_rtol_1e6_atol_1e2", "median_seconds", "speedup"]}), flush=True)
        (args.out / "gpu_benchmark.json").write_text(json.dumps({"metadata": metadata, "records": records, "scope": "warm full Chronos forecast including conversion; not cold process latency or combined-model end-to-end"}, indent=2), encoding="utf-8")
    (args.out / ("exports_" + "_".join(map(str, args.origins)) + ".json")).write_text(json.dumps({"exports": exports, "metadata": metadata, "process_elapsed_seconds": time.perf_counter() - PROCESS_BEGIN}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
