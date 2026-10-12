"""Measure CPU conversion only. These are NOT GPU/end-to-end speedup numbers."""
from __future__ import annotations
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import history_cube, load_cell217
from dump_chronos import context_frame, future_frame, matrices
from fast_io import chronos_inputs, quantiles_to_matrix, vectorized_history_cube


def bench(fn, repetitions=15):
    fn()
    times = []
    for _ in range(repetitions):
        begin = time.perf_counter()
        fn()
        times.append(1000 * (time.perf_counter() - begin))
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95)), "repetitions": repetitions}


def main():
    train, test, cols, values = load_cell217(ROOT / "data")
    hist_ts, future_ts = pd.DatetimeIndex(train.timestamp), pd.DatetimeIndex(test.timestamp)
    targets = np.arange(1728, 2017)
    packs = chronos_inputs(values, hist_ts, future_ts)
    frame = context_frame(values, hist_ts, cols, len(values))
    future = future_frame(future_ts, cols)
    for ci, column in enumerate(cols):
        observed = frame[frame.id == column]
        after = future[future.id == column]
        np.testing.assert_array_equal(packs[ci]["target"], observed.target.to_numpy())
        for name in ["sin_tod", "cos_tod"]:
            np.testing.assert_array_equal(packs[ci]["past_covariates"][name], observed[name].to_numpy())
            np.testing.assert_array_equal(packs[ci]["future_covariates"][name], after[name].to_numpy())
    for origin in [288, 576, 864, 1152, 1728]:
        for horizon in [1, 289, 577]:
            ix = np.arange(origin, origin + horizon)
            np.testing.assert_array_equal(history_cube(values[:origin], ix, origin), vectorized_history_cube(values[:origin], ix, origin))
    # Synthetic output fixtures test column and quantile layout, not model accuracy.
    rng = np.random.default_rng(20260924)
    outputs = rng.uniform(1, 1e6, size=(217, 1, 289, 2))
    long = pd.concat([pd.DataFrame({"id": name, "timestamp": future_ts, "0.4": outputs[i, 0, :, 0], "0.5": outputs[i, 0, :, 1]}) for i, name in enumerate(cols)], ignore_index=True)
    direct = quantiles_to_matrix(outputs, 289, 2)
    slow = matrices(long, future_ts, cols)
    np.testing.assert_array_equal(slow["0p4"], direct[:, :, 0])
    np.testing.assert_array_equal(slow["0p5"], direct[:, :, 1])
    def old_inputs():
        return [(context_frame(values[:, i:i+32], hist_ts, cols[i:i+32], 1728), future_frame(future_ts, cols[i:i+32])) for i in range(0, 217, 32)]
    cases = {
        "legacy_dataframe_inputs_7_groups": lambda: old_inputs(),
        "direct_dictionary_inputs": lambda: chronos_inputs(values, hist_ts, future_ts),
        "legacy_dataframe_pivot": lambda: matrices(long, future_ts, cols),
        "direct_quantile_layout": lambda: quantiles_to_matrix(outputs, 289, 2),
        "legacy_history_cube": lambda: history_cube(values, targets, 1728),
        "vectorized_history_cube": lambda: vectorized_history_cube(values, targets, 1728),
    }
    results = {name: bench(fn) for name, fn in cases.items()}
    report = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
              "shape": [1728, 217], "horizon": 289, "correctness": "input values, covariates, output layouts and seasonal cubes agree exactly",
              "results": results, "scope": "CPU conversion microbenchmarks; no foundation model loaded or GPU accuracy/speed measured"}
    (HERE / "cpu_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
