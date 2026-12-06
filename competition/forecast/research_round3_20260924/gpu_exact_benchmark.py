"""Verify model inputs and outputs, then benchmark the exact-layout fast path."""
from __future__ import annotations
import argparse
import inspect
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from gpu_speed_and_quantiles import ROOT, HERE, old_chronos, sha, load_cell217, context_frame, future_frame
from fast_io import chronos_inputs
from fast_io_exact import prepared_inputs, predict_chronos_exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chronos-path", required=True)
    args = parser.parse_args()
    out = HERE / "gpu_run1/exact_benchmark.json"
    if out.exists():
        raise FileExistsError(out)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from chronos import Chronos2Pipeline
    from chronos.chronos2.preprocess import from_data_frame, from_list_of_dicts
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 1024 ** 3:
        raise RuntimeError("insufficient free GPU memory; leave other work running")
    torch.manual_seed(20260924)
    train, test, cols, values = load_cell217(ROOT / "data")
    ts = pd.DatetimeIndex(pd.concat([train.timestamp, test.timestamp], ignore_index=True))
    pipeline = Chronos2Pipeline.from_pretrained(args.chronos_path, device_map="cuda", local_files_only=True)
    records = []
    for origin in [576, 1728]:
        hist, future = ts[:origin], ts[origin:origin+289]
        expected = from_data_frame(context_frame(values[:origin], hist, cols, origin), target_columns=["target"],
                                  prediction_length=289, future_df=future_frame(future, cols), id_column="id", timestamp_column="timestamp")
        proposed = prepared_inputs(values[:origin], hist, future)
        raw_dict = from_list_of_dicts(chronos_inputs(values[:origin], hist, future), prediction_length=289)
        for a, b in zip(expected, proposed):
            assert a.keys() == b.keys()
            for key in a:
                if isinstance(a[key], torch.Tensor):
                    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0, equal_nan=True)
                else:
                    assert a[key] == b[key]
        swapped = all(torch.allclose(a["context"], b["context"][[0, 2, 1]], rtol=0, atol=0, equal_nan=True)
                      and torch.allclose(a["future_covariates"], b["future_covariates"][[0, 2, 1]], rtol=0, atol=0, equal_nan=True)
                      for a, b in zip(expected, raw_dict))
        def old():
            return old_chronos(pipeline, values[:origin], hist, future, cols, [.4, .5])
        def fast():
            return predict_chronos_exact(pipeline, values[:origin], hist, future)
        reference, optimized = old(), fast()
        np.testing.assert_array_equal(reference, optimized)
        timings = {"dataframe": [], "prepared_tensors": []}
        for rep in range(7):
            order = [("dataframe", old), ("prepared_tensors", fast)]
            if rep % 2:
                order.reverse()
            for name, fn in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                timings[name].append(time.perf_counter() - start)
        medians = {k: float(np.median(v)) for k, v in timings.items()}
        records.append({"origin": origin, "prepared_inputs_exact": True, "dictionary_covariate_permutation_confirmed": swapped,
                        "predictions_exact": True, "max_abs_difference": float(np.max(np.abs(reference-optimized))),
                        "cuda_synchronized": True, "alternating_order": True, "repetitions": 7,
                        "timings_seconds": timings, "median_seconds": medians,
                        "speedup": medians["dataframe"] / medians["prepared_tensors"],
                        "fraction_time_saved": 1 - medians["prepared_tensors"] / medians["dataframe"]})
        print(json.dumps(records[-1]), flush=True)
    output = {"records": records, "scope": "warm full Chronos inference including input and output conversion; excludes TimesFM and model loading",
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "seed": 20260924,
              "sources": {str(p): sha(p) for p in [Path(__file__), HERE / "fast_io.py", HERE / "fast_io_exact.py", Path(inspect.getfile(from_data_frame))]},
              "data_sha256": sha(ROOT / "data/cell_217_train.csv")}
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
