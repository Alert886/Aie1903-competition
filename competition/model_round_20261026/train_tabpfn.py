"""Local TabPFN-TS. No PriorLabs token is required for LOCAL mode."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import round_common as rc


def _predict_origin(origin: int):
    from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline

    history = rc.dataset().values[:origin]
    ctx_len = min(576, origin)
    ts = pd.date_range("2024-11-30 23:00", periods=origin, freq="5min")[-ctx_len:]
    item_ids = rc.cell_columns()
    rows = []
    for i, item in enumerate(item_ids):
        for stamp, value in zip(ts, history[-ctx_len:, i]):
            rows.append({"item_id": item, "timestamp": stamp, "target": float(value)})
    context = pd.DataFrame(rows)
    pipe = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL)
    pred = pipe.predict_df(context_df=context, prediction_length=rc.HORIZON)
    col = "target" if "target" in pred.columns else ("0.5" if "0.5" in pred.columns else pred.columns[-1])
    out = np.zeros((rc.HORIZON, 217), dtype=np.float64)
    for i, item in enumerate(item_ids):
        vals = pred.loc[pred["item_id"] == item].sort_values("timestamp")[col].to_numpy(dtype=np.float64)
        n = min(len(vals), rc.HORIZON)
        out[:n, i] = vals[:n]
        if n and n < rc.HORIZON:
            out[n:, i] = vals[n - 1]
    return np.maximum(out, 0.0)


def run(origins=None):
    origins = list(origins or rc.TRAIN_ORIGINS)
    errors = {}
    for origin in origins:
        path = rc.pred_path("foundation", "tabpfn_ts", origin)
        meta = path.with_suffix(".json")
        if path.exists() and meta.exists():
            print("SKIP tabpfn", origin, flush=True)
            continue
        t0 = time.perf_counter()
        try:
            arr = _predict_origin(origin)
            if arr.shape != (rc.HORIZON, 217) or not np.isfinite(arr).all():
                raise RuntimeError(f"bad tabpfn forecast {arr.shape}")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, arr)
            rc.write(meta, {"name": "tabpfn_ts", "origin": origin, "mode": "LOCAL", "seconds": time.perf_counter() - t0, "sha256": rc.sha(path)})
            print("TABPFN", origin, "sec", round(time.perf_counter() - t0, 1), flush=True)
        except Exception as exc:
            errors[str(origin)] = str(exc)
            print("TABPFN_FAIL", origin, exc, flush=True)
            rc.write(rc.ROOT / "runs" / "tabpfn_skip.json", {"reason": str(exc), "origin": origin})
            break
    if errors:
        rc.write(rc.ROOT / "runs" / "tabpfn_errors.json", errors)
    return errors
