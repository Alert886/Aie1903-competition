"""TabPFN-TS zero-shot + matched LightGBM feature-tree control."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import round_common as rc
from fuse_alpha import fuse_track

ROOT = Path(__file__).resolve().parent


def register():
    assert not (ROOT / "protocol_tabpfn.json").exists()
    rc.write(
        ROOT / "protocol_tabpfn.json",
        {
            "created_unix": time.time(),
            "track": "tabpfn_ts_plus_matched_tree",
            "experts": ["tabpfn_ts", "matched_lgb_calendar"],
            "features": "calendar sin/cos hour/dow + running index + lag seasonal",
            "dev": rc.DEV,
            "status": rc.status_snapshot(),
            "sources": [
                {"url": "https://github.com/PriorLabs/tabpfn-time-series"},
                {"url": "https://lightgbm.readthedocs.io/", "use": "Matched same-feature residual tree control."},
            ],
        },
    )
    print("REGISTERED tabpfn", flush=True)


def _calendar_frame(timestamps, values, item_ids):
    rows = []
    for i, item in enumerate(item_ids):
        for t, y in zip(timestamps, values[:, i]):
            rows.append({"item_id": item, "timestamp": t, "target": float(y)})
    return pd.DataFrame(rows)


def _feature_matrix(history, origin):
    """Shared features for matched LGB control (prefix-only)."""
    # predict 289 steps for 217 cells → rows = 289*217
    ts = pd.date_range("2024-11-30 23:00", periods=origin + rc.HORIZON, freq="5min")
    future_ts = ts[origin : origin + rc.HORIZON]
    hour = future_ts.hour.to_numpy() + future_ts.minute.to_numpy() / 60.0
    phase = (origin + np.arange(rc.HORIZON)) % rc.PERIOD / rc.PERIOD * 2 * np.pi
    log = np.log1p(history)
    mu = log.mean(0)
    season = np.log1p(rc.seasonal_geometric(history, origin))
    feats = []
    for h in range(rc.HORIZON):
        for c in range(217):
            feats.append(
                [
                    c,
                    h / rc.HORIZON,
                    np.sin(phase[h]),
                    np.cos(phase[h]),
                    np.sin(2 * phase[h]),
                    np.cos(2 * phase[h]),
                    hour[h] / 24.0,
                    float(mu[c]),
                    float(season[h, c]),
                    float(log[-1, c]),
                    float(log[-12:, c].mean()),
                    float(log[-72:, c].mean()),
                ]
            )
    return np.asarray(feats, dtype=np.float32)


def train_matched_lgb(origin: int):
    out = ROOT / f"runs/tabpfn/matched_lgb_calendar/{origin}"
    path = out / "prediction.npy"
    if path.exists():
        return np.load(path)
    out.mkdir(parents=True, exist_ok=True)
    data = rc.Data()
    history = data.values[:origin]
    # bank: past origins
    xs, ys = [], []
    for past in rc.ORIGINS:
        if past >= origin:
            break
        n = min(rc.HORIZON, origin - past)
        x = _feature_matrix(history[:past], past)[: n * 217]
        y = history[past : past + n].reshape(-1)
        xs.append(x)
        ys.append(y)
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    # predict log1p target
    target = np.log1p(y)
    model = lgb.train(
        dict(
            objective="regression_l1",
            learning_rate=0.05,
            num_leaves=31,
            min_data_in_leaf=200,
            feature_fraction=0.9,
            verbosity=-1,
            seed=42,
        ),
        lgb.Dataset(x, label=target, categorical_feature=[0]),
        num_boost_round=200,
    )
    future = _feature_matrix(history, origin)
    pred = np.expm1(model.predict(future)).reshape(rc.HORIZON, 217)
    pred = np.maximum(pred, 0)
    np.save(path, pred)
    rc.write(out / "complete.json", {"origin": origin, "sha256": rc.sha(path)})
    print("TRAIN matched_lgb", origin, flush=True)
    return pred


def infer_tabpfn(origin: int):
    out = ROOT / f"runs/tabpfn/tabpfn_ts/{origin}"
    path = out / "prediction.npy"
    if path.exists():
        return np.load(path)
    out.mkdir(parents=True, exist_ok=True)
    try:
        from tabpfn_time_series import TabPFNTSPipeline, TabPFNMode
    except Exception as exc:
        rc.write(out / "skip.json", {"reason": f"import: {exc}"})
        raise

    data = rc.Data()
    history = data.values[:origin]
    # Use last 576 points to keep CPU/API payload manageable
    ctx_len = min(576, origin)
    ts = pd.date_range("2024-11-30 23:00", periods=origin, freq="5min")[-ctx_len:]
    item_ids = [f"Cell_{i:03d}" for i in range(1, 218)]
    context_df = _calendar_frame(ts, history[-ctx_len:], item_ids)
    t0 = time.perf_counter()
    # Prefer LOCAL; fall back to CLIENT
    last_err = None
    pred_df = None
    for mode_name, mode in [("LOCAL", getattr(TabPFNMode, "LOCAL", None)), ("CLIENT", getattr(TabPFNMode, "CLIENT", None))]:
        if mode is None:
            continue
        try:
            pipe = TabPFNTSPipeline(tabpfn_mode=mode)
            pred_df = pipe.predict_df(context_df=context_df, prediction_length=rc.HORIZON)
            rc.write(out / "mode.json", {"mode": mode_name})
            break
        except Exception as exc:
            last_err = exc
            print("TABPFN mode fail", mode_name, exc, flush=True)
    if pred_df is None:
        rc.write(out / "skip.json", {"reason": str(last_err)})
        raise RuntimeError(last_err)

    # Map predictions back to (289,217)
    preds = np.zeros((rc.HORIZON, 217), dtype=np.float64)
    # expected columns: item_id, timestamp, target or point forecast
    col = "target" if "target" in pred_df.columns else ("0.5" if "0.5" in pred_df.columns else pred_df.columns[-1])
    for i, item in enumerate(item_ids):
        sub = pred_df[pred_df["item_id"] == item].sort_values("timestamp")
        vals = sub[col].to_numpy(dtype=np.float64)
        if len(vals) >= rc.HORIZON:
            preds[:, i] = vals[: rc.HORIZON]
        else:
            preds[: len(vals), i] = vals
            if len(vals):
                preds[len(vals) :, i] = vals[-1]
    preds = np.maximum(preds, 0)
    np.save(path, preds)
    rc.write(out / "complete.json", {"origin": origin, "seconds": time.perf_counter() - t0, "sha256": rc.sha(path)})
    print("INFER tabpfn", origin, "sec", round(time.perf_counter() - t0, 1), flush=True)
    return preds


def run():
    assert (ROOT / "protocol_tabpfn.json").exists()
    names = []
    # matched tree always
    for origin in rc.DEV:
        train_matched_lgb(origin)
    names.append("matched_lgb_calendar")
    # tabpfn attempt
    tabpfn_ok = True
    for origin in rc.DEV:
        try:
            infer_tabpfn(origin)
        except Exception as exc:
            tabpfn_ok = False
            print("TABPFN_SKIP", origin, exc, flush=True)
            break
    if tabpfn_ok:
        names.append("tabpfn_ts")

    def loader(name, origin):
        return np.load(ROOT / f"runs/tabpfn/{name}/{origin}/prediction.npy")

    fuse_track("tabpfn", loader, names)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["register", "train"])
    a = p.parse_args()
    if a.command == "register":
        register()
    else:
        run()
