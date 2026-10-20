"""FlowState r1.1 zero-shot experts and fixed-alpha fusion onto current G.

REASSESSMENT §四: raw/log1p × context 288/576, median (0.5) only,
scale_factor=1/12 for 5-minute daily period. No fine-tuning.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import round_common as rc

ROOT = rc.ROOT
TRANSFORMS = ["raw", "log1p"]
CONTEXTS = [288, 576]
SCALE_FACTOR = 1.0 / 12.0  # N=288 daily samples at 5 min → 24/N
REVISION = "r1.1"
MODEL_ID = "ibm-research/flowstate"


def register():
    assert not (ROOT / "protocol_flowstate.json").exists()
    rc.write(
        ROOT / "protocol_flowstate.json",
        {
            "created_unix": time.time(),
            "track": "flowstate_r1.1_zeroshot",
            "model_id": MODEL_ID,
            "revision": REVISION,
            "transforms": TRANSFORMS,
            "contexts": CONTEXTS,
            "prediction_length": rc.HORIZON,
            "scale_factor": SCALE_FACTOR,
            "point": "median_quantile_0.5",
            "dev": rc.DEV,
            "alphas": rc.ALPHAS,
            "calibrations": rc.CALIBRATIONS,
            "status": rc.status_snapshot(),
            "design": "4 experts × 3 DEV = 12 inferences; alpha blend onto G; max 1 freeze.",
            "sources": [
                {
                    "url": "https://huggingface.co/ibm-research/flowstate",
                    "use": "Official FlowState r1.1 zero-shot checkpoint.",
                },
                {
                    "url": "https://github.com/ibm-granite/granite-tsfm",
                    "use": "tsfm_public.FlowStateForPrediction API.",
                },
            ],
        },
    )
    print("REGISTERED flowstate protocol", flush=True)


def _load_predictor(device: str):
    try:
        from tsfm_public import FlowStateForPrediction
    except ImportError as exc:
        raise SystemExit(
            "Install granite-tsfm / tsfm_public first, e.g.\n"
            "  pip install 'granite-tsfm @ git+https://github.com/ibm-granite/granite-tsfm.git'\n"
            f"Original error: {exc}"
        )
    import torch

    predictor = FlowStateForPrediction.from_pretrained(MODEL_ID, revision=REVISION)
    predictor = predictor.to(device)
    predictor.eval()
    return predictor, torch


def _extract_point(forecast, torch):
    """Map model output to (horizon,) float64 median / 0.5 quantile."""
    if hasattr(forecast, "prediction_outputs"):
        arr = forecast.prediction_outputs
    elif isinstance(forecast, tuple):
        arr = forecast[0]
    else:
        arr = forecast
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr, dtype=np.float64)
    # Common layouts: (batch, horizon), (batch, horizon, quantiles), (horizon, batch, ...)
    while arr.ndim > 2 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim == 3:
        # pick middle quantile if odd count, else mean of central two
        q = arr.shape[-1]
        arr = arr[..., q // 2] if q % 2 == 1 else 0.5 * (arr[..., q // 2 - 1] + arr[..., q // 2])
    if arr.ndim == 2:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.shape[1] == rc.HORIZON:
            arr = arr[0]
        elif arr.shape[0] == rc.HORIZON:
            arr = arr[:, 0] if arr.shape[1] != rc.HORIZON else arr[:, 0]
    assert arr.ndim == 1, f"Unexpected forecast shape after squeeze: {arr.shape}"
    if len(arr) == rc.HORIZON:
        return arr
    if len(arr) > rc.HORIZON:
        return arr[: rc.HORIZON]
    # fixed pre-score rule: linear interpolate to 289 (registered, not score-tuned)
    x_old = np.linspace(0, 1, len(arr))
    x_new = np.linspace(0, 1, rc.HORIZON)
    return np.interp(x_new, x_old, arr)


def infer_cell(predictor, torch, series: np.ndarray, context: int, transform: str, device: str):
    ctx = series[-context:].astype(np.float64)
    if transform == "log1p":
        ctx = np.log1p(ctx)
    # API example uses (context, batch, channels) with batch_first=False
    x = torch.tensor(ctx[:, None, None], dtype=torch.float32, device=device)
    with torch.no_grad():
        out = predictor(
            x,
            scale_factor=SCALE_FACTOR,
            prediction_length=rc.HORIZON,
            batch_first=False,
        )
    yhat = _extract_point(out, torch)
    if transform == "log1p":
        yhat = np.expm1(yhat)
    return np.maximum(yhat, 0.0)


def expert_path(transform, context, origin):
    return ROOT / f"runs/flowstate/{transform}_c{context}/{origin}.npy"


def infer_origin(transform, context, origin, device="cpu", predictor=None, torch=None):
    path = expert_path(transform, context, origin)
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        return np.load(path, allow_pickle=False)
    if predictor is None:
        predictor, torch = _load_predictor(device)
    data = rc.Data()
    history = data.values[:origin]
    preds = np.zeros((rc.HORIZON, 217), dtype=np.float64)
    start = time.perf_counter()
    for cell in range(217):
        preds[:, cell] = infer_cell(
            predictor, torch, history[:, cell], context, transform, device
        )
        if (cell + 1) % 50 == 0:
            print(f"  cell {cell+1}/217", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, preds)
    rc.write(
        meta_path,
        {
            "origin": origin,
            "transform": transform,
            "context": context,
            "scale_factor": SCALE_FACTOR,
            "revision": REVISION,
            "model_id": MODEL_ID,
            "seconds": time.perf_counter() - start,
            "sha256": rc.sha(path),
            "shape": list(preds.shape),
            "min": float(preds.min()),
            "max": float(preds.max()),
        },
    )
    print("INFER", transform, context, origin, "seconds", round(time.perf_counter() - start, 1), flush=True)
    return preds


def smoke_interface(device="cpu"):
    """Fixed synthetic check of output axes before scoring."""
    predictor, torch = _load_predictor(device)
    synth = np.linspace(1000, 5000, 576)
    y = infer_cell(predictor, torch, synth, 288, "raw", device)
    assert y.shape == (rc.HORIZON,) and np.isfinite(y).all()
    rc.write(
        ROOT / "runs/flowstate/interface_check.json",
        {
            "prediction_length": rc.HORIZON,
            "output_shape": list(y.shape),
            "finite": bool(np.isfinite(y).all()),
            "scale_factor": SCALE_FACTOR,
            "revision": REVISION,
            "sample_mean": float(y.mean()),
        },
    )
    print("INTERFACE_OK", y.shape, float(y.mean()), flush=True)
    return predictor, torch


def run_dev(device="cpu"):
    assert (ROOT / "protocol_flowstate.json").exists()
    predictor, torch = smoke_interface(device)
    for transform in TRANSFORMS:
        for context in CONTEXTS:
            for origin in rc.DEV:
                # context must fit
                if origin < context:
                    continue
                infer_origin(transform, context, origin, device, predictor, torch)
    fuse(device)


def fuse(device="cpu"):
    data = rc.Data()
    mode = rc.anchor_mode()
    summary = []
    for transform in TRANSFORMS:
        for context in CONTEXTS:
            for alpha in rc.ALPHAS:
                folds = []
                ok = True
                for origin in rc.DEV:
                    if origin < context:
                        ok = False
                        break
                    path = expert_path(transform, context, origin)
                    if not path.exists():
                        ok = False
                        break
                    expert = np.load(path, allow_pickle=False)
                    g = rc.load_G(origin)
                    if g is None:
                        g = rc.raw_anchor(data.values[:origin], origin, mode)
                    pred = rc.blend(g, expert, alpha)
                    y = data.values[origin : origin + rc.HORIZON]
                    folds.append({"origin": origin, **rc.report_vs_reference(y, pred, g)})
                if not ok or len(folds) < 2:
                    continue
                agg = rc.aggregate_dev(folds)
                summary.append(
                    {
                        "name": f"flowstate_{transform}_c{context}_alpha{alpha}",
                        "transform": transform,
                        "context": context,
                        "alpha": alpha,
                        **agg,
                    }
                )
    for factor in rc.CALIBRATIONS:
        folds = []
        for origin in rc.DEV:
            g = rc.load_G(origin)
            if g is None:
                g = rc.raw_anchor(data.values[:origin], origin, mode)
            pred = rc.calibrate(g, factor)
            y = data.values[origin : origin + rc.HORIZON]
            folds.append({"origin": origin, **rc.report_vs_reference(y, pred, g)})
        summary.append(
            {"name": f"calibrate_{factor}", "kind": "calibration", "factor": factor, **rc.aggregate_dev(folds)}
        )
    eligible = [
        r
        for r in summary
        if r.get("transform") and (r.get("preferred_four_mean") or r.get("preferred_five_mean"))
    ]
    frozen = sorted(eligible, key=lambda r: -r["mean_gain_percent"])[0] if eligible else None
    payload = {
        "created_unix": time.time(),
        "summary": summary,
        "frozen_candidate": frozen,
        "status": rc.status_snapshot(),
    }
    rc.write(ROOT / "runs/flowstate/fuse_dev.json", payload)
    if frozen:
        rc.write(ROOT / "runs/flowstate/frozen.json", {"selected": [frozen]})
        print("FROZEN", frozen["name"], flush=True)
    else:
        print("NO_FLOWSTATE_FREEZE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["register", "smoke", "infer", "fuse"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--transform", default="raw")
    parser.add_argument("--context", type=int, default=288)
    parser.add_argument("--origin", type=int, default=720)
    args = parser.parse_args()
    if args.command == "register":
        register()
    elif args.command == "smoke":
        smoke_interface(args.device)
    elif args.command == "infer":
        run_dev(args.device)
    elif args.command == "fuse":
        fuse(args.device)
