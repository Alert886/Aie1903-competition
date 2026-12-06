"""Fresh 23:00 / 289-step FM forecasts. Never reads target labels or writes a submission.

Run with an EXISTING local checkpoint and its existing environment on the 5090.
Each origin has a separate NPZ + JSON; --dry-run checks framing without Torch.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import aligned_origins, load_cell217
from dump_chronos import context_frame, future_frame, matrices
from dump_new_models import covariates

SEED = 20260924


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def grouping(history, max_group=30):
    """Seeded shape-neighbour grouping learned only from this fold's history."""
    y = np.log(np.maximum(history, 1.0))
    n = y.shape[1]
    profile = np.stack([y[s::288].mean(axis=0) for s in range(288)]).T
    profile -= profile.mean(axis=1, keepdims=True)
    profile /= np.maximum(profile.std(axis=1, keepdims=True), 0.05)
    remaining, groups = list(range(n)), []
    rng = np.random.default_rng(SEED)
    while remaining:
        seed = remaining[int(rng.integers(len(remaining)))]
        distance = np.mean((profile[remaining] - profile[seed]) ** 2, axis=1)
        group = [remaining[i] for i in np.argsort(distance, kind="stable")[:max_group]]
        groups.append(group)
        chosen = set(group)
        remaining = [i for i in remaining if i not in chosen]
    return groups


def planned_windows(train, test):
    windows = {str(w["origin_index"]): w for w in aligned_origins(train.timestamp)}
    windows["test"] = {"origin_index": len(train), "horizon": len(test), "origin": str(test.timestamp.iloc[0]),
                       "target_index": np.arange(len(train), len(train) + len(test)), "label_end": str(test.timestamp.iloc[-1])}
    return windows


def verify_timestamps(train, test):
    all_ts = pd.DatetimeIndex(pd.concat([train.timestamp, test.timestamp], ignore_index=True))
    if not all_ts.is_unique or not all_ts.is_monotonic_increasing:
        raise ValueError("timestamps are not unique and ordered")
    if not (np.diff(all_ts.as_unit("ns").asi8) == pd.Timedelta(minutes=5).value).all():
        raise ValueError("timestamps are not strictly 5 minutes apart")
    if len(test) != 289:
        raise ValueError("test horizon must be 289")
    return all_ts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=HERE / "aligned_cache")
    parser.add_argument("--model", choices=["chronos", "timesfm"], required=True)
    parser.add_argument("--mode", choices=["base", "cross", "symmetric", "grouped"], default="base")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--origins", nargs="+", choices=["288", "576", "864", "1152", "test"], default=["288", "576"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    allowed = {"chronos": {"base", "cross"}, "timesfm": {"base", "symmetric", "grouped"}}
    if args.mode not in allowed[args.model]:
        parser.error("mode does not apply to selected model")
    train, test, cols, values = load_cell217(args.data_dir)
    all_ts = verify_timestamps(train, test)
    windows = planned_windows(train, test)
    preview = [{"label": label, "origin": windows[label]["origin"], "context_points": windows[label]["origin_index"],
                "horizon": 289, "label_end": windows[label]["label_end"]} for label in args.origins]
    print(json.dumps({"model": args.model, "mode": args.mode, "windows": preview}), flush=True)
    if args.dry_run:
        for label in args.origins:
            o = windows[label]["origin_index"]
            order = sum(grouping(values[:o]), [])
            assert sorted(order) == list(range(217))
        print("DRY_RUN_PASS: no model loaded, no label scored, no cache written")
        return
    if args.model_path is None or not args.model_path.is_dir():
        parser.error("provide an existing local checkpoint directory; this runner does not download models")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for label in args.origins:
        for ext in [".npz", ".json"]:
            target = args.output_dir / f"{args.model}_{args.mode}_{label}{ext}"
            if target.exists():
                raise FileExistsError(f"use another output directory or omit already completed origin: {target}")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
        free, total = torch.cuda.mem_get_info()
        if free < 6 * 1024 ** 3:
            raise RuntimeError("less than 6 GiB free; leave existing GPU tasks running")
        # Verify the installed Torch can actually execute on this GPU architecture.
        assert torch.ones(4, device=args.device).square().sum().item() == 4
        device_info = {"name": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
                       "free_bytes": free, "total_bytes": total, "torch_cuda": torch.version.cuda}
    else:
        device_info = {"name": args.device}
    packages = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}
    weight_files = sorted(p for p in args.model_path.rglob("*") if p.is_file() and p.suffix in {".safetensors", ".bin", ".pt", ".pth", ".json"})
    weights = {str(p.relative_to(args.model_path)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in weight_files}
    if not any(p.suffix in {".safetensors", ".bin", ".pt", ".pth"} for p in weight_files):
        raise ValueError("no local model weights found")
    common_meta = {"schema": "aligned_289_v1", "python": platform.python_version(), "packages": packages,
                   "device": device_info, "seed": SEED, "data_sha256": sha(args.data_dir / "cell_217_train.csv"),
                   "test_sha256": sha(args.data_dir / "cell_217_test.csv"), "model": args.model, "mode": args.mode,
                   "model_path": str(args.model_path.resolve()), "checkpoint_files": weights,
                   "checkpoint_revision": "local files identified by SHA-256; upstream revision unknown unless encoded in path",
                   "script_sha256": sha(__file__), "helpers_sha256": {x: sha(ROOT / x) for x in ["common.py", "dump_chronos.py", "dump_new_models.py"]},
                   "quantiles": [0.4, 0.5], "columns": cols}
    if args.model == "chronos":
        from chronos import Chronos2Pipeline
        model = Chronos2Pipeline.from_pretrained(str(args.model_path), device_map=args.device, local_files_only=True)
        common_meta["runtime_source_sha256"] = sha(inspect.getfile(Chronos2Pipeline))
    else:
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        model = TimesFM3Evaluator(ModelConfig(checkpoint_path=str(args.model_path), per_core_batch_size=4, device=args.device))
        common_meta["runtime_source_sha256"] = sha(inspect.getfile(TimesFM3Evaluator))
    print(json.dumps({"device": device_info, "mode": args.mode, "seed": SEED, "runtime_source_sha256": common_meta["runtime_source_sha256"]}), flush=True)
    for label in args.origins:
        start_time = time.perf_counter()
        window = windows[label]
        origin = window["origin_index"]
        history = values[:origin].copy()
        future_ts = all_ts[window["target_index"]]
        history_ts = all_ts[:origin]
        packs, settings = {}, {}
        if args.model == "chronos":
            # Each explicit call has <=32 targets and two covariates per target,
            # fitting into 96 channel slots. Base and cross use identical groups.
            groups = [list(range(i, min(i + 32, len(cols)))) for i in range(0, len(cols), 32)]
            packs = {"q40": np.empty((289, len(cols))), "q50": np.empty((289, len(cols)))}
            settings = {"cross_learning": args.mode == "cross", "batch_size_channels": 96,
                        "context_length": 2048, "covariates": ["sin_tod", "cos_tod"],
                        "external_call_groups": [[cols[j] for j in group] for group in groups]}
            for group in groups:
                names = [cols[j] for j in group]
                pred = model.predict_df(context_frame(history[:, group], history_ts, names, origin),
                                        future_df=future_frame(future_ts, names), prediction_length=289,
                                        quantile_levels=[0.4, 0.5], id_column="id", timestamp_column="timestamp", target="target",
                                        context_length=2048, batch_size=96, cross_learning=args.mode == "cross")
                m = matrices(pred, future_ts, names)
                packs["q40"][:, group], packs["q50"][:, group] = m["0p4"], m["0p5"]
        else:
            groups = grouping(history) if args.mode == "grouped" else [list(range(i, min(i + 30, len(cols)))) for i in range(0, len(cols), 30)]
            order = sum(groups, [])
            settings = {"use_symmetric_averaging": args.mode == "symmetric", "per_core_batch_size": 4,
                        "make_positive": True, "sort_quantiles": True, "use_znorm": False, "padding_mode": "none",
                        "covariates": ["sin_tod", "cos_tod"], "input_order": [cols[i] for i in order],
                        "expected_30_target_chunks": [[cols[j] for j in group] for group in groups],
                        "expected_last_chunk_padding": [cols[j] for j in order[:30 - len(groups[-1])]]}
            # One reordered 217-channel context preserves the evaluator's chunk/padding policy.
            outputs = list(model.predict_batch(contexts=[np.ascontiguousarray(history[:, order].T, dtype=np.float32)],
                           horizon=289, past_future_covariates=[covariates(history_ts.append(future_ts))],
                           return_quantiles=True, use_symmetric_averaging=args.mode == "symmetric",
                           make_positive=True, sort_quantiles=True, use_znorm=False, padding_mode="none"))
            q = np.asarray(outputs[0].quantiles)
            if q.shape != (len(cols), 289, 9):
                raise ValueError(f"unexpected quantile layout: {q.shape}")
            for name, qi in [("q40", 3), ("q50", 4)]:
                arr = np.empty((289, len(cols)))
                arr[:, order] = q[:, :, qi].T
                packs[name] = np.clip(arr, 0, None)
        for arr in packs.values():
            if arr.shape != (289, 217) or not np.isfinite(arr).all() or (arr < 0).any():
                raise ValueError("invalid prediction array")
        stem = args.output_dir / f"{args.model}_{args.mode}_{label}"
        np.savez_compressed(stem.with_suffix(".npz"), **packs)
        meta = {**common_meta, "origin_index": origin, "origin": str(future_ts[0]), "label_end": str(future_ts[-1]),
                "horizon": 289, "settings": settings, "elapsed_seconds": time.perf_counter() - start_time,
                "created_utc": datetime.now(timezone.utc).isoformat(), "prediction_sha256": sha(stem.with_suffix(".npz"))}
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"file": str(stem), "seconds": meta["elapsed_seconds"], "shape": [289, 217], "settings": settings}), flush=True)


if __name__ == "__main__":
    main()
