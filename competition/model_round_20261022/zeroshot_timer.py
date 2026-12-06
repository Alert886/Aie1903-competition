"""Timer-S1 zero-shot on CUDA fp16 with cell checkpoints; limited first-pass matrix."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

import round_common as rc
from fuse_alpha import fuse_track

ROOT = Path(__file__).resolve().parent
MODEL_ID = "thuml/Timer-S1"
CONTEXT = 576
# Limited matrix for overnight feasibility: raw only, all DEV origins
TRANSFORMS = ["raw"]
SNAP = Path(os.environ.get("HF_HOME", r"D:\caches\huggingface")) / "hub/models--thuml--Timer-S1/snapshots"


def _local_model_path() -> str | None:
    if not SNAP.exists():
        return None
    cands = sorted(SNAP.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for c in cands:
        cfg = c / "config.json"
        if cfg.exists() and cfg.stat().st_size > 0 and (c / "modeling_TimerS1.py").stat().st_size > 0:
            return str(c)
    return None


def run(device: str = "cuda", max_cells: int | None = None):
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except Exception as exc:
        rc.write(ROOT / "runs/timer/skip.json", {"reason": f"import_failed: {exc}"})
        print("TIMER_SKIP import", exc, flush=True)
        return

    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
        print("TIMER_WARN cuda unavailable, fallback cpu", flush=True)

    local = _local_model_path()
    load_id = local or MODEL_ID
    # 16GB card: load fp16 and force every parameter/buffer to half to avoid mixed matmul.
    use_half = device.startswith("cuda")
    dtype = torch.float16 if use_half else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            load_id,
            trust_remote_code=True,
            dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=bool(local),
        )
        model = model.to(device)
        if use_half:
            model = model.half()
        model.eval()
        print("TIMER_LOAD", "half" if use_half else "float32", "device", device, flush=True)
    except Exception as exc:
        rc.write(
            ROOT / "runs/timer/skip.json",
            {"reason": f"load_failed: {exc}", "model_id": load_id, "device": device, "local": local},
        )
        print("TIMER_SKIP load", exc, flush=True)
        return

    names = []
    cells_n = 217 if max_cells is None else min(217, max_cells)
    for transform in TRANSFORMS:
        name = f"timer_{transform}_c{CONTEXT}"
        names.append(name)
        for origin in rc.DEV:
            path = ROOT / f"runs/timer/{name}/{origin}.npy"
            part = ROOT / f"runs/timer/{name}/{origin}.partial.npy"
            prog = ROOT / f"runs/timer/{name}/{origin}_progress.json"
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            data = rc.Data()
            history = data.values[:origin]
            start = 0
            if part.exists() and prog.exists():
                preds = np.load(part)
                start = int(rc.read(prog).get("next_cell", 0))
                print(f"RESUME {name} o{origin} cell {start}", flush=True)
            else:
                preds = np.zeros((rc.HORIZON, 217), dtype=np.float64)
            t0 = time.perf_counter()
            try:
                for cell in range(start, cells_n):
                    ctx = history[-CONTEXT:, cell].astype(np.float64)
                    if transform == "log1p":
                        ctx = np.log1p(ctx)
                    # RevIN in float64 outside the model: raw traffic overflows fp16 (max~65504).
                    mean = float(ctx.mean())
                    stdev = float(ctx.std() + 1e-5)
                    norm = ((ctx - mean) / stdev).astype(np.float32)
                    x = torch.tensor(norm[None], device=device)
                    x = x.half() if use_half else x.float()
                    with torch.no_grad():
                        out = model.generate(x, max_new_tokens=rc.HORIZON, revin=False)
                    arr = out.detach().float().cpu().numpy()
                    if arr.ndim == 3:
                        y = arr[0, min(4, arr.shape[1] - 1)]
                    else:
                        y = arr.reshape(-1)[: rc.HORIZON]
                    if len(y) < rc.HORIZON:
                        y = np.interp(np.linspace(0, 1, rc.HORIZON), np.linspace(0, 1, len(y)), y)
                    y = (y[: rc.HORIZON].astype(np.float64) * stdev) + mean
                    if transform == "log1p":
                        y = np.expm1(y)
                    preds[:, cell] = np.maximum(y, 0)
                    if (cell + 1) % 5 == 0 or cell + 1 == cells_n:
                        np.save(part, preds)
                        rc.write(prog, {"next_cell": cell + 1, "elapsed_sec": round(time.perf_counter() - t0, 1)})
                        print(f"  timer {transform} o{origin} cell {cell+1}/{cells_n}", flush=True)
            except Exception as exc:
                np.save(part, preds)
                rc.write(ROOT / f"runs/timer/{name}/{origin}_fail.json", {"error": str(exc)})
                print("TIMER_FAIL", name, origin, exc, flush=True)
                continue
            # if partial cells, fill remaining with G (documented)
            if cells_n < 217:
                g = rc.load_G(origin)
                preds[:, cells_n:] = g[:, cells_n:]
                rc.write(
                    ROOT / f"runs/timer/{name}/{origin}_partial_cells.json",
                    {"inferred_cells": cells_n, "filled_from_G": True},
                )
            np.save(path, preds)
            if part.exists():
                part.unlink()
            if prog.exists():
                prog.unlink()
            print("INFER", name, origin, "sec", round(time.perf_counter() - t0, 1), flush=True)

    available = [n for n in names if all((ROOT / f"runs/timer/{n}/{o}.npy").exists() for o in rc.DEV)]
    if not available:
        rc.write(ROOT / "runs/timer/skip.json", {"reason": "no_complete_experts"})
        print("TIMER_SKIP no experts", flush=True)
        return
    return fuse_track("timer", lambda name, origin: np.load(ROOT / f"runs/timer/{name}/{origin}.npy"), available)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-cells", type=int, default=None, help="optional cap for smoke; rest filled from G")
    a = p.parse_args()
    run(a.device, a.max_cells)
