"""Timer-S1 zero-shot attempt (8.3B; CPU may fail — record clearly)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import round_common as rc
from fuse_alpha import fuse_track

ROOT = Path(__file__).resolve().parent
MODEL_ID = "thuml/Timer-S1"
CONTEXT = 576  # REASSESSMENT: fixed 576 first
TRANSFORMS = ["raw", "log1p"]


def register():
    assert not (ROOT / "protocol_timer.json").exists()
    rc.write(
        ROOT / "protocol_timer.json",
        {
            "created_unix": time.time(),
            "track": "timer_s1_zeroshot",
            "model_id": MODEL_ID,
            "context": CONTEXT,
            "transforms": TRANSFORMS,
            "prediction_length": rc.HORIZON,
            "quantile_index_median": 4,
            "note": "Requires large VRAM (~40GB) for comfortable GPU; CPU attempt recorded.",
            "status": rc.status_snapshot(),
        },
    )
    print("REGISTERED timer-s1", flush=True)


def run(device="cpu"):
    assert (ROOT / "protocol_timer.json").exists()
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except Exception as exc:
        rc.write(ROOT / "runs/timer/skip.json", {"reason": f"import_failed: {exc}"})
        print("TIMER_SKIP import", exc, flush=True)
        return
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        model = model.to(device)
        model.eval()
    except Exception as exc:
        rc.write(
            ROOT / "runs/timer/skip.json",
            {"reason": f"load_failed: {exc}", "model_id": MODEL_ID, "device": device},
        )
        print("TIMER_SKIP load", exc, flush=True)
        return

    names = []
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
            start_cell = 0
            if part.exists() and prog.exists():
                preds = np.load(part)
                start_cell = int(rc.read(prog).get("next_cell", 0))
                print(f"RESUME {name} o{origin} from cell {start_cell}", flush=True)
            else:
                preds = np.zeros((rc.HORIZON, 217), dtype=np.float64)
            t0 = time.perf_counter()
            try:
                for cell in range(start_cell, 217):
                    ctx = history[-CONTEXT:, cell].astype(np.float64)
                    if transform == "log1p":
                        ctx = np.log1p(ctx)
                    x = torch.tensor(ctx[None], dtype=torch.float32, device=device)
                    with torch.no_grad():
                        out = model.generate(x, max_new_tokens=rc.HORIZON, revin=True)
                    # expected: batch x quantile x horizon; median index 4
                    arr = out.detach().cpu().numpy()
                    if arr.ndim == 3:
                        y = arr[0, 4]
                    else:
                        y = arr.reshape(-1)[: rc.HORIZON]
                    if len(y) < rc.HORIZON:
                        y = np.interp(np.linspace(0, 1, rc.HORIZON), np.linspace(0, 1, len(y)), y)
                    y = y[: rc.HORIZON]
                    if transform == "log1p":
                        y = np.expm1(y)
                    preds[:, cell] = np.maximum(y, 0)
                    if (cell + 1) % 5 == 0 or cell == 216:
                        np.save(part, preds)
                        rc.write(
                            prog,
                            {
                                "next_cell": cell + 1,
                                "done": cell + 1,
                                "elapsed_sec": round(time.perf_counter() - t0, 1),
                            },
                        )
                        print(f"  timer {transform} o{origin} cell {cell+1}/217", flush=True)
            except Exception as exc:
                np.save(part, preds)
                rc.write(
                    ROOT / f"runs/timer/{name}/{origin}_fail.json",
                    {"error": str(exc), "next_cell": int((rc.read(prog).get("next_cell", 0) if prog.exists() else 0))},
                )
                print("TIMER_FAIL", name, origin, exc, flush=True)
                continue
            np.save(path, preds)
            if part.exists():
                part.unlink()
            if prog.exists():
                prog.unlink()
            print("INFER", name, origin, "sec", round(time.perf_counter() - t0, 1), flush=True)

    available = []
    for name in names:
        if all((ROOT / f"runs/timer/{name}/{o}.npy").exists() for o in rc.DEV):
            available.append(name)
    if not available:
        rc.write(ROOT / "runs/timer/skip.json", {"reason": "no_complete_experts"})
        print("TIMER_SKIP no experts", flush=True)
        return

    def loader(name, origin):
        return np.load(ROOT / f"runs/timer/{name}/{origin}.npy")

    fuse_track("timer", loader, available)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["register", "infer"])
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.command == "register":
        register()
    else:
        run(a.device)
