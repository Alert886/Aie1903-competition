"""Kairos zero-shot (single weight: 10M first for CPU)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import round_common as rc
from fuse_alpha import fuse_track

ROOT = Path(__file__).resolve().parent
MODEL_ID = "mldi-lab/Kairos_10m"
CONTEXTS = [576]
TRANSFORMS = ["raw", "log1p"]


def register():
    assert not (ROOT / "protocol_kairos.json").exists()
    rc.write(
        ROOT / "protocol_kairos.json",
        {
            "created_unix": time.time(),
            "track": "kairos_10m_zeroshot",
            "model_id": MODEL_ID,
            "contexts": CONTEXTS,
            "transforms": TRANSFORMS,
            "prediction_length": rc.HORIZON,
            "dev": rc.DEV,
            "status": rc.status_snapshot(),
            "sources": [{"url": "https://huggingface.co/mldi-lab/Kairos_10m"}],
        },
    )
    print("REGISTERED kairos", flush=True)


def _load(device="cpu"):
    import torch
    from tsfm.model.kairos import AutoModel

    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = model.to(device)
    model.eval()
    return model, torch


def expert_name(transform, context):
    return f"kairos_{transform}_c{context}"


def infer_origin(model, torch, transform, context, origin, device="cpu"):
    path = ROOT / f"runs/kairos/{expert_name(transform, context)}/{origin}.npy"
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = rc.Data()
    history = data.values[:origin]
    preds = np.zeros((rc.HORIZON, 217), dtype=np.float64)
    t0 = time.perf_counter()
    for cell in range(217):
        ctx = history[-context:, cell].astype(np.float64)
        if transform == "log1p":
            ctx = np.log1p(ctx)
        x = torch.tensor(ctx[None], dtype=torch.float32, device=device)
        with torch.no_grad():
            out = model(
                past_target=x,
                prediction_length=rc.HORIZON,
                generation=True,
                preserve_positivity=True,
                average_with_flipped_input=True,
            )
        y = out["prediction_outputs"]
        if hasattr(y, "detach"):
            y = y.detach().cpu().numpy()
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(y) > rc.HORIZON:
            y = y[: rc.HORIZON]
        elif len(y) < rc.HORIZON:
            y = np.interp(np.linspace(0, 1, rc.HORIZON), np.linspace(0, 1, len(y)), y)
        if transform == "log1p":
            y = np.expm1(y)
        preds[:, cell] = np.maximum(y, 0)
        if (cell + 1) % 50 == 0:
            print(f"  {expert_name(transform, context)} o{origin} cell {cell+1}/217", flush=True)
    np.save(path, preds)
    rc.write(
        path.with_suffix(".json"),
        {"origin": origin, "transform": transform, "context": context, "seconds": time.perf_counter() - t0, "sha256": rc.sha(path)},
    )
    print("INFER", expert_name(transform, context), origin, "sec", round(time.perf_counter() - t0, 1), flush=True)
    return preds


def run(device="cpu"):
    assert (ROOT / "protocol_kairos.json").exists()
    model, torch = _load(device)
    names = []
    for transform in TRANSFORMS:
        for context in CONTEXTS:
            name = expert_name(transform, context)
            names.append(name)
            for origin in rc.DEV:
                if origin < context:
                    continue
                infer_origin(model, torch, transform, context, origin, device)

    def loader(name, origin):
        return np.load(ROOT / f"runs/kairos/{name}/{origin}.npy")

    fuse_track("kairos", loader, names)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["register", "infer"])
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.command == "register":
        register()
    else:
        run(a.device)
