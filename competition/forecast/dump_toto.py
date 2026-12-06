"""Zero-shot Toto-2 forecasts. Does not touch model selection."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from toto2 import Toto2Model

ROOT = Path("/root/aie1903")
OUT = ROOT / "results"
DAYS = ["2024-12-03", "2024-12-04", "2024-12-05", "2024-12-06"]


def forecast_block(model, context: np.ndarray, horizon: int, device: str) -> np.ndarray:
    target = torch.tensor(context.T[None, :, :], dtype=torch.float32, device=device)
    mask = torch.ones_like(target, dtype=torch.bool)
    series_ids = torch.zeros(1, context.shape[1], dtype=torch.long, device=device)
    quantiles = model.forecast(
        {"target": target, "target_mask": mask, "series_ids": series_ids},
        horizon=horizon,
        decode_block_size=768,
        has_missing_values=False,
    )
    quantiles = quantiles.detach().cpu().numpy()
    return quantiles


def main() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    device = "cpu"
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free > 8 * 1024**3:
            device = "cuda"
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        device = "cpu"
    print("TOTO_DEVICE", device, flush=True)
    model = Toto2Model.from_pretrained("/root/aie1903/models/Toto-2.0-22m").to(device).eval()
    train = pd.read_csv(ROOT / "data" / "cell_217_train.csv", parse_dates=["timestamp"])
    test = pd.read_csv(ROOT / "data" / "cell_217_test.csv", parse_dates=["timestamp"])
    cols = [c for c in train.columns if c != "timestamp"]
    values = train[cols].to_numpy(dtype=np.float32)
    timestamps = pd.DatetimeIndex(train["timestamp"])
    saved = {}

    def store(label: str, context: np.ndarray, horizon: int) -> None:
        quantiles = forecast_block(model, context, horizon, device)
        print(label, quantiles.shape, flush=True)
        # (9, batch, variates, horizon) -> (horizon, variates)
        point = quantiles[4, 0]
        saved[f"{label}__q50"] = np.clip(point.T, 0, None)
        saved[f"{label}__q40"] = np.clip(quantiles[3, 0].T, 0, None)
        np.savez_compressed(OUT / "toto_preds.npz", **saved)

    for day in DAYS:
        index = np.flatnonzero(np.array([str(ts.date()) == day for ts in timestamps])).astype(int)
        store(day, values[: int(index[0])], len(index))
    store("test", values, len(test))
    print("TOTO_DONE", flush=True)


if __name__ == "__main__":
    main()
