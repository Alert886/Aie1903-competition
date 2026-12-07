"""Run Moirai 2 on RTX GPU using historical prefixes only."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module


ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    plan = json.loads((ROOT / "PLAN.json").read_text())
    source = json.loads((ROOT / "WEIGHT_SOURCE.json").read_text())
    assert torch.cuda.is_available()
    assert sha(ROOT / "validation_inputs.npz") == plan["input_sha256"]
    module = Moirai2Module.from_pretrained(ROOT / "weights", local_files_only=True).cuda().eval()
    quantiles = list(module.quantile_levels)
    horizon = plan["horizon"]
    predictions = {}
    start = time.perf_counter()
    with np.load(ROOT / "validation_inputs.npz", allow_pickle=False) as panel, torch.inference_mode():
        for origin in plan["origins"]:
            model = Moirai2Forecast(module=module, prediction_length=horizon, context_length=origin, target_dim=1,
                                    feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).cuda().eval()
            for track in ("grid273", "cell30"):
                past = panel[f"{track}_values"][:origin].T.astype(np.float32)
                for variant in plan["variants"]:
                    inputs = np.log1p(past) if variant == "log1p" else past
                    chunks = [model.predict(list(inputs[i:i + 32])) for i in range(0, len(inputs), 32)]
                    forecast = np.concatenate(chunks)
                    if forecast.ndim == 4 and forecast.shape[-1] == 1:
                        forecast = forecast[..., 0]
                    assert forecast.shape == (len(inputs), len(quantiles), horizon)
                    if variant == "log1p":
                        forecast = np.expm1(forecast.astype(np.float64))
                    assert np.isfinite(forecast).all()
                    predictions[f"{track}_{origin}_{variant}"] = np.maximum(forecast, 0)
                    print(f"{track} {origin} {variant} {forecast.shape}", flush=True)
    np.savez_compressed(ROOT / "MOIRAI_QUANTILES.npz", **predictions)
    audit = dict(**source, device=torch.cuda.get_device_name(), torch_version=torch.__version__,
                 quantiles=quantiles, model_sha256=sha(ROOT / "weights/model.safetensors"),
                 predictions_sha256=sha(ROOT / "MOIRAI_QUANTILES.npz"), seconds=time.perf_counter() - start,
                 inference_only=True, origins=plan["origins"], prediction_arrays=len(predictions))
    (ROOT / "GPU_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
