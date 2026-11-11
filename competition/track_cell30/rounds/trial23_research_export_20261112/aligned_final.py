"""Frozen Cisco rollout on final visible prefix; no future targets are available."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "crossseries"))
import run_bank as native
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from rollout import aligned_forecast
from cisco_heads import heads


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    for name, expected in json.loads((HERE / "server_assets.json").read_text()).items():
        assert sha(HERE / name) == expected, name
    output = HERE / "aligned1438.npz"
    if output.exists():
        raise FileExistsError(output)
    weights = Path("/root/aie1903/cisco_forecast_20261111/weights")
    for item in native.read(HERE / "crossseries/checkpoints/cisco.json")["files"]:
        assert sha(weights / item["name"]) == item["sha256"]
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    inp = HERE / "crossseries/inputs/1438.npz"
    info = native.read(inp.with_suffix(".json"))
    assert info["input_sha256"] == sha(inp) and info["max_label_weekday"] == 1437
    assert info["sunday_observations_parsed"] == 0 and not info["future_truth_present"]
    with np.load(inp, allow_pickle=False) as a:
        history = a["history"][:, :30].copy()
        future = a["future_timestamps"].copy()
    model = native.load_model("cisco", weights)
    contexts = [history[:, i].astype(np.float32) for i in range(30)]
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        reference = model.forecast(contexts, horizon_len=128, batch_size=8, restrict_quantiles=False)
        levels = native.LEVELS["cisco"]
        raw0 = np.stack([np.stack([r["quantiles"][str(float(q))] for q in levels]) for r in reference], axis=-1)
        mean0 = np.stack([r["mean"] for r in reference], axis=-1)
        raw, mean, trace, rows = aligned_forecast(model, history, raw0, mean0)
    support = np.sort(np.maximum(raw, 0.), axis=0)
    values = heads(support, mean)
    np.savez_compressed(output, cell30=values, raw_quantiles=raw, native_mean=mean, support=support,
                        levels=levels, future_timestamps=future, native_first128_raw=raw0,
                        native_first128_mean=mean0, **trace)
    native.write(output.with_suffix(".json"), {
        "forecast_sha256": sha(output), "input_sha256": sha(inp), "max_label_weekday": 1437,
        "script_sha256": sha(Path(__file__)), "rollout_sha256": sha(HERE / "rollout.py"),
        "heads_sha256": sha(HERE / "cisco_heads.py"), "native_first128_exact": True,
        "stage_contexts": rows, "sunday_used": False, "future_truth_present": False,
        "checkpoint_sha256": sha(HERE / "crossseries/checkpoints/cisco.json")
    })
    print("ALIGNED_FINAL_COMPLETE", flush=True)
