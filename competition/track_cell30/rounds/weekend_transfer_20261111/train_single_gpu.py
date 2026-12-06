"""Matched single-domain controls for the shared weekend risk network."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train_gpu import RiskNet, HEADS, norm, sha


def train_one(data, domain, kind, seed, steps, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    arrays = [data[f"{domain}_train_{field}"].astype(np.float32) for field in ("x", "ref", "y", "weight")]
    threshold = (1e4, 1e5) if domain == "grid273" else (3e5, 1e6)
    normalizers = torch.as_tensor(norm(arrays[2], arrays[1], arrays[3], threshold), device=device)
    tensors = tuple(torch.as_tensor(a, device=device) for a in arrays)
    model = RiskNet(arrays[0].shape[1], kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.015)

    def weighted(value, weight):
        return (value * weight).sum() / weight.sum().clamp_min(1e-8)

    log = []
    for step in range(steps):
        ids = torch.as_tensor(rng.integers(len(arrays[2]), size=3072), device=device)
        x, ref, y, weights = [t[ids] for t in tensors]
        e = model(x, ref) - y[:, None]
        risks = [weighted(abs(e[:, 0]), weights), .5 * weighted(e[:, 1] ** 2, weights) / normalizers[1]]
        for k, level in enumerate((0., *threshold), 2):
            mask = y > 0 if level == 0 else y >= level
            risks.append(weighted(abs(e[:, k]) / y.clamp_min(1.), weights * mask))
        objective = (torch.stack(risks) / normalizers).mean()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        if step in (0, steps // 2, steps - 1):
            log.append({"step": step + 1, "loss": float(objective.detach())})
    model.eval()
    inputs = data[f"{domain}_future_x"].astype(np.float32)
    reference = data[f"{domain}_future_ref"].astype(np.float32)
    x = inputs.reshape(-1, inputs.shape[-1])
    pieces = []
    with torch.inference_mode():
        for start in range(0, len(x), 8192):
            pieces.append(model(torch.as_tensor(x[start:start + 8192], device=device),
                                torch.as_tensor(reference.ravel()[start:start + 8192], device=device)).cpu().numpy())
    p = np.concatenate(pieces).reshape(*reference.shape, 5).transpose(2, 0, 1)
    assert np.isfinite(p).all() and (p >= 0).all()
    return p, model.cpu().state_dict(), log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=520)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    assert torch.cuda.is_available()
    environment = {"torch": torch.__version__, "numpy": np.__version__, "gpu": torch.cuda.get_device_name(0),
                   "script_sha256": sha(Path(__file__)), "model_definition_sha256": sha(Path(__file__).with_name("train_gpu.py")),
                   "steps": args.steps, "training": "separate domain", "batch_size": 3072}
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2))
    for case in sorted(args.input.glob("*.npz")):
        started = time.perf_counter()
        with np.load(case, allow_pickle=False) as data:
            for kind in ("linear", "mlp"):
                for seed in (1903, 42):
                    predictions, logs = {}, {}
                    label = f"{case.stem}_{kind}_s{seed}"
                    for domain in ("cell30", "grid273"):
                        p, model, log = train_one(data, domain, kind, seed, args.steps, device)
                        predictions[domain], logs[domain] = p, log
                        torch.save(model, args.output / f"{label}_{domain}.pt")
                    file = args.output / f"{label}.npz"
                    np.savez_compressed(file, **predictions)
                    file.with_suffix(".json").write_text(json.dumps({"case": case.name, "input_sha256": sha(case),
                        "method": kind, "seed": seed, "steps": args.steps, "heads": HEADS,
                        "loss": logs, "forecast_sha256": sha(file)}, indent=2))
                    print(case.name, kind, seed, round(time.perf_counter() - started, 2), flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
