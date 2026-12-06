"""Train matched linear and neural weekend-transfer risk heads on an RTX GPU."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


DOMAINS = ("cell30", "grid273", "aux187")
HEADS = ("mae", "rmse", "mape", "mask1", "mask2")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RiskNet(nn.Module):
    def __init__(self, size, kind):
        super().__init__()
        if kind == "linear":
            self.body = nn.Linear(size, 5)
        else:
            self.body = nn.Sequential(nn.Linear(size, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(.10),
                                      nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 5))
        last = self.body if kind == "linear" else self.body[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.register_buffer("lower", torch.tensor([-6., -6., -12., -6., -6.]))
        self.register_buffer("upper", torch.tensor([1.7, 2.7, 1.7, 1.7, 1.7]))

    def forward(self, x, reference):
        residual = torch.maximum(torch.minimum(self.body(x), self.upper), self.lower)
        return torch.expm1(torch.log1p(reference[:, None]) + residual).clamp_min(0.)


def norm(y, p, weight, threshold):
    mask = (y > 0, y >= threshold[0], y >= threshold[1])
    error = abs(p - y)
    mean = lambda value, w: (value * w).sum() / max(w.sum(), 1e-10)
    return np.array([max(mean(error, weight), 1.), max(np.sqrt(mean(error ** 2, weight)), 1.),
                     *[max(mean(error / np.maximum(y, 1.), weight * m), .001) for m in mask]], np.float32)


def train(case, output, kind, seed, steps, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    domains = {}
    with np.load(case, allow_pickle=False) as data:
        for name in DOMAINS:
            arrays = [data[f"{name}_train_{field}"].astype(np.float32) for field in ("x", "ref", "y", "weight")]
            threshold = (1e4, 1e5) if name == "grid273" else (3e5, 1e6)
            norms = norm(arrays[2], arrays[1], arrays[3], threshold)
            domains[name] = {"arrays": tuple(torch.as_tensor(a, device=device) for a in arrays),
                             "norms": torch.as_tensor(norms, device=device), "threshold": threshold,
                             "size": len(arrays[2])}
        future = {name: (data[f"{name}_future_x"].astype(np.float32), data[f"{name}_future_ref"].astype(np.float32))
                  for name in DOMAINS[:2]}
    inputs = domains["cell30"]["arrays"][0].shape[1]
    model = RiskNet(inputs, kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.015)
    log = []

    def weighted(value, weight):
        return (value * weight).sum() / weight.sum().clamp_min(1e-8)

    for step in range(steps):
        total = torch.zeros((), device=device)
        for name in DOMAINS:
            domain = domains[name]
            index = torch.as_tensor(rng.integers(domain["size"], size=1024), device=device)
            x, reference, y, weights = [v[index] for v in domain["arrays"]]
            pred = model(x, reference)
            e = pred - y[:, None]
            risks = [weighted(abs(e[:, 0]), weights), .5 * weighted(e[:, 1] ** 2, weights) / domain["norms"][1]]
            for k, threshold in enumerate((0., *domain["threshold"]), 2):
                active = y > 0 if threshold == 0 else y >= threshold
                risks.append(weighted(abs(e[:, k]) / y.clamp_min(1.), weights * active))
            total = total + (torch.stack(risks) / domain["norms"]).mean() / len(DOMAINS)
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        if step in (0, steps // 2, steps - 1):
            log.append({"step": step + 1, "loss": float(total.detach())})
    model.eval()
    predictions = {}
    with torch.inference_mode():
        for name, (x, ref) in future.items():
            parts = []
            rows = x.reshape(-1, inputs)
            for start in range(0, len(rows), 8192):
                batch = torch.as_tensor(rows[start:start + 8192], device=device)
                scale = torch.as_tensor(ref.ravel()[start:start + 8192], device=device)
                parts.append(model(batch, scale).cpu().numpy())
            p = np.concatenate(parts).reshape(*ref.shape, 5).transpose(2, 0, 1)
            assert p.shape[0] == 5 and np.isfinite(p).all() and (p >= 0).all()
            predictions[name] = p
    label = f"{case.stem}_{kind}_s{seed}"
    np.savez_compressed(output / f"{label}.npz", **predictions)
    torch.save(model.cpu().state_dict(), output / f"{label}.pt")
    (output / f"{label}.json").write_text(json.dumps({"case": case.name, "input_sha256": sha(case),
        "method": kind, "seed": seed, "steps": steps, "loss": log, "heads": HEADS,
        "forecast_sha256": sha(output / f"{label}.npz")}, indent=2), encoding="utf-8")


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
    (args.output / "environment.json").write_text(json.dumps({"torch": torch.__version__, "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0), "steps": args.steps, "script_sha256": sha(Path(__file__))}, indent=2))
    for case in sorted(args.input.glob("*.npz")):
        started = time.perf_counter()
        for kind in ("linear", "mlp"):
            for seed in (1903, 42):
                train(case, args.output, kind, seed, args.steps, device)
                print(case.name, kind, seed, round(time.perf_counter() - started, 2), flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
