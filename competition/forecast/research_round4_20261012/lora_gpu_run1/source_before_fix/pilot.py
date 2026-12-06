"""Bounded, CPU-only adaptation experiments on verified out-of-sample forecasts."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import METRICS, accept_candidate, load_cell217, relative_mean, score_flat


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


class Cache:
    def __init__(self, data_sha):
        self.path = ROOT.parent / "lstm_scratch/runs/main/reference"
        self.manifest = read(self.path / "manifest.json")
        assert self.manifest["horizon"] == 289
        assert self.manifest["data"]["train_sha256"] == data_sha
        self.used = {str(self.path / "manifest.json"): sha(self.path / "manifest.json")}

    def get(self, model, origin):
        path = self.path / f"{model}_{origin}.npy"
        digest = sha(path)
        assert digest == self.manifest["files"][path.name], path
        self.used[str(path)] = digest
        arr = np.load(path, allow_pickle=False)
        assert arr.shape == (289, 217) and np.isfinite(arr).all() and (arr >= 0).all()
        return arr.astype(np.float64)

    def raw(self, origin):
        return .5 * (self.get("chronos", origin) + self.get("timesfm", origin))


def matured(cache, history, origin):
    assert len(history) == origin
    by_time = {}
    for past in (288, 576, 864, 1152):
        if past >= origin:
            break
        prediction = cache.raw(past)
        for h in range(289):
            if past + h < origin:
                by_time[past+h] = (prediction[h], past, h)
    times = np.array(sorted(by_time), dtype=int)
    pred = np.stack([by_time[t][0] for t in times])
    assert len(np.unique(times)) == len(times) and times.max() < origin
    return history[times], pred, times, by_time


def clock_correction(y, p, times):
    residual = np.log(np.maximum(y, 1)) - np.log(np.maximum(p, 1))
    return np.array([.5*np.median(residual[times % 288 == s]) for s in range(288)])


def baseline(cache, history, origin):
    y, p, times, pairs = matured(cache, history, origin)
    clock = clock_correction(y, p, times)
    base = cache.raw(origin) * np.exp(clock[np.arange(origin, origin+289) % 288, None])
    # Check that this code reproduces the recorded incumbent on the SAME cache.
    np.testing.assert_allclose(base, cache.get("fusion", origin), rtol=1e-12, atol=1e-7)
    return base, clock, y, p, times, pairs


def features(cache, history, origin):
    assert len(history) == origin
    c, t = cache.get("chronos", origin), cache.get("timesfm", origin)
    raw = .5*(c+t)
    loghist = np.log(np.maximum(history, 1))
    median = np.median(loghist, axis=0)
    mad = np.median(np.abs(loghist-median), axis=0)
    slots = np.arange(origin, origin+289) % 288
    seasonal = np.stack([np.median(loghist[np.arange(origin) % 288 == s], axis=0) for s in slots])
    clock = 2*np.pi*((slots + 276) % 288)/288
    broad = lambda x: np.broadcast_to(x, raw.shape)
    f = [np.log(np.maximum(raw, 1))-median,
         np.log(np.maximum(c, 1))-np.log(np.maximum(t, 1)),
         broad(np.sin(clock)[:, None]), broad(np.cos(clock)[:, None]),
         broad((median-13)/2), broad(mad),
         broad(np.arange(289)[:, None]/288),
         seasonal-np.log(np.maximum(raw, 1))]
    return np.clip(np.stack(f, axis=-1), -5, 5).astype(np.float32)


def block_proxy(base, history, cfg):
    """Output-space shape restoration; does not run the backbone on aggregates."""
    block = cfg["block_steps"]
    assert len(history) % 288 == 0 and block == 3
    hist = history.reshape(-1, 96, 3, 217)
    shares = hist / hist.sum(axis=2, keepdims=True)
    shape = np.median(shares, axis=0)
    shape /= shape.sum(axis=1, keepdims=True)
    shape = cfg["historical_shape_mix"]*shape + (1-cfg["historical_shape_mix"])/3
    grouped = base[:288].reshape(96, 3, 217)
    refined = grouped.sum(axis=1, keepdims=True)*shape
    out = base.copy()
    out[:288] = ((1-cfg["mix"])*grouped + cfg["mix"]*refined).reshape(288, 217)
    np.testing.assert_allclose(out[:288].reshape(96, 3, 217).sum(1), grouped.sum(1), rtol=1e-12)
    assert np.array_equal(out[288], base[288])
    return out


def candidate(name, cache, history, origin, plan, state_dir=None):
    base, clock, y, p, times, pairs = baseline(cache, history, origin)
    residual = np.log(np.maximum(y, 1))-np.log(np.maximum(p, 1))-clock[times % 288, None]
    metadata = {"fit_unique_timestamps": len(times), "last_fit_index": int(times.max()),
                "past_days": len(times)/288, "backbone_weights_updated": False}
    if name == "cell_bias_shrink":
        cfg = plan[name]
        days = len(times)/288
        correction = np.clip(np.median(residual, axis=0)*days/(days+cfg["prior_days"]), -cfg["log_clip"], cfg["log_clip"])
        pred = base*np.exp(correction)
        metadata["correction_factor_range"] = [float(np.exp(correction).min()), float(np.exp(correction).max())]
        if state_dir:
            np.savez_compressed(state_dir / f"{name}_{origin}_state.npz", correction=correction)
    elif name == "block15_shape_proxy":
        pred = block_proxy(base, history, plan[name])
        metadata["scope"] = "output shape feasibility only; aggregated backbone inference untested"
    elif name == "nonlinear_shared_head":
        import torch
        torch.set_num_threads(4)
        torch.manual_seed(plan["seed"])
        torch.use_deterministic_algorithms(True)
        cfg = plan[name]
        past_features = {past: features(cache, history[:past], past) for past in sorted({v[1] for v in pairs.values()})}
        x = np.stack([past_features[pairs[t][1]][pairs[t][2]] for t in times]).reshape(-1, 8)
        x = torch.from_numpy(x)
        target = torch.tensor(np.clip(residual.reshape(-1, 1), -2, 2), dtype=torch.float32)
        net = torch.nn.Sequential(torch.nn.Linear(8, cfg["hidden"]), torch.nn.Tanh(), torch.nn.Linear(cfg["hidden"], 1))
        torch.nn.init.zeros_(net[-1].weight)
        torch.nn.init.zeros_(net[-1].bias)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        log = []
        for step in range(cfg["steps"]):
            idx = torch.randint(len(x), (cfg["batch_size"],))
            output = net(x[idx])
            loss = torch.nn.functional.huber_loss(output, target[idx], delta=cfg["huber_delta"]) + cfg["output_penalty"]*output.square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if step == 0 or (step+1) % 40 == 0:
                log.append({"step": step+1, "loss": float(loss.detach())})
        with torch.no_grad():
            f = torch.from_numpy(features(cache, history, origin).reshape(-1, 8))
            correction = net(f).numpy().reshape(289, 217)
        correction = np.clip(correction, -cfg["log_clip"], cfg["log_clip"])
        pred = base*((1-cfg["mix"])+cfg["mix"]*np.exp(correction))
        metadata.update({"trainable_parameters": sum(p.numel() for p in net.parameters()), "training_log": log,
                         "training_examples": len(x), "independent_days_warning": "rows/cells are correlated, not independent samples"})
        if state_dir:
            torch.save(net.state_dict(), state_dir / f"{name}_{origin}_state.pt")
    else:
        raise ValueError(name)
    assert pred.shape == (289, 217) and np.isfinite(pred).all() and (pred >= 0).all()
    return pred, metadata


def row(name, actual, pred, ref):
    score = score_flat(actual, pred)
    return {"name": name, "score": score, "relative_mean": relative_mean(score, ref),
            "ratios": {m: score[m]/ref[m] for m in METRICS},
            "wins": sum(score[m] < ref[m] for m in METRICS), "passes_gate": bool(accept_candidate(score, ref))}


def bootstrap(actual, base, pred, seed, count=500):
    """Descriptive 1-hour time-block bootstrap; all 217 cells sampled together."""
    rng = np.random.default_rng(seed)
    stats = []
    n = len(actual)
    for _ in range(count):
        starts = rng.integers(0, n, (n+11)//12)
        idx = ((starts[:, None]+np.arange(12)) % n).ravel()[:n]
        a, b = score_flat(actual[idx], pred[idx]), score_flat(actual[idx], base[idx])
        stats.append(relative_mean(a, b))
    return {"method": "circular 12-step blocks, cells kept together", "replicates": count,
            "relative_mean_95pct": np.quantile(stats, [.025, .975]).tolist(),
            "warning": "within-day descriptive uncertainty; does not measure new-day or weekend generalization"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tune", "confirm", "audit"])
    parser.add_argument("--out", type=Path, default=HERE/"run1")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out/f"{args.stage}.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    plan = read(HERE/"plan.json")
    frozen_path = args.out/"frozen.json"
    if args.stage != "tune":
        frozen = read(frozen_path)
        for p, digest in frozen["hashes"].items():
            assert sha(p) == digest, p
        if frozen["chosen"] is None:
            raise RuntimeError("No eligible candidate; confirmation closed")
        if args.stage == "audit" and not read(args.out/"confirm.json")["rows"][0]["passes_gate"]:
            raise RuntimeError("Confirmation failed; audit closed")
        names = [frozen["chosen"]]
    else:
        if frozen_path.exists():
            raise FileExistsError(frozen_path)
        names = plan["candidates"]
    origin = plan[args.stage+"_origin"]
    train, _, cols, values = load_cell217(ROOT/"data")
    data_path = ROOT/"data/cell_217_train.csv"
    cache = Cache(sha(data_path))
    # Only this prefix is passed to candidate training and feature functions.
    history = values[:origin].copy()
    base = baseline(cache, history, origin)[0]
    preds, meta = {}, {}
    for name in names:
        started = time.perf_counter()
        preds[name], meta[name] = candidate(name, cache, history, origin, plan, args.out)
        meta[name]["seconds"] = time.perf_counter()-started
    # Target labels are accessed only AFTER all predictions have been produced.
    actual = values[origin:origin+289]
    ref = score_flat(actual, base)
    rows = sorted([row(name, actual, preds[name], ref) for name in names], key=lambda r:(r["relative_mean"],r["name"]))
    static = [Path(__file__), HERE/"plan.json", ROOT/"common.py", data_path]
    hashes = {str(p):sha(p) for p in static} | cache.used
    if args.stage == "tune":
        eligible = [r for r in rows if r["passes_gate"]]
        chosen = eligible[0]["name"] if eligible else None
        save(frozen_path, {"chosen":chosen, "hashes":hashes, "confirmation_candidate_count":int(chosen is not None)})
    else:
        chosen = names[0]
    np.savez_compressed(args.out/f"{args.stage}_predictions.npz", base=base, **preds)
    report = {"stage":args.stage,"origin":origin,"chosen":chosen,"reference":ref,"rows":rows,"fit":meta,
              "hashes":hashes,"history_is_exposed":True,"adopted":False,"submitted":False,
              "environment":{"python":platform.python_version(),"device":"CPU","packages":{p:importlib.metadata.version(p) for p in ["numpy","pandas","torch"]}}}
    if args.stage != "tune":
        report["bootstrap"] = bootstrap(actual,base,preds[chosen],plan["seed"])
    save(report_path,report)
    print(json.dumps({k:report[k] for k in ["stage","chosen","reference","rows"]},ensure_ascii=False))


if __name__ == "__main__":
    main()
