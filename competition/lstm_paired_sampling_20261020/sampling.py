"""Fixed ordinary-supervised follow-up; no pretrained or hybrid input."""
import argparse
import dataclasses
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
OLD = PROJECT / "lstm_origin_consistency_20261020"
sys.path.insert(0, str(OLD))
spec = importlib.util.spec_from_file_location("origin_consistency_runner", OLD / "runner.py")
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)
from consistency import mix_gradients

DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
FUTURE = CONF + [1728]
SEEDS = [42, 1903, 2026]
RECIPES = ["paired_zero", "iid_zero"]
STEPS = 100
REFS = {
    "bestpure": "volatility_subsets_20261019/runs/final/pure/gated_t300000_cell_block_exclude_M3",
    "ungated_bestpure": "lstm_refine_20261018/runs/cache_final/head09_alpha0p25",
    "old_normal": "lstm_accuracy_next/runs/final/member2/equal_average",
    "pure9": "lstm_accuracy_next/runs/final/ensemble/equal_average",
}
sha, read, write = orig.sha, orig.read, orig.write


def recipe(name):
    assert name in RECIPES
    return next(x for x in orig.configs() if x["id"] == name)


def require_authorization():
    reg = read(ROOT / "runs/registration.json")
    assert sha(ROOT / "protocol.json") == reg["protocol_sha256"]
    for p, h in reg["sources"].items():
        assert sha(PROJECT / p) == h, p
    for p, h in reg["reused_DEV_files"].items():
        assert sha(PROJECT / p) == h, p
    assert orig.acc.Data().fingerprint == reg["data"]
    for p, h in reg["reference_DEV_hashes"].items():
        assert sha(PROJECT / p) == h, p
    assert sha(OLD / "delivery_manifest.json") == reg["origin_delivery_manifest_sha256"]
    token = read(ROOT / "runs/confirmation_authorization.json")
    assert token["parent_authorized"] and token["global_frozen"]
    assert token["protocol_sha256"] == reg["protocol_sha256"]
    assert token["pure_frozen_sha256"] == sha(ROOT / "runs/frozen.json")
    assert token["previous_gpu_owner_released"]
    return reg


def train_one(name, seed, origin):
    assert origin in FUTURE and seed in SEEDS
    conf = recipe(name)
    cfg = orig.cfg(seed)
    out = ROOT / f"runs/models/{name}/{seed}/{origin}"
    identity = dict(recipe=conf, seed=seed, origin=origin, steps=STEPS,
                    config=dataclasses.asdict(cfg),
                    sources=read(ROOT / "runs/registration.json")["sources"])
    if (out / "complete.json").exists():
        assert read(out / "complete.json")["identity"] == identity
        return
    out.mkdir(parents=True, exist_ok=True)
    orig.acc.runtime(seed)
    bank = orig.acc.Bank(orig.acc.Data(), origin, cfg, "cuda")
    model = orig.acc.Model(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    params = list(model.parameters())
    generator = torch.Generator().manual_seed(seed * 100000 + origin)
    initial = orig.tensor_hash(list(model.state_dict().values()))
    draws, dropouts, trace = [], [], []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, STEPS + 1):
        model.train()
        a, b = orig.draw(bank, generator, iid=name == "iid_zero")
        opt.zero_grad(set_to_none=True)
        main, aux, counts, rng_hash = orig.objective(model, bank, a, b, conf, seed, step)
        assert torch.isfinite(main) and torch.isfinite(aux)
        g_e = torch.autograd.grad(main, params, retain_graph=True)
        g_s = torch.autograd.grad(aux, params)
        combined, meta = mix_gradients(g_e, g_s, 0.0, False)
        for p, g in zip(params, combined):
            p.grad = g
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        draws.append([a.cpu().tolist(), b.cpu().tolist()])
        dropouts.append(rng_hash)
        if step in [1, 100]:
            trace.append(dict(step=step, main_loss=float(main.detach()), auxiliary_loss=float(aux.detach()),
                              visible_overlap=counts, **meta))
    torch.cuda.synchronize()
    pred = orig.acc.infer(model, bank)
    assert pred.shape == (289, 217) and np.isfinite(pred).all() and (pred >= 0).all()
    np.save(out / "step0100.npy", pred)
    torch.save(dict(identity=identity, state_dict=model.state_dict(), step=100), out / "step0100.pt")
    write(out / "complete.json", dict(identity=identity, initial_sha256=initial,
          sampler_sha256=hashlib.sha256(json.dumps(draws).encode()).hexdigest(),
          dropout_rng_sha256=hashlib.sha256(json.dumps(dropouts).encode()).hexdigest(),
          draws=draws, history=trace, seconds=time.perf_counter()-started,
          prediction_sha256=sha(out/"step0100.npy"), checkpoint_sha256=sha(out/"step0100.pt"),
          parameters=sum(p.numel() for p in params), peak_memory_bytes=torch.cuda.max_memory_allocated()))
    print("TRAINED", name, seed, origin, flush=True)
    del model, bank, opt, params
    gc.collect()
    torch.cuda.empty_cache()


def screen_future():
    require_authorization()
    start = time.perf_counter()
    for name in RECIPES:
        for seed in SEEDS:
            for origin in FUTURE:
                train_one(name, seed, origin)
    torch.cuda.synchronize()
    write(ROOT / "runs/training_time.json", dict(seconds=time.perf_counter()-start, runs=24))


def audit_cuda():
    reg = require_authorization()
    started = time.perf_counter()
    orig.acc.runtime(42)
    rows = []
    for origin in FUTURE:
        data = orig.acc.Data()
        changed = orig.acc.Data()
        changed.values[origin:] = changed.values[origin:][::-1] * 19 + 7
        for seed in SEEDS:
            cfg = orig.cfg(seed)
            bank = orig.acc.Bank(data, origin, cfg, "cuda", training=False)
            poison = orig.acc.Bank(changed, origin, cfg, "cuda", training=False)
            for name in RECIPES:
                folder = ROOT / f"runs/models/{name}/{seed}/{origin}"
                checkpoint = torch.load(folder/"step0100.pt", map_location="cuda", weights_only=True)
                assert checkpoint["identity"]["sources"] == reg["sources"]
                model = orig.acc.Model(cfg).cuda()
                model.load_state_dict(checkpoint["state_dict"])
                p = orig.acc.infer(model, bank)
                q = orig.acc.infer(model, poison)
                np.testing.assert_array_equal(p, np.load(folder/"step0100.npy", allow_pickle=False))
                np.testing.assert_array_equal(p, q)
                rows.append(dict(recipe=name, seed=seed, origin=origin, reload_max_abs=0.,
                                 future_max_abs=0., future_modification_nonempty=origin < 1728,
                                 checkpoint_sha256=sha(folder/"step0100.pt"),
                                 prediction_sha256=sha(folder/"step0100.npy")))
                del model
            del bank, poison
            gc.collect()
            torch.cuda.empty_cache()
    assert len(rows) == 24
    write(ROOT/"runs/audit_cuda.json", dict(passed=True, count=24, rows=rows,
                                          seconds=time.perf_counter()-started))
    write(ROOT/"runs/budget.json", dict(charged_seconds=read(ROOT/"runs/training_time.json")["seconds"]+
          read(ROOT/"runs/audit_cuda.json")["seconds"], GPU_released=True))
    print("SAMPLING_CUDA_24_PASS_GPU_RELEASED", flush=True)


def frozen_gate(raw, origin, p):
    rows = np.arange(origin-288, origin)
    z = np.clip(np.log(raw[rows])-np.log(raw[rows-288]), -np.log(3.), np.log(3.))
    blocks = ((rows % 288)*6)//288
    v = np.stack([np.minimum(.5*z[blocks == b].var(0), 1.) for b in range(6)])
    future_blocks = (((origin+np.arange(289)) % 288)*6)//288
    return p * (np.exp(np.clip(-.1*v[future_blocks]*300000/(p+300000), -np.log(1.5), 0.))*1.0045)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "audit_cuda"])
    args = parser.parse_args()
    screen_future() if args.mode == "train" else audit_cuda()
