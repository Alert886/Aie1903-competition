"""Registered pure LSTM training. This module does not open prediction caches."""
import argparse
import dataclasses
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / "lstm_accuracy_next"))
import accuracy as acc
from consistency import revision_loss, mix_gradients

DEV = [720, 864, 1008]
SEEDS = [42, 1903, 2026]
STEPS = [100, 250]
CODE_FILES = ["runner.py", "consistency.py", "checks.py", "evaluate.py", "audit.py",
              "register.py", "run_stage.py", "protocol.json"]
EXTERNAL_CODE = ["lstm_accuracy_next/accuracy.py", "lstm_pure_next/pure_lstm.py", "lstm_scratch/lstm_lab/core.py"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def protocol():
    p = ROOT / "protocol.json"
    return read(p if p.exists() else ROOT / "protocol_draft.json")


def configs():
    return protocol()["recipes"]


def cfg(seed):
    c = next(x for x in acc.configurations() if x.name == "normal_peer_season")
    return dataclasses.replace(c, seed=seed)


def source_hashes():
    return {str(p.relative_to(PROJECT)).replace("\\", "/"): sha(p)
            for p in [*(ROOT / n for n in CODE_FILES), *(PROJECT / n for n in EXTERNAL_CODE)]}


def guard(cuda=False):
    reg = read(ROOT / "runs/registration.json")
    assert reg["sources"] == source_hashes(), "Frozen source mismatch"
    assert reg["data"] == acc.Data().fingerprint, "Data mismatch"
    if cuda:
        token = read(ROOT / "runs/gpu_authorization.json")
        assert token["parent_authorized"] and token["protocol_sha256"] == sha(ROOT / "protocol.json")
        assert token["previous_gpu_owner_released"], "GPU handoff required"
    return reg


def folder(recipe, seed, origin):
    return ROOT / f"runs/models/{recipe}/{seed}/{origin}"


def tensor_hash(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def draw(bank, generator, iid=False):
    n = len(bank.origins) - 1
    if iid:
        a = torch.randint(n, (2,), generator=generator)
        b = torch.randint(n, (2,), generator=generator)
    else:
        a = torch.randint(n - 2, (2,), generator=generator)
        b = a + 2
    return a.to(bank.device), b.to(bank.device)


def rng_state(device):
    return (torch.random.get_rng_state(), torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None)


def restore_rng(state, device):
    torch.random.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def paired_forward(model, left, right, step_seed):
    torch.manual_seed(step_seed)
    if left["x"].is_cuda:
        torch.cuda.manual_seed_all(step_seed)
    device = left["x"].device
    before = rng_state(device)
    a = model(left)
    after = rng_state(device)
    restore_rng(before, device)
    b = model(right)
    restore_rng(after, device)
    return a, b, tensor_hash([before[0], *([before[1]] if before[1] is not None else [])])


def objective(model, bank, a, b, recipe, seed, step):
    left, right = bank.batch(a), bank.batch(b)
    out_a, out_b, rng_hash = paired_forward(model, left, right, seed * 10000000 + bank.cutoff * 1000 + step)
    main = .5 * (acc.loss(out_a, left, model.cfg, bank.scales)
                 + acc.loss(out_b, right, model.cfg, bank.scales))
    aux, counts = revision_loss(out_a["point"], out_b["point"], bank.os[a], bank.os[b],
                               bank.cutoff, bank.sd, permuted=recipe["alignment"].startswith("rotate"),
                               require_pair=recipe["id"] != "iid_zero")
    return main, aux, counts, rng_hash


def train_one(recipe, seed, origin, device="cuda"):
    assert origin in DEV and seed in SEEDS
    out = folder(recipe["id"], seed, origin)
    identity = dict(recipe=recipe, seed=seed, origin=origin, checkpoints=STEPS,
                    config=dataclasses.asdict(cfg(seed)), sources=source_hashes())
    if (out / "complete.json").exists():
        assert read(out / "complete.json")["identity"] == identity
        return
    out.mkdir(parents=True, exist_ok=True)
    acc.runtime(seed)
    bank = acc.Bank(acc.Data(), origin, cfg(seed), device)
    model = acc.Model(cfg(seed)).to(device)
    initial_sha = tensor_hash(model.state_dict().values())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    params = list(model.parameters())
    generator = torch.Generator().manual_seed(seed * 100000 + origin)
    sampler = []
    rng_hashes = []
    history = []
    sums = {k: 0. for k in ["main_loss", "auxiliary_loss", "cosine", "lambda_used", "main_norm", "auxiliary_norm"]}
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, 251):
        model.train()
        a, b = draw(bank, generator, recipe["id"] == "iid_zero")
        sampler.append([a.cpu().tolist(), b.cpu().tolist()])
        opt.zero_grad(set_to_none=True)
        main, aux, counts, rng_hash = objective(model, bank, a, b, recipe, seed, step)
        assert torch.isfinite(main) and torch.isfinite(aux)
        g_e = torch.autograd.grad(main, params, retain_graph=True)
        g_s = torch.autograd.grad(aux, params)
        mixed, stats = mix_gradients(g_e, g_s, recipe["beta"], recipe["gradient_protection"] == "positive_cosine")
        for p, g in zip(params, mixed):
            p.grad = g
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        stats.update(main_loss=float(main.detach()), auxiliary_loss=float(aux.detach()))
        for k in sums:
            sums[k] += stats[k]
        rng_hashes.append(rng_hash)
        if step in STEPS:
            pred = acc.infer(model, bank)
            assert pred.shape == (289, 217) and np.isfinite(pred).all() and (pred >= 0).all()
            np.save(out / f"step{step:04}.npy", pred)
            torch.save(dict(identity=identity, state_dict=model.state_dict(), step=step),
                       out / f"step{step:04}.pt")
            row = dict(step=step, seconds=time.perf_counter() - start,
                       **{k: v / step for k, v in sums.items()})
            history.append(row)
            print(json.dumps(dict(recipe=recipe["id"], seed=seed, origin=origin, **row)), flush=True)
    write(out / "complete.json", dict(identity=identity, history=history, initial_sha256=initial_sha,
                                      sampler=sampler, sampler_sha256=hashlib.sha256(json.dumps(sampler).encode()).hexdigest(),
                                      dropout_rng_sha256=hashlib.sha256(json.dumps(rng_hashes).encode()).hexdigest(),
                                      peak_memory_bytes=torch.cuda.max_memory_allocated()))
    del bank, model, opt, mixed, g_e, g_s
    gc.collect()
    torch.cuda.empty_cache()


class Ledger:
    def __init__(self, phase):
        self.phase = phase
    def __enter__(self):
        p = ROOT / "runs/budget.json"
        self.state = read(p) if p.exists() else dict(cap_seconds=3600, charged_seconds=0., events=[])
        assert self.state["charged_seconds"] < 3600
        self.start = time.perf_counter()
        return self
    def check(self):
        assert self.state["charged_seconds"] + time.perf_counter() - self.start < 3600, "GPU stage cap"
    def __exit__(self, typ, exc, tb):
        seconds = time.perf_counter() - self.start
        self.state["charged_seconds"] += seconds
        self.state["events"].append(dict(phase=self.phase, seconds=seconds, complete=typ is None, unix=time.time()))
        write(ROOT / "runs/budget.json", self.state)


def screen():
    guard(cuda=True)
    assert read(ROOT / "runs/cpu_checks.json")["passed"]
    with Ledger("DEV_training") as ledger:
        for recipe in configs():
            for seed in SEEDS:
                for origin in DEV:
                    ledger.check()
                    train_one(recipe, seed, origin)
    print("DEV_TRAINING_COMPLETE", flush=True)


def cuda_audit():
    guard(cuda=True)
    acc.runtime(42)
    rows = []
    with Ledger("126_reload_future_checks") as ledger:
        for origin in DEV:
            data = acc.Data()
            changed = acc.Data()
            changed.values[origin:] = changed.values[origin:][::-1] * 19 + 7
            for seed in SEEDS:
                c = cfg(seed)
                bank = acc.Bank(data, origin, c, "cuda", training=False)
                poison = acc.Bank(changed, origin, c, "cuda", training=False)
                for recipe in configs():
                    for step in STEPS:
                        ledger.check()
                        p = folder(recipe["id"], seed, origin)
                        ck = torch.load(p / f"step{step:04}.pt", map_location="cuda", weights_only=True)
                        assert ck["identity"]["sources"] == source_hashes()
                        model = acc.Model(c).cuda()
                        model.load_state_dict(ck["state_dict"])
                        a = acc.infer(model, bank)
                        b = acc.infer(model, poison)
                        expected = np.load(p / f"step{step:04}.npy", allow_pickle=False)
                        np.testing.assert_array_equal(a, expected)
                        np.testing.assert_array_equal(a, b)
                        rows.append(dict(recipe=recipe["id"], seed=seed, origin=origin, step=step,
                                         checkpoint_sha256=sha(p / f"step{step:04}.pt"),
                                         prediction_sha256=sha(p / f"step{step:04}.npy"),
                                         reload_max_abs=0., future_replace_max_abs=0.))
                        del model
                del bank, poison
                gc.collect()
                torch.cuda.empty_cache()
    assert len(rows) == 126
    write(ROOT / "runs/audit_cuda.json", dict(passed=True, count=len(rows), rows=rows,
                                             protocol_sha256=sha(ROOT / "protocol.json")))
    print("CUDA_AUDIT_126_PASS_GPU_RELEASED", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["screen", "cuda_audit"])
    args = p.parse_args()
    globals()[args.mode]()
