"""Pure raw-data LSTM training and immutable-checkpoint validation."""
import argparse
import dataclasses
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / "lstm_accuracy_next"))
import accuracy as acc
from alignment import auxiliary, mixed_gradients

DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
SEEDS = [42, 1903, 2026]
STEPS = [100, 250]
FILES = ["runner.py", "alignment.py", "check_alignment.py", "checks.py", "evaluate.py",
         "register.py", "audit.py", "protocol.json"]
EXTERNAL = ["lstm_accuracy_next/accuracy.py", "lstm_pure_next/pure_lstm.py", "lstm_scratch/lstm_lab/core.py"]
REFS = {
    "current_pure": "lstm_paired_sampling_20261020/runs/final/iid_zero/equal_average",
    "pure9": "lstm_accuracy_next/runs/final/ensemble/equal_average",
    "old_normal": "lstm_accuracy_next/runs/final/member2/equal_average",
    "old7525": "lstm_refine_20261018/runs/cache_final/head09_alpha0p25",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf-8", newline="\n")


def protocol():
    path = ROOT / "protocol.json"
    return read(path if path.exists() else ROOT / "protocol_draft.json")


def cfg(seed):
    c = next(c for c in acc.configurations() if c.name == "normal_peer_season")
    return dataclasses.replace(c, seed=seed)


def sources():
    return {p.relative_to(PROJECT).as_posix(): sha(p)
            for p in [*(ROOT/f for f in FILES), *(PROJECT/f for f in EXTERNAL)]}


def guard(cuda=False, confirmation=False):
    reg = read(ROOT/"runs/registration.json")
    assert sources() == reg["sources"], "Frozen source mismatch"
    assert acc.Data().fingerprint == reg["data"], "Dataset mismatch"
    if cuda:
        token = read(ROOT/("runs/confirmation_authorization.json" if confirmation else "runs/gpu_authorization.json"))
        assert token["parent_authorized"] and token["previous_gpu_owner_released"]
        assert token["protocol_sha256"] == sha(ROOT/"protocol.json")
    if confirmation:
        frozen = read(ROOT/"runs/frozen.json")
        assert len(frozen["candidates"]) == 1 and not frozen["CONF_read"]
        token = read(ROOT/"runs/confirmation_authorization.json")
        assert token["frozen_sha256"] == sha(ROOT/"runs/frozen.json")
        global_path = PROJECT/token["global_frozen_path"]
        assert sha(global_path) == token["global_frozen_sha256"]
        assert token["parent_authorized"], "Parent global freeze authorization required"
    return reg


def tensor_hash(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def draw(bank, generator):
    n = len(bank.origins)-1
    return tuple(torch.randint(n, (2,), generator=generator).to(bank.device) for _ in range(2))


def rng_state(device):
    return torch.random.get_rng_state(), torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None


def restore_rng(state, device):
    torch.random.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def paired_forward(model, left, right, step_seed):
    torch.manual_seed(step_seed)
    device = left["x"].device
    if left["x"].is_cuda:
        torch.cuda.manual_seed_all(step_seed)
    before = rng_state(device)
    a = model(left)
    after = rng_state(device)
    restore_rng(before, device)
    b = model(right)
    restore_rng(after, device)
    return a, b, tensor_hash([before[0], *([before[1]] if before[1] is not None else [])])


def objective(model, bank, a, b, seed, step, override=None):
    left, right = (bank.batch(a), bank.batch(b)) if override is None else override
    oa, ob, rng_hash = paired_forward(model, left, right, seed*10000000 + bank.cutoff*1000 + step)
    main = .5*(acc.loss(oa, left, model.cfg, bank.scales)+acc.loss(ob, right, model.cfg, bank.scales))
    # Concatenating windows ensures a single mean over valid windows even when
    # a half-batch has fewer complete labels than the other.
    batch = dict(target=torch.cat([left["target"], right["target"]]),
                 weight=torch.cat([left["weight"], right["weight"]]), sd=bank.sd)
    aux, blocks = auxiliary(torch.cat([oa["point"], ob["point"]]), batch)
    return main, aux, blocks, rng_hash


def folder(recipe, seed, origin):
    return ROOT/f"runs/models/{recipe}/{seed}/{origin}"


def train_one(recipe, seed, origin, checkpoints):
    out = folder(recipe["id"], seed, origin)
    identity = dict(recipe=recipe, seed=seed, origin=origin, checkpoints=checkpoints,
                    config=dataclasses.asdict(cfg(seed)), sources=sources())
    if (out/"complete.json").exists():
        assert read(out/"complete.json")["identity"] == identity
        return
    assert not (out/f"step{checkpoints[0]:04}.pt").exists(), "Partial run: preserve and investigate before restart"
    out.mkdir(parents=True, exist_ok=True)
    acc.runtime(seed)
    bank = acc.Bank(acc.Data(), origin, cfg(seed), "cuda")
    model = acc.Model(cfg(seed)).cuda()
    params = list(model.parameters())
    initial_sha = tensor_hash(model.state_dict().values())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed*100000+origin)
    sampler, rng, history = [], [], []
    sums = {k:0. for k in ["main_loss", "aux_loss", "main_norm", "auxiliary_norm", "coefficient", "cosine", "auxiliary_ratio"]}
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, max(checkpoints)+1):
        model.train()
        a, b = draw(bank, generator)
        sampler.append([a.cpu().tolist(), b.cpu().tolist()])
        opt.zero_grad(set_to_none=True)
        main, aux, counts, rng_hash = objective(model, bank, a, b, seed, step)
        assert torch.isfinite(main) and torch.isfinite(aux)
        ge = torch.autograd.grad(main, params, retain_graph=True)
        ga = torch.autograd.grad(aux, params)
        mixed, stats = mixed_gradients(ge, ga, recipe["aux_gradient_ratio"])
        for p, g in zip(params, mixed):
            p.grad = g
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        stats.update(main_loss=float(main.detach()), aux_loss=float(aux.detach()))
        for k in sums:
            sums[k] += stats[k]
        rng.append(rng_hash)
        if step in checkpoints:
            pred = acc.infer(model, bank)
            assert pred.shape == (289,217) and np.isfinite(pred).all() and (pred>=0).all()
            np.save(out/f"step{step:04}.npy", pred)
            torch.save(dict(identity=identity, state_dict=model.state_dict(), step=step), out/f"step{step:04}.pt")
            row = dict(step=step, seconds=time.perf_counter()-start, **{k:v/step for k,v in sums.items()})
            history.append(row)
            print(json.dumps(dict(recipe=recipe["id"], seed=seed, origin=origin, **row)), flush=True)
    write(out/"complete.json", dict(identity=identity, history=history, initial_sha256=initial_sha,
          sampler_sha256=hashlib.sha256(json.dumps(sampler).encode()).hexdigest(), sampler=sampler,
          dropout_rng_sha256=hashlib.sha256(json.dumps(rng).encode()).hexdigest(),
          peak_memory_bytes=torch.cuda.max_memory_allocated()))
    del model, bank, opt, ge, ga, mixed
    gc.collect()
    torch.cuda.empty_cache()


class Ledger:
    def __init__(self, phase):
        self.phase = phase
    def __enter__(self):
        self.path = ROOT/"runs/budget.json"
        self.state = read(self.path) if self.path.exists() else dict(cap_seconds=3600, charged_seconds=0., events=[])
        self.start = time.perf_counter()
        self.check()
        return self
    def check(self):
        assert self.state["charged_seconds"]+time.perf_counter()-self.start < self.state["cap_seconds"], "GPU phase budget"
    def __exit__(self, typ, value, tb):
        seconds = time.perf_counter()-self.start
        self.state["charged_seconds"] += seconds
        self.state["events"].append(dict(phase=self.phase, seconds=seconds, complete=typ is None, epoch=time.time()))
        write(self.path, self.state)


def screen():
    guard(cuda=True)
    assert read(ROOT/"runs/cpu_checks.json")["passed"]
    with Ledger("DEV_18_training") as ledger:
        for recipe in protocol()["recipes"]:
            for seed in SEEDS:
                for origin in DEV:
                    ledger.check()
                    train_one(recipe, seed, origin, STEPS)
    print("DEV_18_TRAINING_COMPLETE", flush=True)


def confirmation_jobs():
    guard(confirmation=True)
    winner = read(ROOT/"runs/frozen.json")["candidates"][0]
    return [r for r in protocol()["recipes"] if r["id"] in ["iid_shape_zero",winner["recipe"]]], [winner["step"]]


def confirm_train():
    guard(cuda=True, confirmation=True)
    recipes, steps = confirmation_jobs()
    with Ledger("fixed_confirmation_training") as ledger:
        for recipe in recipes:
            for seed in SEEDS:
                for origin in CONF+[1728]:
                    ledger.check()
                    train_one(recipe, seed, origin, steps)
    print("FIXED_CONFIRM_TRAINING_COMPLETE", flush=True)


def cuda_audit(confirmation=False):
    guard(cuda=True, confirmation=confirmation)
    recipes, steps = confirmation_jobs() if confirmation else (protocol()["recipes"], STEPS)
    origins = CONF+[1728] if confirmation else DEV
    acc.runtime(42)
    rows = []
    with Ledger("confirmation_reload" if confirmation else "DEV_36_reload") as ledger:
        for origin in origins:
            original, changed = acc.Data(), acc.Data()
            changed.values[origin:] = changed.values[origin:][::-1]*19+7
            for seed in SEEDS:
                c = cfg(seed)
                bank = acc.Bank(original, origin, c, "cuda", training=False)
                poison = acc.Bank(changed, origin, c, "cuda", training=False)
                for recipe in recipes:
                    for step in steps:
                        ledger.check()
                        f = folder(recipe["id"], seed, origin)
                        ck = torch.load(f/f"step{step:04}.pt", map_location="cuda", weights_only=True)
                        assert ck["identity"]["sources"] == sources()
                        model = acc.Model(c).cuda()
                        model.load_state_dict(ck["state_dict"])
                        p, q = acc.infer(model, bank), acc.infer(model, poison)
                        np.testing.assert_array_equal(p, np.load(f/f"step{step:04}.npy", allow_pickle=False))
                        np.testing.assert_array_equal(p, q)
                        rows.append(dict(recipe=recipe["id"], seed=seed, origin=origin, step=step,
                             checkpoint_sha256=sha(f/f"step{step:04}.pt"), prediction_sha256=sha(f/f"step{step:04}.npy"),
                             reload_max_abs=0., future_replace_max_abs=0.))
                        del model
                del bank, poison
                gc.collect()
                torch.cuda.empty_cache()
    assert len(rows) == len(recipes)*len(steps)*len(SEEDS)*len(origins)
    write(ROOT/("runs/audit_confirmation_cuda.json" if confirmation else "runs/audit_cuda.json"),
          dict(passed=True, count=len(rows), rows=rows, protocol_sha256=sha(ROOT/"protocol.json")))
    print(f"CUDA_{len(rows)}_AUDIT_PASS_GPU_RELEASED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["screen", "cuda_audit", "confirm_train", "confirm_audit"])
    arg = parser.parse_args()
    if arg.mode == "confirm_audit":
        cuda_audit(True)
    else:
        globals()[arg.mode]()
