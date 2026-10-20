"""Fixed three-seed channel-partition averaging; no seed selection."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
spec = importlib.util.spec_from_file_location("_registered_group_core", P / "foundation_groups_20261020/common.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
ev = prior.ev
DEV, CONF, H, C = ev.DEV, ev.CONF, 289, 576
SEEDS = [42, 1903, 2026]
METHODS = ["matched_mean", "balanced_mean"]
ELIGIBLE = METHODS
NATIVE_METHODS = [f"{kind}_s{seed}" for kind in ["matched", "balanced"] for seed in SEEDS]
CHECK_METHODS = ["matched_s42", "balanced_s42"]
EXCLUDES = [None, 0, 1, 2, 3, 4]
inputs = prior.inputs
read, sha, write = prior.read, prior.sha, prior.write


def groups(values, origin):
    ward = prior.groups(values, origin)["ward4"]
    balanced = np.arange(217, dtype=np.int64) % 4
    out = {"joint": np.zeros(217, dtype=np.int64)}
    for kind, labels in [("matched", ward), ("balanced", balanced)]:
        for seed in SEEDS:
            out[f"{kind}_s{seed}"] = labels[np.random.default_rng(seed).permutation(217)].copy()
    return out


def guard():
    protocol = read(ROOT / "protocol.json")
    reg = read(ROOT / "source_registration.json")
    assert reg["protocol_sha256"] == sha(ROOT / "protocol.json")
    for path, digest in reg["sources"].items():
        assert sha(P / path) == digest, path
    assert protocol["data"] == ev.Data().fingerprint
    ev.verify_baseline()
    return protocol


def forecast_native(method, origin):
    path = ROOT / f"runs/native/{method}/{origin}.npy"
    meta = read(path.with_suffix(".json"))
    assert meta["sha256"] == sha(path)
    assert meta["source_registration_sha256"] == sha(ROOT / "source_registration.json")
    native = np.load(path, allow_pickle=False)
    assert native.shape == (9, 217, H) and np.isfinite(native).all()
    return np.maximum(native[4].T.astype(np.float64), 0.)


def design(origin, method, control=False):
    g = ev.load(ev.BASE / f"{origin}.npy")
    if control:
        return g, g[..., None]
    family = method.removesuffix("_mean")
    q = np.mean([forecast_native(f"{family}_s{s}", origin) for s in SEEDS], axis=0)
    delta = q - forecast_native("joint", origin)
    direction = np.clip(g/(g+1000000.) * delta, -.5*g, .5*g)
    return g, np.stack([direction, g], -1)
