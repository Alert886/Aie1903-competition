"""History-only grouping of a frozen multivariate forecaster."""
from pathlib import Path
import hashlib
import json
import os
import sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.dont_write_bytecode = True
import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / "innovation_round_20261020"))
import evaluation as ev
DEV, CONF, H, C = ev.DEV, ev.CONF, 289, 576
METHODS = ["ward4", "ward16", "random4", "random16", "singleton"]
ELIGIBLE = ["ward4", "ward16"]
EXCLUDES = [None, 0, 1, 2, 3, 4]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    assert not path.exists(), path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def inputs(values, origin):
    assert origin >= C
    x = np.ascontiguousarray(values[origin-C:origin].T, dtype=np.float32)
    assert x.shape == (217, C) and np.isfinite(x).all() and (x >= 0).all()
    return x


def groups(values, origin):
    x = np.log1p(values[origin-C:origin].T.astype(np.float64))
    x -= x.mean(1, keepdims=True)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    tree = linkage(x, method="ward", optimal_ordering=False)
    out = {"joint": np.zeros(217, dtype=np.int64), "singleton": np.arange(217, dtype=np.int64)}
    for k in [4, 16]:
        labels = cut_tree(tree, n_clusters=k).ravel().astype(np.int64)
        assert len(np.unique(labels)) == k
        random = labels[np.random.default_rng(42).permutation(217)].copy()
        np.testing.assert_array_equal(np.bincount(labels), np.bincount(random))
        out[f"ward{k}"] = labels
        out[f"random{k}"] = random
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


def forecast(method, origin):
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
    delta = forecast(method, origin) - forecast("joint", origin)
    direction = np.clip(g / (g + 1000000.) * delta, -.5*g, .5*g)
    return g, np.stack([direction, g], -1)
