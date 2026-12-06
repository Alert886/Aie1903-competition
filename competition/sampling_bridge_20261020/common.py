"""Pure-model replacement differences inside the current hybrid; finite DEV screen."""
from pathlib import Path
import json
import hashlib
import sys
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.dont_write_bytecode = True
import numpy as np
ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P/"innovation_round_20261020"))
import evaluation as ev
DEV, CONF = ev.DEV, ev.CONF
METHODS = ["paired_zero_step100", "iid_zero_step100"]
ELIGIBLE = METHODS
EXCLUDES = [None, 0, 1, 2, 3, 4]
PURE = P/"volatility_subsets_20261019/runs/final/pure/gated_t300000_cell_block_exclude_M3"
NEW = P/"lstm_origin_consistency_20261020/runs/development_mean"


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    p = Path(p)
    assert not p.exists(), p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def guard():
    reg = read(ROOT/"source_registration.json")
    assert reg["protocol_sha256"] == sha(ROOT/"protocol.json")
    for path, digest in reg["sources"].items():
        assert sha(P/path) == digest, path
    for path, digest in reg["inputs"].items():
        assert sha(P/path) == digest, path
    ev.verify_baseline()
    return read(ROOT/"protocol.json")


def design(o, method, control=False):
    g = ev.load(ev.BASE/f"{o}.npy")
    if control:
        return g, g[..., None]
    delta = ev.load(NEW/method/f"{o}.npy")-ev.load(PURE/f"{o}.npy")
    return g, np.stack([np.clip(delta, -.5*g, .5*g), g], -1)
