"""Backup after the high-flow block-level probe stopped: can the coarse Toto profile predict a time shift?"""
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'lstm_scratch'))
from lstm_lab.core import Data, sha, write_json, read_json

DEV = [720, 864, 1008]
H, K = 289, 6
SHIFTS = np.arange(-6, 7)
SEED = 0
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
CURRENT = 'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/{o}.npy'
COARSE = 'foundation_temporal_20261018/runs/forecasts/raw_k6/{o}.npy'


def shift(a, s):
    index = np.clip(np.arange(a.shape[0])[:, None] - s[None, :], 0, a.shape[0] - 1)
    return np.take_along_axis(a, index, axis=0)


def blocks(fine):
    return fine[:288].reshape(-1, K, 217).mean(1)


def best_shift(reference, target):
    """Per cell, integer fine shift of `reference` whose block profile is closest to `target` blocks."""
    losses = []
    for s in SHIFTS:
        moved = blocks(shift(reference, np.full(reference.shape[1], s)))
        losses.append(((moved - target) ** 2).sum(0))
    return SHIFTS[np.argmin(losses, 0)]


def register():
    if (ROOT / 'protocol.json').exists():
        raise SystemExit('already registered')
    files = {pattern.format(o=o): sha(P / pattern.format(o=o)) for o in DEV for pattern in (CURRENT, COARSE)}
    write_json(ROOT / 'protocol.json', dict(
        created_unix=time.time(), status='registered_before_diagnostic', origins=DEV,
        motivation='The high-flow block-level probe in ../fusion_blockgate_20261019 failed its gate. This backup asks only whether the cached 30-minute Toto profile predicts the direction of a fine time shift.',
        signal='Per cell, integer shift in -6..6 minimising squared error between the shifted forecast block means and the cached raw_k6 blocks. Oracle uses the actual series in place of raw_k6. Shuffled control permutes raw_k6 across cells inside each block, seed 0.',
        gate='Among cells where both the Toto shift and the oracle shift are nonzero, sign agreement must be >= 60% and at least 10 percentage points above the same statistic with shuffled raw_k6. Otherwise stop the fusion route; no coefficient is fit.',
        sources={'phase.py': sha(ROOT / 'phase.py'), 'train_csv': TRAIN_SHA}, input_sha256=files))
    print('registered')


def run():
    p = read_json(ROOT / 'protocol.json')
    if p['sources']['phase.py'] != sha(ROOT / 'phase.py'):
        raise SystemExit('source changed')
    for name, h in p['input_sha256'].items():
        if sha(P / name) != h:
            raise SystemExit('input changed: ' + name)
    if (ROOT / 'diagnostic.json').exists():
        raise SystemExit('already run')
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    rng = np.random.default_rng(SEED)
    agreed = compared = shuffled_agreed = shuffled_compared = 0
    for o in DEV:
        g = np.load(P / CURRENT.format(o=o), allow_pickle=False).astype(np.float64)
        q = np.load(P / COARSE.format(o=o), allow_pickle=False).astype(np.float64)
        y = data.values[o:o + H]
        toto = best_shift(g, q)
        oracle = best_shift(g, blocks(y))
        both = (toto != 0) & (oracle != 0)
        agreed += int((np.sign(toto[both]) == np.sign(oracle[both])).sum())
        compared += int(both.sum())
        shuffled = q.copy()
        for block in range(q.shape[0]):
            shuffled[block] = q[block, rng.permutation(217)]
        alt = best_shift(g, shuffled)
        both_alt = (alt != 0) & (oracle != 0)
        shuffled_agreed += int((np.sign(alt[both_alt]) == np.sign(oracle[both_alt])).sum())
        shuffled_compared += int(both_alt.sum())
    agreement = agreed / compared if compared else 0.0
    shuffled_agreement = shuffled_agreed / shuffled_compared if shuffled_compared else 0.0
    passed = agreement >= 0.60 and agreement >= shuffled_agreement + 0.10
    write_json(ROOT / 'diagnostic.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'), agreement=agreement,
                                              compared=compared, shuffled_agreement=shuffled_agreement,
                                              shuffled_compared=shuffled_compared, passed=bool(passed)))
    print('agreement', round(agreement, 4), 'compared', compared, 'shuffled', round(shuffled_agreement, 4),
          'PASS' if passed else 'STOP')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'run'])
    {'register': register, 'run': run}[ap.parse_args().mode]()
