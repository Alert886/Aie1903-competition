"""Backup diagnostic: is peak/trough timing a predictable error of the current default fusion? CPU only."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / 'lstm_scratch'))
from lstm_lab.core import Data, metrics, METRICS, sha, write_json, read_json

DEV = [720, 864, 1008]
H, P = 289, 288
SHIFTS = np.arange(-6, 7)
DEFAULT = 'temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none/{o}.npy'
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
STOP = dict(oracle_shift_min_gain_percent=0.5, past_direction_min_agreement=0.6)


def shift(pred, s):
    index = np.clip(np.arange(H)[:, None] - s[None, :], 0, H - 1)
    return np.take_along_axis(pred, index, axis=0)


def oracle(y, base):
    err0 = np.abs(base - y)
    ref = dict(abs=err0.sum(), sq=(err0 ** 2).sum(), ape=(err0 / y).sum(),
               m3=(err0 / y * (y >= 3e5)).sum(), m6=(err0 / y * (y >= 1e6)).sum())
    losses = []
    for s in SHIFTS:
        err = np.abs(shift(base, np.full(base.shape[1], s)) - y)
        losses.append(err.sum(0) / ref['abs'] + (err ** 2).sum(0) / ref['sq'] + (err / y).sum(0) / ref['ape']
                      + (err / y * (y >= 3e5)).sum(0) / ref['m3'] + (err / y * (y >= 1e6)).sum(0) / ref['m6'])
    return SHIFTS[np.argmin(losses, 0)]


def past_lag(history, origin, base):
    """Lag of the forecast profile against the mean log profile of the last two visible days, same clock."""
    steps = np.arange(P)
    recent = 0.5 * (np.log(history[origin + steps - P]) + np.log(history[origin + steps - 2 * P]))
    forecast = np.log(np.maximum(base[:P], 1.0))
    inner = np.arange(6, P - 6)
    errors = np.stack([((forecast[inner] - recent[inner - s]) ** 2).sum(0) for s in SHIFTS])
    return SHIFTS[errors.argmin(0)]


def register():
    target = ROOT / 'protocol.json'
    if target.exists():
        raise SystemExit('already registered')
    write_json(target, dict(
        created_unix=time.time(), status='registered_before_diagnostic', origins=DEV,
        reference=DEFAULT.format(o='{o}'), shifts=SHIFTS.tolist(),
        oracle='Per cell, per DEV window, integer shift minimising the summed normalised five-metric contributions using future truth. Upper bound only.',
        past='Per cell, lag of forecast log profile vs mean log profile of the last two visible days (rows strictly before origin), phases 6..281. Predicts the oracle shift direction as the opposite sign: if the forecast lags recent days by s, the correction is -s.',
        stop=STOP, stop_rule='Stop if oracle shift DEV mean gain vs current default < 0.5%, or if among cells with nonzero oracle shift and nonzero past correction the sign agreement < 60%.',
        sources={'phase.py': sha(ROOT / 'phase.py'), 'train_csv': TRAIN_SHA,
                 **{DEFAULT.format(o=o): sha(PROJECT / DEFAULT.format(o=o)) for o in DEV}}))
    print('registered')


def run():
    p = read_json(ROOT / 'protocol.json')
    for name, h in p['sources'].items():
        path = ROOT / name if name == 'phase.py' else None
        if path is not None and sha(path) != h:
            raise SystemExit('phase.py changed after registration')
        if name.endswith('.npy') and sha(PROJECT / name) != h:
            raise SystemExit('input changed: ' + name)
    if (ROOT / 'diagnostic.json').exists():
        raise SystemExit('already run')
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    ratios, agree, counted, folds = [], 0, 0, []
    for o in DEV:
        base = np.load(PROJECT / DEFAULT.format(o=o), allow_pickle=False).astype(np.float64)
        y = data.values[o:o + H]
        s = oracle(y, base)
        a, b = metrics(y, shift(base, s)), metrics(y, base)
        ratios.append([a[k] / b[k] for k in METRICS])
        correction = -past_lag(data.values[:o], o, base)
        both = (s != 0) & (correction != 0)
        agree += int((np.sign(s[both]) == np.sign(correction[both])).sum())
        counted += int(both.sum())
        folds.append(dict(origin=o, oracle_nonzero=int((s != 0).sum()), past_nonzero=int((correction != 0).sum()),
                          compared=int(both.sum()), agreed=int((np.sign(s[both]) == np.sign(correction[both])).sum())))
    r = np.array(ratios)
    gain = float(100 * (1 - r.mean()))
    agreement = agree / counted if counted else 0.0
    stop = gain < STOP['oracle_shift_min_gain_percent'] or agreement < STOP['past_direction_min_agreement']
    write_json(ROOT / 'diagnostic.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'),
                                              oracle_shift=dict(mean_gain_percent=gain, ratios=r.tolist(),
                                                                metric_gain_percent=dict(zip(METRICS, (100 * (1 - r.mean(0))).tolist()))),
                                              past_direction_agreement=agreement, compared_cells=counted, folds=folds,
                                              stop=bool(stop)))
    print('oracle_gain', round(gain, 4), 'agreement', round(agreement, 4), 'compared', counted, 'STOP' if stop else 'continue')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'run'])
    {'register': register, 'run': run}[ap.parse_args().mode]()
