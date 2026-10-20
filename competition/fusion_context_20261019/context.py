"""Backup after ../fusion_lagged_20261019 stopped at D2: same-origin Toto medians over contexts 288/416/576, averaged, zero-fit chain."""
from pathlib import Path
import argparse
import os
import sys
import time
import importlib.metadata as metadata
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
LAGGED = P / 'fusion_lagged_20261019'
sys.path.insert(0, str(LAGGED))
sys.path.insert(0, str(P / 'lstm_scratch'))
from lstm_lab.core import Data, metrics, METRICS, sha, write_json, read_json

DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
ALL = sorted(DEV + CONF)
FINAL = 1728
ORIGINS = ALL + [FINAL]
H = 289
TOL = 1e-8
CONTEXTS = [288, 416, 576]
D1_MIN = 0.08
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'


def inputs(values, origin, context):
    x = values[:origin][-context:]
    x = x[-(len(x) // 32) * 32:]
    return np.ascontiguousarray(x.T.astype(np.float32))


def member(o, c):
    return np.load(ROOT / 'runs/members' / f'{o}_c{c}.npy', allow_pickle=False)


def register():
    if (ROOT / 'protocol.json').exists():
        raise SystemExit('already registered')
    write_json(ROOT / 'protocol.json', dict(
        created_unix=time.time(), status='registered_before_generation_and_any_target_read',
        motivation='Backup named in the fusion research memo. The lagged-origin average failed D2 (Toto alone worse by 0.93%/1.41%), so diversity here comes from history length at the same origin, with no stale data.',
        members='Pinned Toto-2 1B raw joint q0.5 at origin o with contexts 288, 416, 576 (oldest points dropped to a multiple of 32); arithmetic mean.',
        chain='Same zero-fit frozen chain as ../fusion_lagged_20261019 (gate -> distribution -> load shape).',
        lag0='The c576 member is the regenerated lag-0 member of ../fusion_lagged_20261019 when bitwise equal to a new forward; otherwise the new forward is used.',
        D1=f'Label-free median over six windows of ||qbar - q576|| / ||q576 - b|| on b >= 3e5 points must be >= {D1_MIN}.',
        D2='Toto alone on DEV truth: qbar vs q576. RMSE and M6 strictly lower in >= 2/3 DEV windows and mean of 15 ratios < 1.',
        D3='Chain(qbar) on DEV vs current default and fixed target: >= 4 strict metric wins, positive gain, >= 2/3 folds, worst single <= 2%; DEV fixed-target gain above C2-C5.',
        controls=dict(C1='chain(q576)', C2='single c288 member', C3='permuted difference within b deciles (seed 0)',
                      C4='q576 moving average matched in second-difference energy', C5='calibration only on the gate cal, six protected subsets'),
        freeze='At most one.', acceptance='Six windows vs both references: >= 4 strict metric wins, positive gain, >= 4/6 folds, every fold-metric <= 1.02. No change after CONF.',
        sources={'context.py': sha(ROOT / 'context.py'), 'lagged.py': sha(LAGGED / 'lagged.py'), 'generate.py': sha(LAGGED / 'generate.py'),
                 'lagged_protocol': sha(LAGGED / 'protocol.json'), 'train_csv': TRAIN_SHA}))
    print('registered')


def guard():
    p = read_json(ROOT / 'protocol.json')
    for name, path in [('context.py', ROOT / 'context.py'), ('lagged.py', LAGGED / 'lagged.py'), ('generate.py', LAGGED / 'generate.py')]:
        if p['sources'][name] != sha(path):
            raise SystemExit(name + ' changed after registration')
    return p


def generate():
    guard()
    import generate as g
    import torch
    from toto2 import Toto2Model
    if metadata.version('toto-2') != '2.0.0':
        raise SystemExit('toto-2 version changed')
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = Toto2Model.from_pretrained(g.CHECKPOINT, local_files_only=True, token=False).to('cuda').eval()
    data = Data()
    out = ROOT / 'runs/members'
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for o in ORIGINS:
        for c in CONTEXTS:
            path = out / f'{o}_c{c}.npy'
            if path.exists():
                raise SystemExit('member exists')
            x = inputs(data.values, o, c)
            altered = data.values.copy()
            altered[o:] = 1e12
            if not np.array_equal(x, inputs(altered, o, c)):
                raise RuntimeError('input reads rows at or after the origin')
            m = g.forward(model, x, H)
            np.save(path, m)
            records.append(dict(origin=o, context=c, input_points=int(x.shape[1]), sha256=sha(path),
                                equals_lagged_lag0=bool(c == 576 and np.array_equal(m, np.load(LAGGED / f'runs/members/{o}_lag00.npy')))))
            print('MEMBER', o, c, flush=True)
    write_json(ROOT / 'runs/members.json', dict(records=records, versions={n: metadata.version(n) for n in ['torch', 'toto-2', 'numpy']},
                                                 protocol_sha256=sha(ROOT / 'protocol.json')))
    print('DONE', len(records))


def setup():
    guard()
    import lagged as lg
    for r in read_json(ROOT / 'runs/members.json')['records']:
        if sha(ROOT / 'runs/members' / f"{r['origin']}_c{r['context']}.npy") != r['sha256']:
            raise SystemExit('member changed')
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    q0 = {o: member(o, 576) for o in ORIGINS}
    qbar = {o: np.mean([member(o, c) for c in CONTEXTS], axis=0) for o in ORIGINS}
    return lg, data, q0, qbar


def diagnose():
    lg, data, q0, qbar = setup()
    if (ROOT / 'runs/diagnostic.json').exists():
        raise SystemExit('already diagnosed')
    ratios, levels = {}, {}
    for o in ORIGINS:
        b = np.load(lg.FIXED / f'{o}.npy')
        mask = b >= 3e5
        ratios[o] = float(np.sqrt(((qbar[o] - q0[o])[mask] ** 2).sum()) / np.sqrt(((q0[o] - b)[mask] ** 2).sum()))
        levels[o] = float(qbar[o].sum() / q0[o].sum())
    median = float(np.median([ratios[o] for o in ALL]))
    alone = lg.compare(data, DEV, qbar, q0)
    r = np.array(alone['ratios'])
    rmse_m6 = bool(((r[:, 1] < 1 - TOL).sum() >= 2) and ((r[:, 4] < 1 - TOL).sum() >= 2))
    passed = bool(median >= D1_MIN and rmse_m6 and r.mean() < 1)
    write_json(ROOT / 'runs/diagnostic.json', dict(R=ratios, level_ratio=levels, median_six=median, toto_alone_vs_q576=alone,
                                                    rmse_m6_two_of_three=rmse_m6, passed=passed))
    print('D1 median R', round(median, 4), 'D2', round(alone['mean_gain_percent'], 4), alone['metric_wins'],
          {k: round(v, 3) for k, v in alone['metric_gain_percent'].items()}, 'PASS' if passed else 'STOP')


def develop():
    lg, data, q0, qbar = setup()
    if not read_json(ROOT / 'runs/diagnostic.json')['passed']:
        raise SystemExit('diagnostics stopped the backup')
    if (ROOT / 'runs/development.json').exists():
        raise SystemExit('development already run')
    chain = lg.Chain()
    refs = dict(current={o: np.load(lg.DEFAULT / f'{o}.npy') for o in DEV}, fixed_target={o: np.load(lg.FIXED / f'{o}.npy') for o in DEV})
    rng = np.random.default_rng(0)
    permuted = {}
    for o in ORIGINS:
        diff = qbar[o] - q0[o]
        cell_b = np.load(lg.FIXED / f'{o}.npy').mean(0)
        decile = np.searchsorted(np.quantile(cell_b, np.linspace(0, 1, 11)[1:-1]), cell_b, side='right')
        shuffled = diff.copy()
        for k in range(10):
            idx = np.flatnonzero(decile == k)
            shuffled[:, idx] = diff[:, rng.permutation(idx)]
        permuted[o] = np.maximum(q0[o] + shuffled, 0.0)

    def energy(a):
        return float((np.diff(a, n=2, axis=0) ** 2).sum())

    def smooth(a, w):
        if w == 1:
            return a
        pad = np.pad(a, ((w // 2, w // 2), (0, 0)), mode='edge')
        c = np.concatenate([np.zeros((1, a.shape[1])), pad.cumsum(0)])
        return (c[w:] - c[:-w]) / w

    width = min(lg.SMOOTH_WIDTHS, key=lambda w: sum(abs(np.log(max(energy(smooth(q0[o], w)), 1e-300)) - np.log(max(energy(qbar[o]), 1e-300))) for o in ORIGINS))
    variants = dict(candidate=qbar, C1=q0, C2={o: member(o, 288) for o in ORIGINS}, C3=permuted, C4={o: smooth(q0[o], width) for o in ORIGINS})
    rows = {}
    for name, q in variants.items():
        pred = {o: chain(o, q[o]) for o in DEV}
        rows[name] = {k: lg.compare(data, DEV, pred, v) for k, v in refs.items()}
    rows['C5'] = lg.protected_choice(data, chain, q0, refs)
    cand = rows['candidate']
    controls = [rows[k]['fixed_target']['mean_gain_percent'] for k in ['C2', 'C3', 'C4']] + ([rows['C5']['fixed_target']['mean_gain_percent']] if rows['C5'] else [])
    ok = all(r['metric_wins'] >= 4 and r['mean_gain_percent'] > 1e-6 and r['fold_wins'] >= 2
             and r['worst_single_deterioration_percent'] <= 2 + 1e-6 for r in cand.values())
    ok = ok and cand['fixed_target']['mean_gain_percent'] > max(controls) + 1e-6
    write_json(ROOT / 'runs/development.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'), smoothing_width=width, rows=rows, candidate_eligible=bool(ok)))
    write_json(ROOT / 'runs/frozen.json', dict(created_unix=time.time(), development_sha256=sha(ROOT / 'runs/development.json'),
                                                selected=[dict(contexts=CONTEXTS)] if ok else [], CONF_not_read=True))
    for name, rep in rows.items():
        if rep is None:
            print(name, 'infeasible')
            continue
        c, f = rep['current'], rep['fixed_target']
        print(name, 'current', round(c['mean_gain_percent'], 4), c['metric_wins'], c['fold_wins'],
              {k: round(v, 3) for k, v in c['metric_gain_percent'].items()}, '| fixed', round(f['mean_gain_percent'], 4), f['metric_wins'])
    print('FROZEN' if ok else 'EMPTY')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'generate', 'diagnose', 'develop'])
    globals()[ap.parse_args().mode]()
