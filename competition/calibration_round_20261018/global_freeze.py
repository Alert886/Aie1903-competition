"""Parent freeze: bind every branch record and rank fused candidates before any confirmation window is read."""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'lstm_scratch'))
from lstm_lab.core import sha, write_json, read_json, Data, metrics, METRICS
import numpy as np

GLOBAL = ROOT / 'global_frozen.json'
FILES = [
    'calibration_round_20261018/protocol.json',
    'calibration_round_20261018/global_freeze.py',
    'calibration_continuation_20261018/protocol.json',
    'calibration_continuation_20261018/development.json',
    'calibration_continuation_20261018/frozen.json',
    'calibration_continuation_20261018/audit_result.json',
    'calibration_loadshape_20261018/protocol.json',
    'calibration_loadshape_20261018/loadshape.py',
    'calibration_loadshape_20261018/development.json',
    'calibration_loadshape_20261018/frozen.json',
    'calibration_loadshape_20261018/development_audit.json',
    'calibration_loadshape_20261018/verify.py',
    'foundation_smoothclock_20261018/protocol.json',
    'foundation_smoothclock_20261018/source_registration.json',
    'foundation_smoothclock_20261018/smoothclock.py',
    'foundation_smoothclock_20261018/run_smooth.py',
    'foundation_smoothclock_20261018/fit.py',
    'foundation_smoothclock_20261018/runs/development.json',
    'foundation_smoothclock_20261018/runs/verification.json',
    'foundation_smoothclock_20261018/runs/frozen.json',
    'foundation_smoothclock_20261018/runs/independent_audit.json',
    'lstm_member_swap_20261018/protocol.json',
    'lstm_member_swap_20261018/runs/frozen.json',
    'lstm_member_swap_20261018/runs/independent_audit.json',
]
SMOOTH = P / 'foundation_smoothclock_20261018'
LOAD = P / 'calibration_loadshape_20261018'
CURRENT = P / 'temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none'
TARGET = P / 'accuracy_seed_next/runs/objective_blend/equal_average'
CONF = [576, 1152, 1439]
ALL = [576, 720, 864, 1008, 1152, 1439]
TOL = 1e-8


def candidates():
    rows = []
    for r in read_json(LOAD / 'frozen.json')['selected']:
        rows.append(dict(branch='calibration_loadshape_20261018', name=r['name'],
                         current_metric_wins=r['current']['metric_wins'],
                         target_dev_mean_gain_percent=r['target']['mean_gain_percent'],
                         current_dev_mean_gain_percent=r['current']['mean_gain_percent']))
    for r in read_json(SMOOTH / 'runs/frozen.json')['selected']:
        rows.append(dict(branch='foundation_smoothclock_20261018', name=r['name'],
                         current_metric_wins=r['published']['metric_wins'],
                         target_dev_mean_gain_percent=r['target']['mean_gain_percent'],
                         current_dev_mean_gain_percent=r['published']['mean_gain_percent']))
    rows.sort(key=lambda r: (r['current_metric_wins'] != 5, -r['target_dev_mean_gain_percent'], r['name']))
    for i, r in enumerate(rows):
        r['rank'] = i + 1
    return rows


def freeze():
    if GLOBAL.exists():
        raise SystemExit('global_frozen.json already exists')
    for name in ['calibration_continuation_20261018/frozen.json', 'lstm_member_swap_20261018/runs/frozen.json']:
        if not (P / name).exists():
            raise SystemExit('missing ' + name)
    files = {name: sha(P / name) for name in FILES}
    write_json(GLOBAL, dict(
        created_unix=time.time(), confirmation_authorized=True, files=files,
        ranked_fused_candidates=candidates(),
        empty_branches=['calibration_continuation_20261018', 'lstm_member_swap_20261018'],
        selection='Select the first ranked candidate whose six-window result passes acceptance against BOTH current default and fixed target. Pure LSTM is a separate comparison.',
        acceptance='>=4 strictly improved mean metric ratios, overall mean ratio below 1, majority (>=4) of six windows lower, every fold-metric ratio <= 1.02 + 1e-8.',
        CONF_read_before_freeze=False, no_post_confirmation_changes=True,
        limitations='Six overlapping, repeatedly exposed windows; exploratory backtest, not blind validation.'))
    g = sha(GLOBAL)
    write_json(SMOOTH / 'confirmation_release.json', dict(
        parent_authorized=True, frozen_sha256=sha(SMOOTH / 'runs/frozen.json'),
        global_frozen_path=GLOBAL.relative_to(P).as_posix(), global_frozen_sha256=g, created_unix=time.time()))
    print('GLOBAL_FROZEN', g, [(r['rank'], r['name']) for r in candidates()])


def check(pred, origins, folder, data):
    rows = []
    for o in origins:
        y = data.values[o:o + 289]
        a = metrics(y, pred[o])
        b = metrics(y, np.load(folder / f'{o}.npy', allow_pickle=False))
        rows.append([a[k] / b[k] for k in METRICS])
    r = np.array(rows)
    mean = r.mean(0)
    return dict(mean_gain_percent=float(100 * (1 - r.mean())),
                metric_gain_percent=dict(zip(METRICS, (100 * (1 - mean)).tolist())),
                metric_wins=int((mean < 1 - TOL).sum()), fold_wins=int((r.mean(1) < 1 - TOL).sum()),
                worst_single_deterioration_percent=float(max(0.0, 100 * (r.max() - 1))),
                eligible=bool(r.mean() < 1 - TOL and (mean < 1 - TOL).sum() >= 4 and (r.mean(1) < 1 - TOL).sum() > 3
                              and r.max() <= 1.02 + TOL))


def decide():
    g = read_json(GLOBAL)
    for name, h in g['files'].items():
        if sha(P / name) != h:
            raise SystemExit('changed after global freeze: ' + name)
    if (ROOT / 'decision.json').exists():
        raise SystemExit('decision already written')
    data = Data()
    results, adopted = [], None
    for c in g['ranked_fused_candidates']:
        folder = P / c['branch'] / 'runs/final' / c['name']
        pred = {o: np.load(folder / f'{o}.npy', allow_pickle=False) for o in ALL}
        current, target = check(pred, ALL, CURRENT, data), check(pred, ALL, TARGET, data)
        passed = current['eligible'] and target['eligible']
        results.append(dict(rank=c['rank'], branch=c['branch'], name=c['name'], current=current, target=target,
                            passes=passed, csv=(folder / 'candidate_official.csv').relative_to(P).as_posix()))
        if passed and adopted is None:
            adopted = results[-1]
    write_json(ROOT / 'decision.json', dict(global_frozen_sha256=sha(GLOBAL), candidates=results,
                                             adopted=None if adopted is None else adopted['name'],
                                             adopted_branch=None if adopted is None else adopted['branch'],
                                             one_percent_met=bool(adopted and adopted['target']['mean_gain_percent'] >= 1)))
    for r in results:
        print(r['rank'], r['name'], 'PASS' if r['passes'] else 'fail', 'current', round(r['current']['mean_gain_percent'], 5),
              r['current']['metric_wins'], r['current']['fold_wins'], round(r['current']['worst_single_deterioration_percent'], 4),
              'target', round(r['target']['mean_gain_percent'], 5), r['target']['metric_wins'])
    print('ADOPTED', None if adopted is None else adopted['name'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['freeze', 'decide'])
    {'freeze': freeze, 'decide': decide}[ap.parse_args().mode]()
