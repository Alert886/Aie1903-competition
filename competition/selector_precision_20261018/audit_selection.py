"""Recheck one old DEV-selected gate with a consistent floating-point tolerance.

No optimization and no new gate thresholds. Register/freeze precedes evaluation.
This is explicitly a follow-up on repeatedly exposed historical data.
"""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / 'foundation_gate_20261018'))
import gate as old
c = old.c
RATIO_TOL = 1e-8
PUBLISHED = PROJECT / 'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def eligibility(r):
    return (r['mean_gain_percent'] > 1e-6 and r['metric_wins'] >= 4
            and r['fold_wins'] > len(r['folds']) / 2
            and r['worst_single_deterioration_percent'] <= 2 + 100 * RATIO_TOL)


def register():
    assert not (ROOT / 'protocol.json').exists()
    old.guard()
    source = old.ROOT / 'runs/development.json'
    rows = read(source)['candidates']
    eligible = [r for r in rows if r['valid'] and eligibility(r['report'])]
    key = lambda r: (-round(r['report']['mean_gain_percent'], 7),
                     sum(r['coefficients'][:-1]), r['name'])
    five = [r for r in eligible if r['report']['metric_wins'] == 5]
    chosen = sorted(five or eligible, key=key)[0]
    protocol = dict(
        created_unix=time.time(), source_sha256=c.sha(__file__), ratio_tolerance=RATIO_TOL,
        original_development_sha256=c.sha(source),
        original_protocol_sha256=c.sha(old.ROOT / 'protocol.json'),
        motivation='Old optimizer accepted ratio constraint slack of -1e-7, while the retention selector used an exact <=1.02 comparison. An excess of about2.4e-11 in ratio incorrectly rejected an existing four-metric DEV candidate. Apply one consistent1e-8 ratio tolerance without retraining or introducing new thresholds.',
        selection='From the original30 fixed DEV fits, prefer5 actual improving metrics; otherwise >=4, majority folds, positive mean gain, original2% single-metric bound plus declared numerical tolerance. Rank by original DEV mean, then smaller expert mass, then name. Freeze exactly1 before CONF. Never choose another row after CONF.',
        numerical_tolerance_is_not_a_material_risk_relaxation=True,
        compared_to_original_target_baseline=str(c.BASE.relative_to(PROJECT)),
        published_reference=str(PUBLISHED.relative_to(PROJECT)),
        development=c.DEV, confirmation=c.CONF, final_origin=1728,
        post_confirmation_exploration=True, independent_blind_validation=False,
        new_thresholds=0, refits=0, candidate_count=1,
        historical_data_repeatedly_exposed=True,
    )
    c.write_json(ROOT / 'protocol.json', protocol)
    c.write_json(ROOT / 'frozen.json', dict(
        created_unix=time.time(), protocol_sha256=c.sha(ROOT / 'protocol.json'),
        selected=chosen, eligible_names=[r['name'] for r in sorted(eligible, key=key)],
        confirmation_not_read_this_round=True))
    print('FROZEN', chosen['name'], chosen['report']['mean_gain_percent'], flush=True)


def relative_to_published(pred):
    d = c.Data()
    ratios = []
    for o in c.ALL:
        y = d.values[o:o+289]
        pscore = c.metrics(y, pred[o])
        bscore = c.metrics(y, np.load(PUBLISHED / f'{o}.npy', allow_pickle=False))
        ratios.append([pscore[m] / bscore[m] for m in c.METRICS])
    a = np.asarray(ratios)
    return dict(mean_gain_percent=float(100 * (1-a.mean())),
                metric_gain_percent=dict(zip(c.METRICS, (100*(1-a.mean(0))).tolist())),
                fold_gains_percent=(100*(1-a.mean(1))).tolist(), origins=c.ALL)


def evaluate():
    assert not (ROOT / 'evaluation.json').exists()
    p = read(ROOT / 'protocol.json'); f = read(ROOT / 'frozen.json')
    assert p['source_sha256'] == c.sha(__file__)
    assert f['protocol_sha256'] == c.sha(ROOT / 'protocol.json')
    assert p['original_development_sha256'] == c.sha(old.ROOT / 'runs/development.json')
    old.guard()
    r = f['selected']; coef = np.asarray(r['coefficients'])
    # Build and canonically check DEV before accessing any new CONF predictions.
    pred = {o: old.predict_coefficients(r['gate'], coef, o) for o in c.DEV}
    dev = c.report(pred, c.DEV)
    assert np.allclose([v['ratios'] for v in dev['folds']],
                       [v['ratios'] for v in r['report']['folds']], rtol=1e-12, atol=1e-12)
    c.write_json(ROOT / 'evaluation_input_binding.json', dict(
        frozen_sha256=c.sha(ROOT / 'frozen.json'), created_unix=time.time(),
        inputs=old.inputs(c.ALL+[1728])))
    pred.update({o: old.predict_coefficients(r['gate'], coef, o) for o in c.CONF+[1728]})
    out = ROOT / 'predictions'; out.mkdir()
    for o, a in pred.items():
        np.save(out / f'{o}.npy', a)
        assert np.array_equal(a, np.load(out / f'{o}.npy', allow_pickle=False))
    all_result = c.report(pred, c.ALL)
    published_result = relative_to_published(pred)
    report = dict(candidate=r['name'], development=dev,
                  confirmation=c.report(pred, c.CONF), all=all_result,
                  relative_to_published=published_result,
                  retention_with_numerical_tolerance=eligibility(all_result),
                  target_one_percent_reached=bool(eligibility(all_result) and all_result['mean_gain_percent'] >= 1),
                  improves_published=published_result['mean_gain_percent'] > 1e-6,
                  refit_performed=False, further_candidate_selection=False,
                  historical_exploratory=True,
                  predictions={str(o): c.sha(out/f'{o}.npy') for o in c.ALL+[1728]})
    c.write_json(ROOT / 'evaluation.json', report)
    print(json.dumps({k:report[k] for k in ['candidate','all','relative_to_published',
        'retention_with_numerical_tolerance','target_one_percent_reached']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('mode', choices=['register', 'evaluate'])
    globals()[parser.parse_args().mode]()
