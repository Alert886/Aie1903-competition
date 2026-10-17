"""Independent arithmetic/selection/format audit after the child experiment freezes.

Does not import the fitting implementation or its metrics and never selects a new
candidate from confirmation data.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
RUN = P / 'fusion_refine_20261018'
M = ['MAE', 'RMSE', 'MAPE', 'M3', 'M6']
ORIGINS = [576, 720, 864, 1008, 1152, 1439]
DEV = [720, 864, 1008]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def metric(y, a):
    e = np.abs(a-y)
    return np.array([e.mean(), np.sqrt(np.mean((a-y)**2)), 100*np.mean(e/y),
                     100*np.mean((e/y)[y >= 300000]),
                     100*np.mean((e/y)[y >= 1000000])])


def main():
    frozen = read(RUN/'runs/frozen.json')
    confirmation = read(RUN/'runs/confirmation.json')
    protocol = read(RUN/'protocol.json')
    assert confirmation['frozen_sha256'] == sha(RUN/'runs/frozen.json')
    assert frozen['protocol_sha256'] == sha(RUN/'protocol.json')
    assert frozen['development_sha256'] == sha(RUN/'runs/development.json')
    for field in ['source_sha256', 'development_input_sha256']:
        for name, expected in protocol[field].items():
            assert sha(P/name) == expected, name
    for name, expected in read(RUN/'runs/confirmation_binding.json')['input_sha256'].items():
        assert sha(P/name) == expected, name
    assert [r['name'] for r in frozen['selected']] == [r['name'] for r in confirmation['candidates']]
    dev = read(RUN/'runs/development.json')
    assert len(dev['candidates']) == 18 and len(dev['controls']) == 6
    eligible = [r for r in dev['candidates'] if r['eligible_for_freeze']]
    key = lambda r: (-round(r['target']['mean_gain_percent'], 7),
                     sum(x*x for x in r['coefficients']), r['name'])
    five = sorted([r for r in eligible if r['target']['preferred']], key=key)
    expected = five[:1]
    for row in sorted(eligible, key=key):
        duplicate = any(all(np.allclose(np.load(P/row['predictions'][str(o)]['path']),
                                        np.load(P/r['predictions'][str(o)]['path']),
                                        rtol=1e-10, atol=1e-6) for o in DEV) for r in expected)
        if not duplicate:
            expected.append(row)
        if len(expected) == 2:
            break
    assert [r['name'] for r in expected] == [r['name'] for r in frozen['selected']]
    data = P/'lstm_scratch/data'
    if not (data/'cell_217_train.csv').exists():
        data = P/'forecast/data'
    assert sha(data/'cell_217_train.csv') == '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
    train = pd.read_csv(data/'cell_217_train.csv')
    template = pd.read_csv(data/'cell_217_test.csv')
    y = train.iloc[:, 1:].to_numpy(dtype=np.float64)
    results = []
    for row in confirmation['candidates']:
        coef = row['recipe']['coefficients']; structure = row['recipe']['structure']
        assert all(0 <= w <= .6 for w in coef[:-1]) and abs(coef[-1]) <= .01
        ratio = []; published_ratio = []; reconstruction_errors = []
        for o in ORIGINS+[1728]:
            b = np.load(P/protocol['target_baseline']/f'{o}.npy', allow_pickle=False)
            f = P/'foundation_toto_20261018/runs_v2/forecasts/raw_joint_c576'/f'{o}.npy'
            meta = read(f.with_suffix('.json')); native = np.load(f, allow_pickle=False)
            assert sha(f) == meta['sha256']
            lo, q, hi = [native[:, meta['quantiles'].index(v), :].T for v in [.1, .5, .9]]
            width = np.maximum(hi-lo, 0)
            if structure == 'uniform':
                w = coef[0]
            else:
                if structure == 'precision':
                    r = (2*q+1)/(2*q+width+1)
                elif structure == 'signal':
                    r = np.abs(q-b)/(np.abs(q-b)+width/2+1)
                else:
                    raise ValueError(structure)
                w = coef[0]*r+coef[1]*(1-r)
            reconstructed = (1+coef[-1])*b+w*(q-b)*b/(b+1e6)
            file = P/row['predictions'][str(o)]['path']
            a = np.load(file, allow_pickle=False)
            assert sha(file) == row['predictions'][str(o)]['sha256']
            assert a.shape == (289,217) and np.isfinite(a).all() and (a >= 0).all()
            error = float(np.max(np.abs(reconstructed-a))); reconstruction_errors.append(error)
            assert np.allclose(reconstructed, a, rtol=1e-13, atol=1e-7)
            if o != 1728:
                truth = y[o:o+289]; score = metric(truth,a)
                reference = metric(truth,b)
                published = np.load(P/protocol['published_reference']/f'{o}.npy', allow_pickle=False)
                ratio.append(score/reference); published_ratio.append(score/metric(truth,published))
                recorded = next(z for z in row['target']['all']['folds'] if z['origin'] == o)
                assert np.allclose(score,[recorded['metrics'][m] for m in M],rtol=1e-12,atol=1e-10)
            else:
                csv = pd.read_csv(P/row['official_csv']['path'])
                assert csv.shape == (289,218) and list(csv.columns) == list(template.columns)
                assert csv['timestamp'].equals(template['timestamp'])
                assert np.allclose(csv.iloc[:,1:].to_numpy(),a,rtol=1e-14,atol=1e-7)
                assert sha(P/row['official_csv']['path']) == row['official_csv']['sha256']
        ratios = np.asarray(ratio); pr = np.asarray(published_ratio)
        gain = float(100*(1-ratios.mean())); pgain = float(100*(1-pr.mean()))
        assert abs(gain-row['target']['all']['mean_gain_percent']) < 1e-10
        assert abs(pgain-row['published']['all']['mean_gain_percent']) < 1e-10
        results.append(dict(name=row['name'], mean_gain_percent=gain,
            metric_gain_percent=dict(zip(M,(100*(1-ratios.mean(0))).tolist())),
            fold_wins=int((ratios.mean(1) < 1-1e-8).sum()),
            metric_wins=int((ratios.mean(0) < 1-1e-8).sum()),
            max_single_retreat_percent=float(max(0,100*(ratios.max()-1))),
            published_gain_percent=pgain,
            published_metric_gains=dict(zip(M,(100*(1-pr.mean(0))).tolist())),
            maximum_reconstruction_absolute_difference=max(reconstruction_errors),
            official_csv_verified=True, prediction_hashes_verified=True))
    result = dict(passed=True, candidates=results, dev_selection_reconstructed=True,
                  no_new_candidate_selected=True, independent_metric_implementation=True,
                  exploratory_not_blind=True, audit_code_sha256=sha(__file__))
    (ROOT/'fusion_independent_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()
