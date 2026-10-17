"""No model fitting here: fixed latest baseline and auditable five-metric scoring."""
from pathlib import Path
import sys, json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / 'lstm_scratch'))
from lstm_lab.core import Data, metrics, METRICS, sha, write_json
DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
ALL = sorted(DEV + CONF)
BASE = PARENT / 'accuracy_seed_next/runs/objective_blend/equal_average'

def current(origin):
    a = np.load(BASE / f'{origin}.npy', allow_pickle=False)
    assert a.shape == (289, 217) and np.isfinite(a).all() and (a >= 0).all()
    return a

def report(predictions, origins):
    d = Data(); rows = []
    for origin in origins:
        y = d.values[origin:origin+289]
        score = metrics(y, predictions[origin]); ref = metrics(y, current(origin))
        r = np.array([score[k]/ref[k] for k in METRICS])
        rows.append(dict(origin=origin, metrics=score, reference=ref, ratios=r.tolist(),
                         gain_percent=float(100*(1-r.mean()))))
    ratios = np.array([row['ratios'] for row in rows]); mean = ratios.mean(0)
    result = dict(folds=rows, mean_gain_percent=float(100*(1-ratios.mean())),
                  metric_gain_percent=dict(zip(METRICS, (100*(1-mean)).tolist())),
                  metric_wins=int((mean < 1-1e-8).sum()),
                  fold_wins=int((ratios.mean(1) < 1-1e-8).sum()),
                  worst_single_deterioration_percent=float(max(0, 100*(ratios.max()-1))))
    result['eligible'] = bool(result['mean_gain_percent'] > 1e-6 and result['fold_wins'] > len(origins)/2
                              and result['worst_single_deterioration_percent'] <= 2 and result['metric_wins'] >= 4)
    result['preferred'] = result['eligible'] and result['metric_wins'] == 5
    return result

if __name__ == '__main__':
    d = Data()
    assert d.fingerprint['train_sha256'] == '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
    assert d.fingerprint['test_sha256'] == '2a8405bf16489c24125c07783b900d1f961178b5839f5d1d49fc32fe1f97a198'
    write_json(ROOT/'baseline_manifest.json', dict(data=d.fingerprint,
        baseline='accuracy_seed_next/runs/objective_blend/equal_average',
        predictions={str(o): dict(sha256=sha(BASE/f'{o}.npy'), shape=list(current(o).shape)) for o in ALL+[1728]},
        sanity=report({o:current(o) for o in ALL}, ALL)))
    print('Baseline verified; self-comparison gains = 0.')
