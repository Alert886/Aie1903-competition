"""Select bounded LoRA innovations against the officially scored V2 strategy."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import HORIZON, NAMES, sha, write
from r70_gpu_study import DEV, FINAL, HOLDOUT, evaluate
from r70_joint_guards_gpu import directions
from r70_peak_safe_gpu import optimization


LEVELS = np.array([.01, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5,
                   .55, .6, .65, .7, .75, .8, .85, .9, .95, .99])
MASS = np.diff(np.r_[0., (LEVELS[:-1]+LEVELS[1:])/2., 1.])[:, None, None]
PROFILES = {
    'strict': (np.zeros(5), np.array([.0005, .0003, .001, .001, .001])),
    'balanced': (np.array([.0005, .0002, 0., .001, .001]), np.array([.0015, .001, .003, .003, .002])),
    'mean': (np.array([.001, .0005, 0., .003, .002]), np.array([.002, .0015, .005, .005, .004])),
}


def action(q, kind):
    if kind == 'median':
        return q[10]
    if kind == 'mean':
        return np.sum(MASS*q, axis=0)
    threshold = {'mape': 1., 'mask1': 1e4, 'mask2': 1e5}[kind]
    weights = MASS * (q >= threshold) / np.maximum(q, 1.)
    total = weights.sum(0)
    index = (weights.cumsum(0) < total[None]/2.).sum(0).clip(0, len(q)-1)
    selected = np.take_along_axis(q, index[None], axis=0)[0]
    return np.where(total > 0., selected, q[10])


def options(root, origin, base, source_steps):
    result, provenance = {}, {}
    limit = base * (.15 + .70/(1.+(base/12000.)**2))
    limit = np.where(base >= 1e6, .02*base, limit)
    for method in ('raw', 'log'):
        folder = root/str(origin)/method
        meta = json.loads((folder/'complete.json').read_text())
        assert meta['origin'] == origin and meta['max_label'] < origin and meta['future_mutation_equal']
        assert 'RTX 5090' in meta['gpu']
        for name, expected in meta['sha256'].items():
            assert sha(folder/name) == expected
        frozen = np.load(folder/'frozen.npy', allow_pickle=False)
        assert frozen.shape == (21, HORIZON, base.shape[1])
        provenance[method] = meta
        for step in source_steps:
            fitted = np.load(folder/f'quantiles_{step}.npy', allow_pickle=False)
            assert fitted.shape == frozen.shape and np.isfinite(fitted).all()
            for kind in ('median', 'mean', 'mape', 'mask1', 'mask2'):
                delta = action(fitted, kind) - action(frozen, kind)
                result[f'{method}_{step}_{kind}'] = np.maximum(base + np.clip(delta, -limit, limit), 1.)
    return result, provenance


def accepted(score):
    gains = score['gains_pct']
    return bool(score['mean_gain_pct'] >= .5 and min(gains[k] for k in NAMES[:2]) >= -.20
                and min(gains[k] for k in NAMES[3:]) >= -.50)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'reference', 'training', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--stage', choices=('develop', 'retrospective', 'formal'), required=True)
    parser.add_argument('--checkpoints', nargs='+', type=int, default=[80, 240])
    args = parser.parse_args()
    frame = pd.read_csv(args.data/'grid_train.csv')
    truth = frame.iloc[:, 1:].to_numpy(float)
    manifest = json.loads((args.reference/'manifest.json').read_text())

    def baseline(o):
        path = args.reference/f'prediction_{o}.npy'
        assert sha(path) == manifest[str(o)]['prediction_sha256']
        p = np.load(path, allow_pickle=False)
        assert p.shape == (HORIZON, 273) and np.isfinite(p).all()
        return p

    if args.stage == 'develop':
        args.output.mkdir(parents=True)
        write(args.output/'plan.json', dict(dev=DEV, retrospective=HOLDOUT, checkpoints=args.checkpoints,
              profiles={k:(a.tolist(), b.tolist()) for k,(a,b) in PROFILES.items()},
              source_sha256=sha(Path(__file__)), training_plan_sha256=sha(args.training/'plan.json'),
              reference_manifest_sha256=sha(args.reference/'manifest.json'),
              retrospective_previously_explored=True))
        data, matrices, all_options, audits = {}, {}, {}, {}
        for o in DEV:
            p = baseline(o)
            all_options[o], audits[o] = options(args.training, o, p, args.checkpoints)
            matrices[o] = directions(p, p, all_options[o])
            data[o] = (truth[o:o+HORIZON].ravel(), p.ravel(), matrices[o])
        all_y = np.concatenate([data[o][0] for o in DEV])
        all_base = np.concatenate([data[o][1] for o in DEV])
        rows = []
        for name, (pooled, window) in PROFILES.items():
            weights, solver = optimization(list(data.values()), pooled, window)
            predictions = {o:np.maximum(data[o][1]+matrices[o]@weights,1.) for o in DEV}
            score = evaluate(all_y, np.concatenate(list(predictions.values())), all_base)
            per_window = [evaluate(data[o][0], predictions[o], data[o][1]) for o in DEV]
            eligible = bool(accepted(score) and solver['minimum_constraint'] >= -1e-8
                            and all(r['mean_gain_pct'] > 0. for r in per_window))
            rows.append(dict(profile=name, weights=weights.tolist(), score=score, per_window=per_window,
                             eligible=eligible, worst_window=min(r['mean_gain_pct'] for r in per_window),
                             solver=solver))
        for name in all_options[DEV[0]]:
            for strength in (.25, .5, 1.):
                predictions = {o: data[o][1] + strength*(all_options[o][name].ravel()-data[o][1]) for o in DEV}
                score = evaluate(all_y,np.concatenate(list(predictions.values())),all_base)
                per_window=[evaluate(data[o][0],predictions[o],data[o][1]) for o in DEV]
                rows.append(dict(option=name,strength=strength,score=score,per_window=per_window,
                     eligible=bool(accepted(score) and all(r['mean_gain_pct']>0 for r in per_window)),
                     worst_window=min(r['mean_gain_pct'] for r in per_window)))
        selected = max((row for row in rows if row['eligible']), key=lambda r:r['worst_window'], default=None)
        write(args.output/'frozen_selection.json', dict(selected=selected, dev=rows,
              options=tuple(all_options[DEV[0]]),training_audit=audits))
        print('selected', None if selected is None else selected.get('profile',selected.get('option')))
        return

    freeze = json.loads((args.output/'frozen_selection.json').read_text())
    chosen = freeze['selected']
    assert chosen is not None
    o = HOLDOUT if args.stage == 'retrospective' else FINAL
    p = baseline(o)
    proposed, audit = options(args.training, o, p, args.checkpoints)
    assert tuple(proposed) == tuple(freeze['options'])
    if 'weights' in chosen:
        forecast = np.maximum(p+(directions(p,p,proposed)@np.array(chosen['weights'])).reshape(p.shape),1.)
    else:
        forecast = np.maximum(p+chosen['strength']*(proposed[chosen['option']]-p),1.)
    np.save(args.output/f'prediction_{o}.npy',forecast)
    if o == HOLDOUT:
        score = evaluate(truth[o:o+HORIZON],forecast,p)
        write(args.output/'retrospective.json',dict(eligible=accepted(score),score=score,training_audit=audit))
        print(score)
    else:
        assert json.loads((args.output/'retrospective.json').read_text())['eligible']
        template = pd.read_csv(args.data/'grid_test.csv')
        template[template.columns[1:]] = forecast
        csv = args.output/'grid273_CHRONOS_LORA_V3.csv'
        template.to_csv(csv,index=False,float_format='%.10f')
        check = pd.read_csv(csv)
        assert check.shape == (289,274) and check.columns.equals(template.columns)
        assert check.timestamp.equals(template.timestamp)
        np.testing.assert_allclose(check.iloc[:,1:],forecast,rtol=1e-14,atol=1e-8)
        write(args.output/'export.json',dict(csv_sha256=sha(csv),training_audit=audit))


if __name__ == '__main__':
    main()
