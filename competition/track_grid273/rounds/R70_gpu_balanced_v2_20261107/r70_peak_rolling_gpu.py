"""Compare damped fixed fusion with coefficients recalculated from earlier windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiment import HORIZON, NAMES, sha, write
from r70_gpu_calibration import fit as fit_incumbent_peak
from r70_gpu_study import DEV, FINAL, HOLDOUT, corrections, evaluate, inputs, train_origin
from r70_guarded_recombination import load_branches, proposal
from r70_joint_guards_gpu import INCUMBENT_SHA, ORIGINS, directions
from r70_metric_experts_gpu import design
from r70_peak_safe_gpu import PEAK_LIMIT, WINDOWS, make_options, optimization, qualifies


DAMPING = .8
ROLLING_POOLED = np.array([0., 0., 0., -.002, -.0005])
ROLLING_WINDOW = np.array([.0006, .0004, .001, .001, .0015])


def apply(old, matrix, weights):
    return np.maximum(old + (matrix @ weights).reshape(old.shape), 1.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'r70-csv', 'r70-predictions', 'r70-evaluation', 'experts', 'calibration',
                 'guarded', 'foundation', 'reference-run', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or 'RTX 5090' not in torch.cuda.get_device_name(0):
        parser.exit(2, 'This study requires the provided RTX 5090.\n')
    args.expanded = args.temporal = True
    device = torch.device('cuda:0')
    truth, template, parent, anchors, hashes = inputs(args)
    for o in ORIGINS[:2]:
        path = args.r70_predictions / str(o) / 'grand_pareto_5m.npy'
        anchors[o] = np.load(path, allow_pickle=False)
        assert anchors[o].shape == anchors[FINAL].shape
        hashes[o] = sha(path)
    assert sha(args.guarded / 'grid273_R70_GPU_GUARDED.csv') == INCUMBENT_SHA
    recipe = json.loads((args.guarded / 'frozen_selection.json').read_text())['chosen']['recipe']
    assert recipe == ['zip', 10000., 2000000., 1.]
    selected = args.reference_run / 'frozen_selection.json'
    reference = json.loads(selected.read_text())
    assert reference['chosen']['profile'] == 'mask_margin'
    fixed = DAMPING * np.array(reference['chosen']['weights'])
    names = tuple(reference['options'])
    args.output.mkdir(parents=True)
    write(args.output / 'plan.json', dict(damping=DAMPING, windows=WINDOWS, retrospective=HOLDOUT,
          peak_limit=PEAK_LIMIT, fixed_weights_source_sha256=sha(selected), r70_sha256=hashes,
          source_sha256=sha(Path(__file__)), mean_min_pct=.5, max_abs_loss_pct=.20, max_mask_loss_pct=.40,
          retrospective_previously_explored=True))

    designs = {o: design(truth, parent, anchors[o], o, args.foundation)[0] for o in (*ORIGINS[:2], *DEV)}
    old = {o: proposal(anchors[o], *load_branches(args, o, anchors[o]), recipe) for o in DEV}
    early = 625
    prob, low, high = train_origin(truth, parent, early, args.output / 'early_incumbent', device, ('zip',))['zip']
    delta, _ = corrections(anchors[early], prob, low, high)
    peak = fit_incumbent_peak(truth, anchors, early, 'all_flow', args.output, device)
    old[early] = proposal(anchors[early], {'zip': delta}, peak - anchors[early], recipe)
    cache, rows, scores = {}, {}, {}
    widths = {**WINDOWS, HOLDOUT: HORIZON}

    def make_matrix(o):
        options, foundation = make_options(truth, anchors, designs, o, old[o], args, device, cache, parent)
        assert tuple(options) == names
        matrix = directions(anchors[o], old[o], options)
        write(args.output / f'{o}_foundation.json', foundation)
        return matrix

    def data_row(o, matrix):
        n = widths[o]
        return truth[o:o+n].ravel(), old[o][:n].ravel(), matrix[:n*anchors[o].shape[1]]

    def calculate_weights(o):
        prior = list(rows)[-2:]
        assert prior and max(i+widths[i] for i in prior) <= o
        weights, solver = optimization([rows[i] for i in prior], ROLLING_POOLED, ROLLING_WINDOW)
        valid = solver['minimum_constraint'] >= -1e-8
        return DAMPING * weights if valid else fixed, dict(prior=prior, solver=solver, fallback=not valid)

    for o in WINDOWS:
        matrix = make_matrix(o)
        if o in DEV:
            rolling, audit = calculate_weights(o)
            y, base, x = data_row(o, matrix)
            scores[o] = dict(fixed=evaluate(y, apply(base, x, fixed), base),
                             rolling=evaluate(y, apply(base, x, rolling), base), rolling_audit=audit)
        rows[o] = data_row(o, matrix)
    write(args.output / 'walk_forward_development.json', scores)
    # Select the strategy from chronological development scores before evaluating the retrospective window.
    rolling_ok = all(qualifies(row['rolling'], True) for row in scores.values())
    rolling_mean = np.mean([row['rolling']['mean_gain_pct'] for row in scores.values()])
    fixed_mean = np.mean([row['fixed']['mean_gain_pct'] for row in scores.values()])
    chosen = 'rolling' if rolling_ok and rolling_mean > fixed_mean else 'fixed'
    write(args.output / 'frozen_selection.json', dict(chosen=chosen, development=scores,
          average_window_gain_pct={'fixed': float(fixed_mean), 'rolling': float(rolling_mean)},
          fixed_weights=fixed.tolist(), options=names))

    for o in (HOLDOUT, FINAL):
        designs[o] = design(truth, parent, anchors[o], o, args.foundation)[0]
        old[o] = np.load(args.guarded / str(o) / 'prediction.npy', allow_pickle=False)
        rolling, audit = calculate_weights(o)
        matrix = make_matrix(o)
        weights = rolling if chosen == 'rolling' else fixed
        forecast = apply(old[o], matrix, weights)
        high = anchors[o] >= PEAK_LIMIT
        assert np.array_equal(forecast[high], old[o][high]) and np.isfinite(forecast).all()
        np.save(args.output / f'prediction_{o}.npy', forecast)
        write(args.output / f'{o}_fusion.json', dict(chosen=chosen, weights=weights.tolist(), rolling_audit=audit,
              high_unchanged=int(high.sum()), changed=int(np.count_nonzero(forecast != old[o]))))
        if o == HOLDOUT:
            y = truth[o:o+HORIZON]
            both = dict(fixed=evaluate(y, apply(old[o], matrix, fixed), old[o]),
                        rolling=evaluate(y, apply(old[o], matrix, rolling), old[o]))
            score = both[chosen]
            eligible = qualifies(score, True)
            write(args.output / 'retrospective.json', dict(chosen=chosen, eligible=eligible, score=score,
                  audit_both=both, versus_r70=evaluate(y, forecast, anchors[o])))
            if not eligible:
                return
            rows[o] = data_row(o, matrix)
        else:
            template[template.columns[1:]] = forecast
            path = args.output / 'grid273_R70_GPU_BALANCED_V2.csv'
            template.to_csv(path, index=False, float_format='%.10f')
            check = pd.read_csv(path)
            assert check.shape == (289, 274) and check.columns.equals(template.columns)
            assert check.timestamp.equals(template.timestamp)
            np.testing.assert_allclose(check.iloc[:, 1:], forecast, rtol=1e-14, atol=1e-8)
            write(args.output / 'export.json', dict(csv_sha256=sha(path), bytes=path.stat().st_size))


if __name__ == '__main__':
    main()
