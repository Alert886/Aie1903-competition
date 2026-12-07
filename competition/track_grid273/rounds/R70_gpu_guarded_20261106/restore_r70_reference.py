"""Regenerate the R70 reference with the archived worker and verify its identity."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import round66_grid273_evaluate as evaluation
import round66_grid273_gpu_worker as worker
from experiment import sha, write


def prepare(root, data, plan):
    root.mkdir(exist_ok=True)
    table = pd.read_csv(data / 'grid_train.csv')
    for row in plan['forward_prefixes']:
        text = table.iloc[:row['origin']].to_csv(index=False, lineterminator='\r\n').encode('utf-8')
        assert hashlib.sha256(text).hexdigest() == row['sha256']
        (root / f"prefix_{row['origin']}.csv").write_bytes(text)
    # The archived worker reads the weekday file even when no weekday tasks are run.
    from round66_grid273_prepare import prepare_sunday_holdout
    _, _, weekday = prepare_sunday_holdout(table)
    payload = weekday.to_csv(index=False, lineterminator='\r\n').encode('utf-8')
    assert hashlib.sha256(payload).hexdigest() == plan['sunday_holdout']['weekday_inference_sha256']
    (root / 'weekday_inference_input.csv').write_bytes(payload)
    write(root / 'plan.json', plan)
    return table.iloc[:, 1:].to_numpy(float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('data', 'input', 'models', 'output'):
        parser.add_argument(f'--{arg}', type=Path, required=True)
    parser.add_argument('--family', choices=('chronos', 'timesfm', 'toto1b', 'assemble'), required=True)
    args = parser.parse_args()
    plan = json.loads((args.input / 'r70_plan.json').read_bytes())
    worker.ROOT = args.output
    worker.WK_ORIGINS = ()
    truth = prepare(args.output, args.data, plan)
    if args.family == 'chronos':
        worker.run_standard_family('chronos', str(args.models / 'chronos2'))
        return
    if args.family == 'timesfm':
        worker.run_standard_family('timesfm', str(args.models / 'timesfm3'))
        return
    if args.family == 'toto1b':
        worker.run_toto_family('toto1b', str(args.models / 'toto1b'))
        return

    evaluation.G66 = args.output
    historical = {}
    for row in plan['forward_prefixes']:
        origin = row['origin']
        for family, transform in (('chronos', 'raw'), ('timesfm', 'raw'),
                                  ('timesfm', 'log'), ('timesfm', 'asinh'),
                                  ('toto1b', 'raw_joint'), ('toto1b', 'asinh_joint'),
                                  ('toto1b', 'log_joint')):
            folder = args.output / f'foundation/fwd/{family}/{transform}/{origin}'
            meta = json.loads((folder / 'complete.json').read_bytes())
            assert (meta['tag'], meta['family'], meta['transform'], meta['origin'],
                    meta['max_observation'], meta['input_sha256']) == (
                        'fwd', family, transform, origin, origin - 1, row['sha256'])
            assert np.array_equal(np.asarray(meta['levels']), np.arange(1, 10) / 10)
        pred = evaluation.build_branches('fwd', truth[:origin], origin)['grand_pareto_5m']
        folder = args.output / 'predictions' / str(origin)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / 'grand_pareto_5m.npy', pred)
        historical[origin] = pred
        print('assembled', origin, flush=True)
    published = json.loads((args.input / 'r70_evaluation.json').read_bytes())
    official_csv = args.input / 'r70.csv'
    official = pd.read_csv(official_csv).iloc[:, 1:].to_numpy(float)
    assert sha(official_csv) == published['exports'][0]['sha256']
    formal = historical[1728]
    audit = dict(formal_mae_difference=float(abs(official - formal).mean()),
                 formal_max_difference=float(abs(official - formal).max()),
                 formal_matches=bool(np.allclose(formal, official, rtol=1e-7, atol=1e-5)))
    for key, origins in (('outer_3_windows', evaluation.FWD_OUTER),
                         ('all_5_windows', evaluation.FWD_ORIGINS[:-1])):
        values = evaluation.grid_metrics(np.concatenate([truth[o:o + 289] for o in origins]),
                                         np.concatenate([historical[o] for o in origins]))
        row = next(r for r in published['forward_summary'][key] if r['model'] == 'grand_pareto_5m')
        expected = np.array([row['metrics'][metric] for metric in evaluation.GRID_METRICS])
        audit[key] = dict(reconstructed=values.tolist(), original=expected.tolist(),
                          relative_difference_pct=(100. * (values / expected - 1.)).tolist(),
                          matches=bool(np.allclose(values, expected, rtol=1e-7, atol=1e-6)))
    write(args.output / 'identity.json', audit)
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
