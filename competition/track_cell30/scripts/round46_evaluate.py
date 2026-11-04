"""Score fixed R46 recipes only after all four fold models have been frozen."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round44_export import apply_adapter
from round45_fusion import fuse
from round46_holdout import FOLDS, SEEDS

OUT = ROOT.parent / 'round46_cell30_sunday_block_holdout_20261104'


def candidates(base, equal, weekend, experts, dates):
    anchor = apply_adapter(base, equal[:3].mean(0), weekend[:3].mean(0), dates)
    r45, diagnostic = fuse(base, anchor, weekend - equal, experts, dates)
    r46 = base + .5 * (anchor - base) + 1.25 * (r45 - anchor)
    assert np.isfinite(r46).all() and (r46 >= 0).all()
    assert np.max(abs(r46 - base) / np.maximum(base, 1e-12)) <= .05000001
    return dict(backbone=base, R44_method=anchor, R45_method=r45, R46_consensus_retraction=r46)


def main():
    assert not (OUT / 'evaluation.json').exists(), 'Do not overwrite scored experiment.'
    plan = read(OUT / 'plan.json'); complete = read(OUT / 'gpu/complete.json')
    assert len(complete['records']) == 20
    assert {(r['fold'], r['seed']) for r in complete['records']} == {(f, s) for f in range(4) for s in SEEDS}
    for r in complete['records']:
        assert r['initialized_from_random'] and r['heldout_excluded_from_all_targets_and_inputs']
        assert r['heldout_mutation_features_and_prediction_equal']
        assert r['input_sha256'] == plan['folds'][r['fold']]['sanitized_sha256']
    r41 = ROOT.parent / 'round41_cell30_sunday_holdout_20261103/frozen'
    cached = {}
    for name, digest in plan['backbone_prediction_hashes'].items():
        path = r41 / name / 'prediction_1440.npy'
        assert sha(path) == digest
        cached[name] = np.load(path)
    experts = np.stack([cached[n] for n in plan['expert_names']], -1)
    dates = pd.date_range('2024-12-01', periods=289, freq='5min')
    # Heldout truth first enters here, after all training and inference have completed.
    labels = pd.read_csv(OUT / 'sunday_labels_LOCAL_ONLY.csv')
    y = labels.iloc[:, 1:].to_numpy(float)
    np.testing.assert_array_equal(pd.to_datetime(labels.iloc[:, 0]).to_numpy(), dates[:288].to_numpy())
    rows, block_rows, segments, comparisons = [], [], [], []
    all_predictions = {}
    for backbone in plan['backbones']:
        b = cached[backbone]; assembled = {n: np.empty_like(y) for n in plan['methods']}
        for fold, (lo, hi) in enumerate(FOLDS):
            eq = np.stack([np.load(OUT / f'gpu/runs/fold{fold}/s{s}/equal/prediction.npy') for s in SEEDS])
            we = np.stack([np.load(OUT / f'gpu/runs/fold{fold}/s{s}/weekend/prediction.npy') for s in SEEDS])
            pool = candidates(b, eq, we, experts, dates)
            dest = OUT / 'predictions' / backbone / f'fold{fold}'; dest.mkdir(parents=True, exist_ok=True)
            sl = slice(lo - 2, hi - 2)
            for name, p in pool.items():
                np.save(dest / f'{name}.npy', p)
                assembled[name][sl] = p[sl]
                block_rows.append(dict(backbone=backbone, fold=fold, model=name, start=str(dates[lo-2]),
                                       **dict(zip(METRICS, metrics(y[sl], p[sl])))))
        for name, p in assembled.items():
            rows.append(dict(backbone=backbone, model=name, **dict(zip(METRICS, metrics(y, p)))))
            all_predictions[backbone, name] = p
            frame = pd.DataFrame(p, columns=labels.columns[1:]); frame.insert(0, labels.columns[0], labels.iloc[:, 0])
            frame.to_csv(OUT / 'predictions' / backbone / f'{name}_288rows_DIAGNOSTIC_NOT_SUBMISSION.csv', index=False)
            for label, lower, upper in [('below300k', 0, 3e5), ('300k_to_1m', 3e5, 1e6), ('above1m', 1e6, np.inf)]:
                mask = (y >= lower) & (y < upper); error = p[mask] - y[mask]
                segments.append(dict(backbone=backbone, model=name, true_flow_band=label, count=int(mask.sum()),
                    MAE=float(abs(error).mean()), RMSE=float(np.sqrt(np.mean(error**2))), bias=float(error.mean()),
                    contribution_to_overall_MAE=float(abs(error).sum()/y.size),
                    contribution_to_overall_MSE=float((error**2).sum()/y.size)))
        for name in plan['methods'][2:]:
            diff = metrics(y, assembled[name]) - metrics(y, assembled['R44_method'])
            block_diffs = np.stack([metrics(y[f*72:(f+1)*72], assembled[name][f*72:(f+1)*72]) -
                metrics(y[f*72:(f+1)*72], assembled['R44_method'][f*72:(f+1)*72]) for f in range(4)])
            comparisons.append(dict(backbone=backbone, candidate=name, reference='R44_method',
                deltas=dict(zip(METRICS, diff)), improved_metrics=int((diff < 0).sum()),
                improved_metrics_by_block=(block_diffs < 0).sum(1).tolist(),
                blocks_with_at_least_four_improvements=int(((block_diffs < 0).sum(1) >= 4).sum()),
                blocks_with_lower_MAE_and_RMSE=int((block_diffs[:, :2] < 0).all(1).sum())))
    pd.DataFrame(rows).to_csv(OUT / 'pooled_metrics.csv', index=False)
    pd.DataFrame(block_rows).to_csv(OUT / 'block_metrics.csv', index=False)
    pd.DataFrame(segments).to_csv(OUT / 'flow_diagnostics.csv', index=False)
    write(OUT / 'evaluation.json', dict(pooled=rows, blocks=block_rows, comparisons=comparisons,
        truth_heldout_from_this_fold_training_and_inputs=True, model_recipe_pre_registered=True,
        metric_aggregation='concatenate four disjoint heldout blocks then compute metrics; not equal mean of block RMSE',
        original_submitted_R44_R45_scores=False, retrospective_clock_transfer=True,
        historically_exposed_Sunday=True, new_independent_weekend=False, automatic_submission=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(comparisons).drop(columns='deltas').to_string(index=False))


if __name__ == '__main__': main()
