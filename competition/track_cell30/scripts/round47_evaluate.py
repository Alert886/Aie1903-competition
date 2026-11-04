"""One outer evaluation of the frozen nested procedure; no per-family outer selection."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round47_calibrate import OUT, R46


def main():
    assert not (OUT/'evaluation.json').exists(), 'Outer evaluation already completed; do not retune against it.'
    plan = read(OUT/'plan.json'); frozen = read(OUT/'selection_complete.json')
    assert frozen['outer_truth_used'] is False
    labels = pd.read_csv(R46/'sunday_labels_LOCAL_ONLY.csv'); y = labels.iloc[:, 1:].to_numpy(float)
    rows, blocks, bands, summaries = [], [], [], []
    for backbone in plan['backbones']:
        all_predictions = {name:np.empty_like(y) for name in ('R45_reference', 'R47_nested')}
        for fold in range(4):
            dest = OUT/f'predictions/{backbone}/fold{fold}'
            assert sha(dest/'R47_nested.npy') == frozen['prediction_hashes'][f'{backbone}/{fold}']
            sl = slice(fold*72, (fold+1)*72)
            selection = read(dest/'selection.json')
            for name in all_predictions:
                p = np.load(dest/f'{name}.npy')
                assert p.shape == (288, 30) and np.isfinite(p).all() and (p >= 0).all()
                all_predictions[name][sl] = p[sl]
                blocks.append(dict(backbone=backbone, fold=fold, model=name, selection=selection['selection'],
                    **dict(zip(METRICS, metrics(y[sl], p[sl])))))
        for name, p in all_predictions.items():
            rows.append(dict(backbone=backbone, model=name, **dict(zip(METRICS, metrics(y, p)))))
            frame = pd.DataFrame(p, columns=labels.columns[1:]); frame.insert(0, labels.columns[0], labels.iloc[:, 0])
            frame.to_csv(OUT/f'predictions/{backbone}/{name}_288rows_DIAGNOSTIC_NOT_SUBMISSION.csv', index=False)
            for label, lower, upper in [('below300k', 0, 3e5), ('300k_to_1m', 3e5, 1e6), ('above1m', 1e6, np.inf)]:
                m = (y >= lower)&(y < upper); e = p[m]-y[m]
                bands.append(dict(backbone=backbone, model=name, true_flow_band=label, count=int(m.sum()),
                    MAE=float(abs(e).mean()), RMSE=float(np.sqrt(np.mean(e**2))), bias=float(e.mean())))
        b = all_predictions['R45_reference']; p = all_predictions['R47_nested']
        baseline, scores = metrics(y, b), metrics(y, p)
        per_block = [int((metrics(y[i*72:(i+1)*72], p[i*72:(i+1)*72]) <
                         metrics(y[i*72:(i+1)*72], b[i*72:(i+1)*72])).sum()) for i in range(4)]
        qualifies = bool((scores < baseline).sum() >= 4 and sum(n >= 4 for n in per_block) >= 3 and max(scores/baseline) <= 1.02)
        summaries.append(dict(backbone=backbone, improved_metrics=int((scores < baseline).sum()),
            improved_metrics_by_block=per_block, qualifies=qualifies,
            deltas=dict(zip(METRICS, scores-baseline))))
    pd.DataFrame(rows).to_csv(OUT/'pooled_metrics.csv', index=False)
    pd.DataFrame(blocks).to_csv(OUT/'block_metrics.csv', index=False)
    pd.DataFrame(bands).to_csv(OUT/'flow_diagnostics.csv', index=False)
    write(OUT/'evaluation.json', dict(pooled=rows, blocks=blocks, summaries=summaries,
        primary_qualified=summaries[0]['qualifies'], single_frozen_outer_evaluation=True,
        independent_forward_validation=False, retrospective_clock_transfer=True,
        historically_exposed_Sunday=True, original_official_R45_weights=False, automatic_submission=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(summaries).drop(columns='deltas').to_string(index=False))


if __name__ == '__main__': main()
