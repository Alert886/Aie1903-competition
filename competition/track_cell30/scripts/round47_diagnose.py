"""Post-evaluation diagnosis only. This script never fits or changes a prediction."""
import numpy as np
import pandas as pd
from round47_calibrate import OUT, R46


def weighted_median(x, weights):
    order = np.argsort(x); x, weights = x[order], weights[order]
    return float(x[np.searchsorted(np.cumsum(weights), weights.sum()/2)])


def main():
    assert (OUT/'evaluation.json').exists(), 'Diagnosis follows frozen outer evaluation.'
    y = pd.read_csv(R46/'sunday_labels_LOCAL_ONLY.csv').iloc[:, 1:].to_numpy(float)
    p = pd.read_csv(OUT/'predictions/R36_style_weekday_refit/R45_reference_288rows_DIAGNOSTIC_NOT_SUBMISSION.csv').iloc[:, 1:].to_numpy(float)
    rows = []; shifts = []
    names = ['below300k', '300k_to_1m', 'above1m']
    for fold in [-1, 0, 1, 2, 3]:
        yt, pt = (y, p) if fold == -1 else (y[fold*72:(fold+1)*72], p[fold*72:(fold+1)*72])
        for by, source in [('true_flow', yt), ('predicted_flow', pt)]:
            for name, lo, hi in zip(names, [0, 3e5, 1e6], [3e5, 1e6, np.inf]):
                mask = (source >= lo)&(source < hi); e = pt[mask]-yt[mask]
                record = dict(fold=fold, grouping=by, band=name, count=int(mask.sum()))
                if mask.any():
                    record.update(true_mean=float(yt[mask].mean()), prediction_mean=float(pt[mask].mean()),
                                  bias=float(e.mean()), MAE=float(abs(e).mean()))
                    if by == 'predicted_flow':
                        positive = yt[mask] > 0; residual = -e
                        shifts.append(dict(fold=fold, band=name, count=int(mask.sum()),
                            constant_shift_for_MSE=float(residual.mean()), constant_shift_for_MAE=float(np.median(residual)),
                            constant_shift_for_MAPE=weighted_median(residual[positive], 1/yt[mask][positive])))
                rows.append(record)
    pd.DataFrame(rows).to_csv(OUT/'observable_vs_true_flow_diagnostics.csv', index=False)
    pd.DataFrame(shifts).to_csv(OUT/'loss_direction_diagnostics.csv', index=False)
    conf = pd.crosstab(pd.Series(np.array(names)[np.digitize(p.ravel(), [3e5, 1e6])], name='predicted_band'),
                      pd.Series(np.array(names)[np.digitize(y.ravel(), [3e5, 1e6])], name='true_band'))
    conf.reindex(index=names, columns=names).to_csv(OUT/'flow_band_confusion.csv')
    print(pd.DataFrame(rows).query('fold == -1').to_string(index=False))
    print(pd.DataFrame(shifts).query('fold == -1').to_string(index=False))


if __name__ == '__main__': main()
