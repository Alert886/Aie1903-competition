"""Read-only post-experiment analysis; never selects or refits the frozen model."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lstm_lab.core import Data, DEV, AUDIT, METRICS, metrics, seasonal, decision

RUN = ROOT / 'runs/main'
OUT = RUN / 'reports'
data = Data()

def read(name):
    return json.loads((RUN / name).read_text(encoding='utf-8'))

def local_run(remote):
    # Recorded paths can be Linux relative paths or absolute server paths.
    return RUN / str(remote).replace('\\', '/').split('runs/main/', 1)[1]

def fold_prediction(record, origin):
    fold = next(f for f in record['folds'] if f['origin'] == origin)
    return np.load(local_run(fold['directory']) / 'prediction.npy')

def comparator_predictions(origin):
    c = np.load(RUN / f'reference/chronos_{origin}.npy')
    t = np.load(RUN / f'reference/timesfm_{origin}.npy')
    return {
        'Seasonal naive': seasonal(data.values, origin, 'naive'),
        'Same-clock geometric mean': seasonal(data.values, origin),
        'Chronos-2': c,
        'TimesFM-3': t,
        'Equal fusion before correction': (c + t) / 2,
        'Fusion with clock correction': np.load(RUN / f'reference/fusion_{origin}.npy'),
    }

def main():
    # Analysis is available only after the predeclared experiment is complete.
    frozen, audit = read('frozen.json'), read('audit.json')
    assert (RUN / 'candidate_manifest.json').exists()
    OUT.mkdir(parents=True, exist_ok=True)
    screening, extended = read('screening.json'), read('extended.json')
    replaced = {r['id']: r for r in extended}
    all_configs = sorted([replaced.get(r['id'], r) for r in screening], key=lambda r:r['rank_key'])
    structures = {kind: next(r for r in all_configs if r['config']['model'] == kind)
                  for kind in ['basic', 'enhanced']}
    rows = []
    for origin in DEV:
        preds = comparator_predictions(origin)
        preds['Direct linear'] = fold_prediction(read('linear.json'), origin)
        for kind, record in structures.items():
            preds[kind + ' LSTM (best search config)'] = fold_prediction(record, origin)
        for i, candidate in enumerate(read('candidates.json')):
            label = f'Finalist {i+1}: {candidate["config"]["model"]}/{candidate["config"]["loss"]}/{candidate["mode"]}'
            preds[label] = np.mean([fold_prediction(rep, origin) for rep in candidate['replicas']], axis=0)
        truth = data.values[origin:origin+289]
        ref = metrics(truth, preds['Fusion with clock correction'])
        for name, pred in preds.items():
            score = metrics(truth, pred)
            rows.append({'model':name, 'origin':origin, **{k:score[k] for k in METRICS}, **decision(score, ref)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'all_development_metrics.csv', index=False)
    averages = frame.groupby('model', sort=False)[METRICS + ['relative_mean']].mean().sort_values('relative_mean')
    averages.to_csv(OUT / 'development_means.csv')

    preds = comparator_predictions(AUDIT)
    preds['Frozen scratch LSTM'] = np.load(RUN / f'frozen_prediction_{AUDIT}.npy')
    truth = data.values[AUDIT:AUDIT+289]
    final_rows, cells, segments = [], [], []
    for name, pred in preds.items():
        score = metrics(truth, pred)
        final_rows.append({'model': name, **{k:score[k] for k in METRICS}, **decision(score, audit['reference'])})
        if name in ['Frozen scratch LSTM', 'Fusion with clock correction']:
            for i, cell in enumerate(data.columns):
                cells.append({'model':name, 'cell':cell, **metrics(truth[:,i], pred[:,i])})
            for label, part in [('steps 1-96',slice(0,96)), ('steps 97-192',slice(96,192)), ('steps 193-289',slice(192,289))]:
                segments.append({'model':name, 'segment':label, **metrics(truth[part], pred[part])})
            mask = truth >= 1e6
            segments.append({'model':name, 'segment':'all peaks >= 1e6', **metrics(truth[mask],pred[mask])})
    pd.DataFrame(final_rows).to_csv(OUT / 'all_audit_metrics.csv', index=False)
    pd.DataFrame(cells).to_csv(OUT / 'audit_cell_comparison.csv', index=False)
    pd.DataFrame(segments).to_csv(OUT / 'audit_segment_comparison.csv', index=False)

    ab = read('ablations.json')
    abrows = [{'removed':'none', 'relative_mean':ab['reference']['rank_key'][0]}]
    abrows += [{'removed':r['removed'], 'relative_mean':r['rank_key'][0],
                'change_vs_full_percent':100*(r['rank_key'][0]/ab['reference']['rank_key'][0]-1)}
               for r in ab['ablations']]
    pd.DataFrame(abrows).to_csv(OUT / 'ablation_comparison.csv', index=False)
    cost = read('benchmark.json')
    external = read('reference/benchmark.json')
    training = [json.loads(p.read_text()) for p in (RUN/'final_models/1728').glob('*/summary.json')]
    cost_summary = {
        'selected_final_fit_seconds':sum(s['session_seconds'] for s in training),
        'selected_final_fit_peak_allocated_bytes':max(s['peak_allocated_bytes'] for s in training),
        'all_experiment_occupied_gpu_hours':sum(read('budget.json')['charged_seconds'].values())/3600,
        'lstm':cost,
        'foundation_models':external,
        'foundation_pretraining_cost':'unknown',
        'notes':['GPU hours measure reserved-stage wall time, not utilization integral.',
                 'Selected fit time excludes search and data/environment preparation.',
                 'Individual foundation warm timings were measured with both models resident.',
                 'Cold excludes Python interpreter startup; CUDA is synchronized for warm timing.'],
    }
    (OUT/'cost_summary.json').write_text(json.dumps(cost_summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Supplemental analysis complete:',OUT)
    print('Frozen selection:',frozen['selected']['mode'],frozen['selected']['config'])
    print('Audit:',audit['decision'])
    print(averages.to_string())
    print(pd.DataFrame(final_rows).to_string(index=False))

if __name__ == '__main__':
    main()
