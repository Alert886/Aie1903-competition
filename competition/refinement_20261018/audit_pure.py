"""Independent NumPy audit of the pure-model branch; no candidate reselection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from audit_fusion import metric, sha

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
L = P/'lstm_refine_20261018'
M = ['MAE', 'RMSE', 'MAPE', 'M3', 'M6']
ALL = [576,720,864,1008,1152,1439,1728]
REFS = {
    'pure9':'lstm_accuracy_next/runs/final/ensemble/equal_average',
    'original_target':'accuracy_seed_next/runs/objective_blend/equal_average',
    'latest_published':'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',
}

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def array(path, o):
    a = np.load(P/path/f'{o}.npy', allow_pickle=False)
    assert a.shape == (289,217) and np.isfinite(a).all() and (a >= 0).all()
    return a

def main():
    data = P/'lstm_scratch/data/cell_217_train.csv'
    if not data.exists():
        data = P/'forecast/data/cell_217_train.csv'
    assert sha(data) == '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
    y = pd.read_csv(data).iloc[:,1:].to_numpy(dtype=float)
    rows = []
    cached = read(L/'runs/cache_confirmation.json')
    ssl = read(L/'runs/ssl_confirmation.json')
    freeze = read(L/'runs/ssl_frozen.json')
    full_dev = read(L/'runs/ssl_all_dev_results.json')
    chosen = []
    for head in ['point','normal']:
        best = min((r for r in full_dev if r['config']['head'] == head),
                   key=lambda r:(r['mean_ratio'],r['worst_metric_regression_percent'],r['total_updates']))
        chosen.append(best)
    chosen.sort(key=lambda r:r['mean_ratio'])
    assert [(c['config']['name'],c['forecast_steps']) for c in chosen] == [
        (c['config']['name'],c['forecast_steps']) for c in freeze['candidates']]
    for c in freeze['candidates']:
        for path,h in c['input_hashes'].items():
            assert sha(L/path) == h
    for category, reports in [('cache', cached), ('ssl', ssl)]:
        for row in reports:
            seed = row.get('seed')
            path = f'lstm_refine_20261018/runs/{category}_final/{row["id"]}'
            if category == 'ssl':
                path += f'/{seed}'
            preds = {}
            for o in ALL:
                a = array(path,o)
                if category == 'cache':
                    alpha = {'head09_alpha0p25':.25,'head09_alpha0p1':.1}[row['id']]
                    expected = (1-alpha)*array(REFS['pure9'],o)+alpha*array(
                        'lstm_shapelevel_next/runs/final/candidate0/equal_average',o)
                    assert np.allclose(a,expected,rtol=1e-13,atol=1e-7)
                elif seed == 'equal_average':
                    expected = np.mean([array(path.rsplit('/',1)[0]+f'/{s}',o)
                                        for s in [42,1903,2026]],axis=0)
                    assert np.array_equal(a,expected)
                preds[o] = a
            for ref, directory in REFS.items():
                ratios = np.asarray([metric(y[o:o+289],preds[o])/metric(y[o:o+289],array(directory,o))
                                     for o in ALL[:-1]])
                saved = row['comparisons'][ref]
                assert np.allclose(ratios,saved['ratios'],rtol=1e-12,atol=1e-12)
                assert abs(100*(1-ratios.mean())-saved['mean_gain_percent']) < 1e-10
                assert np.allclose(100*(1-ratios.mean(0)),
                                   [saved['mean_metric_gain_percent'][m] for m in M],atol=1e-10)
                rows.append(dict(category=category,id=row['id'],seed=seed,reference=ref,
                                 mean_gain_percent=float(100*(1-ratios.mean())),
                                 metric_wins=int((ratios.mean(0)<1-1e-8).sum()),
                                 fold_wins=int((ratios.mean(1)<1-1e-8).sum())))
            if category == 'ssl':
                cfg = next(c for c in freeze['candidates'] if c['id']==row['id'])
                for ref,step in [('same_forecast_steps',cfg['forecast_steps']),
                                 ('same_total_updates',cfg['total_updates'])]:
                    use = [42,1903,2026] if seed=='equal_average' else [seed]
                    ratios=[]
                    for o in ALL[:-1]:
                        control = np.mean([np.load(L/f'runs/ssl_models/{cfg["config"]["head"]}_supervised/{s}/{o}/prediction{step:04}.npy',allow_pickle=False)
                                           for s in use],axis=0)
                        ratios.append(metric(y[o:o+289],preds[o])/metric(y[o:o+289],control))
                    assert np.allclose(ratios,row['comparisons'][ref]['ratios'],rtol=1e-12,atol=1e-12)
    result = dict(passed=True,independent_metric_implementation=True,all_seven_origin_arrays_checked=True,
                  cache_formula_verified=True,three_seed_average_verified=True,matched_controls_verified=True,
                  dev_selection_reconstructed=True,no_reselection=True,exploratory_not_blind=True,
                  reports=rows,audit_source_sha256=sha(__file__))
    (ROOT/'pure_independent_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PURE_INDEPENDENT_AUDIT_PASS',len(rows))

if __name__ == '__main__':
    main()
