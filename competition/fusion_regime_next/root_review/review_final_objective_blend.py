"""Independent read-only review of the explicitly posterior fixed objective average."""
from pathlib import Path
import os, sys, json, hashlib, ast, time
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
TARGET = PROJECT / 'accuracy_seed_next'
sys.path.insert(0, str(PROJECT / 'lstm_scratch'))
from lstm_lab.core import Data, metrics as canonical_metrics

METRICS = ['MAE', 'RMSE', 'MAPE', 'M3', 'M6']
DEV, CONF = [720, 864, 1008], [576, 1152, 1439]
ALL = sorted(DEV + CONF)
CURRENT = PROJECT / 'accuracy_shape_next/runs/joint_final/all_g5_weakest'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def load(path):
    x = np.load(path, allow_pickle=False)
    assert x.shape == (289, 217) and np.isfinite(x).all() and (x >= 0).all()
    return x

def independent_metrics(y, p):
    e = p.astype(np.float64) - y
    absolute = np.abs(e)
    values = np.array([absolute.mean(), np.sqrt(np.square(e).mean()),
                       100 * (absolute / y).mean(),
                       100 * (absolute[y >= 300000] / y[y >= 300000]).mean(),
                       100 * (absolute[y >= 1000000] / y[y >= 1000000]).mean()])
    canonical = canonical_metrics(y, p)
    np.testing.assert_allclose(values, [canonical[k] for k in METRICS], rtol=1e-15)
    return values

def report(data, predictions, reference, origins):
    rows, ratios = [], []
    for origin in origins:
        y = data.values[origin:origin + 289]
        actual = independent_metrics(y, predictions[origin])
        base = independent_metrics(y, reference[origin])
        ratio = actual / base
        ratios.append(ratio)
        rows.append({'origin': origin, 'metrics': dict(zip(METRICS, actual.tolist())),
                     'reference_metrics': dict(zip(METRICS, base.tolist())),
                     'ratios': ratio.tolist(), 'metric_wins': int((ratio < 1 - 1e-8).sum()),
                     'mean_gain_percent': float(100 * (1 - ratio.mean()))})
    r = np.array(ratios)
    out = {'folds': rows, 'ratios': r.tolist(),
           'mean_gain_percent': float(100 * (1 - r.mean())),
           'metric_gain_percent': dict(zip(METRICS, (100 * (1 - r.mean(0))).tolist())),
           'mean_metric_wins': int((r.mean(0) < 1 - 1e-8).sum()),
           'improved_origins': int((r.mean(1) < 1).sum()),
           'weakest_mean_gain_percent': float(100 * (1 - r.mean(0).max())),
           'worst_single_deterioration_percent': float(max(0, 100 * (r.max() - 1))),
           'worst_fold_gain_percent': float(100 * (1 - r.mean(1).max()))}
    out['eligible'] = out['mean_gain_percent'] > 1e-6 and out['improved_origins'] > len(origins)/2 and out['worst_single_deterioration_percent'] <= 2
    out['preferred_five'] = out['eligible'] and out['mean_metric_wins'] == 5
    out['fallback_four'] = out['eligible'] and out['mean_metric_wins'] >= 4
    return out

def compare_report(actual, recorded):
    for key in ['mean_gain_percent', 'mean_metric_wins', 'improved_origins',
                'worst_single_deterioration_percent']:
        np.testing.assert_allclose(actual[key], recorded[key], rtol=0, atol=1e-10)
    np.testing.assert_allclose([actual['metric_gain_percent'][k] for k in METRICS],
                               [recorded['metric_gain_percent'][k] for k in METRICS], rtol=0, atol=1e-10)
    if 'folds' in recorded:
        assert [f['origin'] for f in actual['folds']] == [f['origin'] for f in recorded['folds']]
        np.testing.assert_allclose(actual['ratios'], [f['ratios'] for f in recorded['folds']], rtol=0, atol=1e-12)
    elif 'ratios' in recorded:
        np.testing.assert_allclose(actual['ratios'], recorded['ratios'], rtol=0, atol=1e-12)

def main():
    protocol = read(TARGET/'objective_blend_protocol.json')
    original = read(TARGET/'audit_packet.json')
    delivery = read(TARGET/'delivery_selection.json')
    frozen = read(TARGET/'runs/joint_frozen.json')
    data = Data()
    bindings = {
        'objective_source': sha(TARGET/'objective_blend.py') == protocol['source_sha256'],
        'original_audit': sha(TARGET/'audit_packet.json') == protocol['audit_packet_sha256'] == delivery['original_audit_sha256'],
        'joint_frozen': sha(TARGET/'runs/joint_frozen.json') == protocol['joint_frozen_sha256'],
        'data': data.fingerprint == original['data'] == delivery['data'],
        'original_candidates_preserved': original['candidates'] == delivery['candidates'][:-1],
        'original_selection_preserved': original['selected'] == delivery['original_frozen_stage_selected'],
        'posterior_protocol_preserved': protocol == delivery['post_confirmation_exploration'],
    }
    assert all(bindings.values())
    assert protocol['weights'] == [.5, .5] and protocol['number_of_additional_candidates'] == 1
    assert protocol['confirmation_scores_already_read'] is True and protocol['independent_validation'] is False
    assert protocol['candidate_names'] == ['joint_all_g5_weakest_pooled', 'joint_all_g5_mean_pooled']
    assert set(protocol['candidate_names']) == {'joint_' + r['name'] for r in frozen['selected']}
    item = delivery['candidates'][-1]
    assert item['name'] == delivery['selected'] == 'objective_equal_average'
    assert item['exploratory_after_confirmation'] is True
    assert item['frozen_sha256'] == sha(TARGET/'objective_blend_protocol.json')
    assert read(TARGET/'runs/objective_blend/result.json') == item
    # The reviewed implementation calls np.mean over the two previously frozen arrays.
    source = (TARGET/'objective_blend.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    predict_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'predict')
    assert ast.unparse(predict_node.body[-1]) == 'return np.mean(members, axis=0)'
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ('minimize', 'fit') for n in ast.walk(tree))
    originals = {r['name']: r for r in original['candidates']}
    predictions, all7 = {}, []
    for origin in ALL + [1728]:
        members = []
        for name in protocol['candidate_names']:
            info = originals[name]['predictions'][str(origin)]
            path = PROJECT/info['path']; assert sha(path) == info['sha256']
            members.append(load(path))
        rebuilt = .5 * members[0] + .5 * members[1]
        info = item['predictions'][str(origin)]
        path = PROJECT/info['path']; assert sha(path) == info['sha256']
        predictions[origin] = load(path)
        assert np.array_equal(rebuilt, predictions[origin])
        all7.append({'origin': origin, 'prediction_sha256': sha(path), 'exact_fixed_average': True})
    current_manifest = read(TARGET/'protocol.json')
    current_packet = read(PROJECT/'accuracy_shape_next/audit_packet.json')
    current_item = next(r for r in current_packet['candidates'] if r['name'] == 'joint_all_g5_weakest')
    references = {}
    for origin in ALL + [1728]:
        path = CURRENT/f'{origin}.npy'
        info = current_item['predictions'][str(origin)]
        assert path.resolve() == (PROJECT/info['path']).resolve() and sha(path) == info['sha256']
        references[origin] = load(path)
    current = report(data, predictions, references, ALL)
    development = report(data, predictions, references, DEV)
    confirmation = report(data, predictions, references, CONF)
    compare_report(current, item['all_six'])
    compare_report(confirmation, item['confirmation_only'])
    assert current['preferred_five'] and current['improved_origins'] == 6
    initial_dir = PROJECT/'lstm_scratch/runs/main/reference'
    manifest = read(initial_dir/'manifest.json')
    assert manifest['data'] == data.fingerprint
    initial_predictions = {}
    for origin in ALL:
        path = initial_dir/f'fusion_{origin}.npy'
        assert sha(path) == manifest['files'][path.name]
        initial_predictions[origin] = load(path)
    cumulative = report(data, predictions, initial_predictions, ALL)
    compare_report(cumulative, delivery['selected_vs_initial_aligned'])
    # Recompute the original frozen candidates' retention, without changing selection.
    original_reports = {}
    for row in original['candidates']:
        ps = {}
        for origin in ALL:
            info = row['predictions'][str(origin)]; path = PROJECT/info['path']
            assert sha(path) == info['sha256']; ps[origin] = load(path)
        result = report(data, ps, references, ALL)
        compare_report(result, row['all_six']); original_reports[row['name']] = result
    assert not any(r['preferred_five'] for r in original_reports.values())
    csv = PROJECT/item['csv']['path']; assert sha(csv) == item['csv']['sha256']
    frame = pd.read_csv(csv)
    assert frame.shape == (289, 218) and list(frame.columns) == ['timestamp'] + data.columns
    assert np.array_equal(pd.to_datetime(frame.timestamp).to_numpy(), data.timestamps[1728:].to_numpy())
    p = frame.iloc[:, 1:].to_numpy()
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p, predictions[1728], rtol=1e-14, atol=1e-8)
    readme = (TARGET/'README.md').read_text(encoding='utf-8')
    notebook = read(TARGET/'output/jupyter-notebook/seed-regime-review.ipynb')
    nbtext = '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'markdown')
    for text in [readme, nbtext]:
        assert '复核结果后' in text and '不能称为独立验证' in text and '50/50' in text
    # A source-independent duplicate-timestamp diagnostic.
    y = np.stack([data.values[o:o+289] for o in ALL]); p = np.stack([predictions[o] for o in ALL])
    base = np.stack([references[o] for o in ALL]); counts = np.zeros(1728)
    for o in ALL: counts[o:o+289] += 1
    weight = np.broadcast_to(np.stack([1/counts[o:o+289] for o in ALL])[..., None], y.shape)
    def weighted(values):
        ae = abs(values-y); pe = 100*ae/y
        m = [np.sum(weight*ae)/weight.sum(), np.sqrt(np.sum(weight*ae**2)/weight.sum()), np.sum(weight*pe)/weight.sum()]
        for threshold in [3e5, 1e6]:
            mask = y >= threshold; m.append(np.sum(weight[mask]*pe[mask])/weight[mask].sum())
        return np.array(m)
    overlap_gain = 100*(1-weighted(p)/weighted(base))
    np.testing.assert_allclose(overlap_gain.mean(), item['diagnostics']['overlap_weighted_mean_gain_percent'], rtol=0, atol=1e-10)
    result = {'created_unix': time.time(), 'passed': True, 'findings': [], 'reviewer_source_sha256': sha(__file__),
              'review_scope': 'Independent numeric/provenance review; source and frozen artifacts unmodified; no model selection or training.',
              'bindings': bindings, 'source_files': {name: sha(TARGET/name) for name in ['core.py', 'audit.py', 'objective_blend.py', 'objective_blend_protocol.json', 'delivery_selection.json', 'audit_packet.json', 'runs/joint_frozen.json', 'README.md', 'output/jupyter-notebook/seed-regime-review.ipynb']},
              'selected': item['name'], 'all7': all7,
              'current_reference': str(CURRENT.relative_to(PROJECT)),
              'all_six': current, 'development_only': development, 'confirmation_only': confirmation,
              'cumulative_initial_aligned': cumulative, 'initial_identity': manifest['identity'], 'initial_recipe': manifest['recipe'],
              'cumulative_definition': 'Direct candidate/reference ratios on each matched origin and metric, averaged; never added round percentages.',
              'original_frozen_stage_preferred_five_count': 0,
              'original_frozen_stage_selected': original['selected'],
              'csv': {'sha256': sha(csv), 'shape_including_timestamp': list(frame.shape), 'ordered217cells': True, 'timestamps_exact': True, 'finite_nonnegative': True, 'max_abs_diff_from_npy': float(abs(frame.iloc[:,1:].to_numpy()-predictions[1728]).max())},
              'overlap_weighted_gain_percent': float(overlap_gain.mean()),
              'posterior_labeling': {'protocol': True, 'delivery_json': True, 'README': True, 'executed_notebook': True,
                  'independent_validation': False, 'confirmation_scores_already_read': True,
                  'interpretation': 'One fixed 50/50 mean was proposed after confirmation results. Independently recomputed metrics do not make this an independent validation. All windows are historically exposed and overlapping.'},
              'automatic_submission': False, 'GPU_used': False}
    out = TARGET/'runs/independent_final_review.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(out), 'passed': True, 'mean_gain_percent': current['mean_gain_percent'],
                      'metrics': current['metric_gain_percent'], 'folds': [(r['origin'],r['mean_gain_percent']) for r in current['folds']],
                      'worst_single_deterioration_percent':current['worst_single_deterioration_percent'],
                      'cumulative_gain_percent': cumulative['mean_gain_percent'], 'csv_sha256':sha(csv)}, ensure_ascii=False))

if __name__ == '__main__': main()
