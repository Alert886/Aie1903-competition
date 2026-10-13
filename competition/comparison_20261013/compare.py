"""Read-only cumulative comparison against the reconstructed initial recipe."""
from pathlib import Path
import sys
import json
import platform
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / 'accuracy_shape_next'))
import shape as s
from lstm_lab.core import seasonal

b = s.b
ORIGINS = [576, 720, 864, 1008, 1152, 1439]
KEYS = b.METRICS
data = b.Data()
reference = PARENT / 'lstm_scratch/runs/main/reference'
manifest = b.read(reference / 'manifest.json')
assert manifest['data'] == data.fingerprint
latest_item = next(x for x in b.read(PARENT / 'accuracy_shape_next/audit_packet.json')['candidates']
                   if x['name'] == 'joint_all_g5_weakest')
inputs = []


def load(path, expected=None):
    digest = b.sha(path)
    if expected is not None:
        assert digest == expected, path
    value = np.load(path, allow_pickle=False)
    assert value.shape == (289, 217) and np.isfinite(value).all() and (value >= 0).all()
    inputs.append({'file': path.relative_to(PARENT).as_posix(), 'sha256': digest})
    return value


def source(model, origin):
    name = f'{model}_{origin}.npy'
    return load(reference / name, manifest['files'][name])


rows = []
for origin in ORIGINS:
    item = latest_item['predictions'][str(origin)]
    latest = load(PARENT / item['path'], item['sha256'])
    current_score = b.metrics(data.values[origin:origin + 289], latest)
    old_smooth = PARENT / f'fusion_frontier/runs/reference/{origin}.npy'
    if old_smooth.exists():
        smooth = load(old_smooth, b.read(old_smooth.with_suffix('.json'))['sha256'])
    else:
        old_smooth = PARENT / f'lstm_robust/runs/enhanced/{origin}.npy'
        smooth = load(old_smooth, b.read(old_smooth.with_suffix('.json'))['prediction_sha256'])
    chronos, timesfm = source('chronos', origin), source('timesfm', origin)
    predictions = {
        'initial_aligned_fusion': source('fusion', origin),
        'lora_smooth': smooth,
        'frontier_tree_lstm': load(PARENT / f'fusion_frontier/runs/final_models/{origin}/candidate.npy'),
        'q15_stage': s.old.load(origin)['current'],
        'previous_asinh': s.current(origin),
        'chronos_only': chronos,
        'timesfm_only': timesfm,
        'raw_equal_fusion': (chronos + timesfm) / 2,
        'seasonal_naive': seasonal(data.values[:origin], origin, how='naive'),
        'seasonal_geometric': seasonal(data.values[:origin], origin, how='geometric'),
    }
    for name, prediction in predictions.items():
        baseline = b.metrics(data.values[origin:origin + 289], prediction)
        ratios = np.array([current_score[k] / baseline[k] for k in KEYS])
        rows.append({'reference': name, 'origin': origin, 'timestamp': str(data.timestamps[origin]),
                     'baseline_metrics': {k: baseline[k] for k in KEYS},
                     'current_metrics': {k: current_score[k] for k in KEYS},
                     'ratios': ratios.tolist(), 'mean_gain_percent': float(100 * (1 - ratios.mean()))})

summary = []
for name in predictions:
    selected = [r for r in rows if r['reference'] == name]
    ratios = np.array([r['ratios'] for r in selected])
    summary.append({'reference': name, 'mean_gain_percent': float(100 * (1 - ratios.mean())),
                    'metric_gain_percent': dict(zip(KEYS, (100 * (1 - ratios.mean(0))).tolist())),
                    'improved_origins': int((ratios.mean(1) < 1).sum()),
                    'all_metric_improved_origins': int((ratios < 1).all(1).sum()),
                    'worst_single_deterioration_percent': float(max(0, 100 * (ratios.max() - 1))),
                    'baseline_fold_mean_metrics': {k: float(np.mean([r['baseline_metrics'][k] for r in selected])) for k in KEYS},
                    'current_fold_mean_metrics': {k: float(np.mean([r['current_metrics'][k] for r in selected])) for k in KEYS}})

out = {'method': '100*(1-mean(current_error/reference_error)) over six origins and five equally weighted metrics; direct comparison, not summing improvements.',
       'initial_reference_identity': manifest['identity'], 'initial_reference_recipe': manifest['recipe'],
       'current': 'accuracy_shape_next/runs/joint_final/all_g5_weakest', 'data': data.fingerprint,
       'inputs': inputs, 'results': summary, 'folds': rows, 'source_sha256': b.sha(__file__),
       'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
       'limitations': ['Overlapping historical windows already exposed to tuning.', 'No hidden-test or class leaderboard results.',
                       'Initial recipe was reconstructed for aligned windows, not assumed byte-identical to original calendar-day CSV.']}
b.write(ROOT / 'comparison.json', out)
flat = pd.DataFrame([{'reference': r['reference'], 'mean_gain_percent': r['mean_gain_percent'],
                      'improved_origins': r['improved_origins'], 'all_metric_improved_origins': r['all_metric_improved_origins'],
                      'worst_single_deterioration_percent': r['worst_single_deterioration_percent'], **r['metric_gain_percent']} for r in summary])
flat.to_csv(ROOT / 'comparison.csv', index=False)
print(flat.round(6).to_string(index=False))
