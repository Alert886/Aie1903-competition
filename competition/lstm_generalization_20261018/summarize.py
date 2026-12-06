"""Summarize all registered DEV results without selecting new candidates."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    read = lambda name: json.loads((ROOT/name).read_text(encoding='utf-8'))
    rows = read('runs/all_dev_results.json')
    frozen = read('runs/frozen.json')
    ordered = sorted(rows, key=lambda x:x['vs_pure9']['mean_ratio'])
    full500 = {x['start']: x for x in rows if x['mode']=='full' and x['extra_step']==500}
    comparisons = []
    for x in rows:
        if x['extra_step'] == 500:
            comparisons.append({k:x[k] for k in ['id','vs_pure9','vs_full_reset','vs_unchanged100']})
    report = {'development_only': True, 'confirmation_evaluated': False,
        'registered_configurations': 6, 'checkpoint_pairs': len(rows),
        'frozen_candidates': [x['id'] for x in frozen['candidates']],
        'best_mean_only_not_eligible': ordered[0], 'additional500_comparisons': comparisons,
        'interpretation': 'Restricting parameters mitigates matched full-reset deterioration; no candidate satisfies pure9 >=4 improved metrics, mean reduction, majority windows and2% guard. Stop with empty freeze; no new CSV or replacement.',
        'gpu_budget': read('runs/budget.json'),
        'reload_audit': {k:read('runs/audit_cuda.json')[k] for k in ['prediction_count','recomputed_metric_rows','shared_sampler_verified']}}
    (ROOT/'runs/result_summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'best_id':ordered[0]['id'], 'best_gain_percent':ordered[0]['vs_pure9']['mean_gain_percent'],
                     'eligible':len(frozen['candidates']), 'charged_seconds':report['gpu_budget']['charged_seconds']}))


if __name__=='__main__':
    main()
