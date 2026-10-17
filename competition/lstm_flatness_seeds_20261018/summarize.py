"""Summarize the fixed variance test without importing or fitting any model."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def read(name):return json.loads((ROOT/name).read_text(encoding='utf-8'))


def main():
    rows=read('runs/all_dev_results.json');frozen=read('runs/frozen.json');budget=read('runs/budget.json');audit=read('runs/audit_cuda.json')
    chosen=[r['id'] for r in frozen['candidates']]
    report={'stage':'Post-single-seed-DEV fixed variance test','candidate':rows[0]['id'],'control':rows[1]['id'],
            'selected':chosen,'candidate_comparisons':rows[0]['comparisons'],'control_comparisons':rows[1]['comparisons'],
            'per_seed_diagnostics':{r['role']:r['per_seed_diagnostics'] for r in rows},
            'decision':'Candidate qualifies on DEV; await parent approval before CONF' if chosen else 'Empty freeze; stop at DEV with no CONF or full-data export',
            'new_training_jobs':12,'existing_seed42_reused_models':6,'gpu_incremental_seconds':budget['charged_seconds'],
            'gpu_incremental_hours':budget['charged_seconds']/3600,'gpu_cost_excludes_prior_already_accounted_seed42_training':True,
            'cuda_reload_count':audit['count'],'cuda_reload_max_abs_error':max(x['max_abs_reload_error'] for x in audit['checks']),
            'all_future_modified_predictions_identical':all(x['future_modified_identical'] for x in audit['checks']),
            'confidence_or_significance_claimed':False,'CONF_read':False,'official_csv_created':False,
            'limits':'Three historically exposed overlapping DEV windows; seed42 selected and reused after previous single-seed results. Not an independent blind test. Control matches updates/samples/initialization but uses half the forward-backward passes of SAM.'}
    (ROOT/'runs/delivery_summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'selected':chosen,'candidate_bestpure':rows[0]['comparisons']['bestpure'],'gpu_seconds':budget['charged_seconds']}))


if __name__=='__main__':main()
