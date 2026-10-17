"""Summarize separately frozen experiments without changing a prediction recipe."""
from pathlib import Path
import json
import hashlib

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    t0=read(P/'foundation_t0_20261018/delivery_summary.json')
    pure=read(P/'lstm_generalization_20261018/runs/all_dev_results.json')
    pure_frozen=read(P/'lstm_generalization_20261018/runs/frozen.json')
    assert read(ROOT/'t0_independent_audit.json')['passed']
    assert read(ROOT/'pure_independent_audit.json')['passed']
    best=min(pure,key=lambda r:r['vs_pure9']['mean_ratio'])
    stable=read(P/'innovation_20261018/round_summary.json')
    summary={
        'criteria':{'improved_mean_metrics_at_least':4,'overall_mean_error_lower':True,
                    'majority_windows_better':True,'fifth_metric_may_regress':True,
                    'registered_worst_fold_metric_regression_cap_percent':2,
                    'five_metrics_preferred_not_required':True},
        'fixed_target':'accuracy_seed_next/runs/objective_blend/equal_average',
        'published_reference':'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',
        'stable_gain_vs_fixed_target_percent':stable['six_fold_gain_percent'],
        'historical_windows_exposed_and_overlapping':True,
        'independent_blind_validation':False,'competition_submitted':False,
        't0':{'configurations':4,'fits':30,'selected':t0['selected'],
              'confirmation_run':t0['CONF_run'],
              'only_nonzero_candidate':t0['nonzero_ineligible_candidate']['name'],
              'only_nonzero_gain_vs_published_percent':t0['nonzero_ineligible_candidate']['published']['mean_gain_percent'],
              'only_nonzero_metric_wins':t0['nonzero_ineligible_candidate']['published']['metric_wins']},
        'pure':{'candidates':len(pure),'selected':[r['id'] for r in pure_frozen['candidates']],
                'best_dev_by_mean':best['id'],'best_dev_vs_pure9':best['vs_pure9'],
                'matched_full_comparisons_extra500':[
                    {'candidate':r['id'],'gain_vs_full_percent':r['vs_full_reset']['mean_gain_percent'],
                     'gain_vs_pure9_percent':r['vs_pure9']['mean_gain_percent']}
                    for r in pure if r['mode']!='full' and r['extra_step']==500]},
        'evidence_sha256':{str(path.relative_to(P)).replace('\\','/'):sha(path) for path in [
            ROOT/'t0_independent_audit.json',ROOT/'pure_independent_audit.json',
            P/'foundation_t0_20261018/runs/frozen.json',P/'lstm_generalization_20261018/runs/frozen.json']}}
    sundial=P/'foundation_sundial_20261018/delivery_summary.json'
    summary['sundial']={'status':'preparation_or_running_no_claimed_gain'}
    if sundial.exists():
        assert read(ROOT/'sundial_independent_audit.json')['passed']
        summary['sundial']={'status':'complete','summary':read(sundial)}
        summary['evidence_sha256'][str(sundial.relative_to(P)).replace('\\','/')]=sha(sundial)
        summary['evidence_sha256']['generalization_20261018/sundial_independent_audit.json']=sha(ROOT/'sundial_independent_audit.json')
        sf=read(P/'foundation_sundial_20261018/runs/frozen.json')
        summary['all_three_empty_development_freezes']=not(t0['selected'] or pure_frozen['candidates'] or sf['selected'])
        summary['default_unchanged']=summary['all_three_empty_development_freezes']
    (ROOT/'round_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('BUILT_SUMMARY',summary['sundial']['status'])

if __name__=='__main__':main()
