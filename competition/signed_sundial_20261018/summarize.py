"""Final descriptive record; applies registered retention order, no new selection."""
import sys
sys.dont_write_bytecode=True
import signed as f

def short(report):
    keys=['mean_gain_percent','metric_gain_percent','metric_wins','fold_wins','worst_single_deterioration_percent','eligible','preferred']
    result={k:report[k] for k in keys};result['fold_mean_gain_percent']={str(v['origin']):v['mean_gain_percent'] for v in report['folds']};return result
def main():
    conf=f.read(f.ROOT/'runs/confirmation.json');frozen=f.frozen();dev=f.read(f.ROOT/'runs/development.json')
    for name in ['sample_audit.json','independent_audit.json']:assert f.read(f.ROOT/'runs'/name)['passed']
    assert [r['name'] for r in conf['candidates']]==[r['name'] for r in frozen['selected']]
    retained=next((r['name'] for r in conf['candidates'] if r['qualifies_upgrade']),None)
    rows=[]
    for row in conf['candidates']:
        rows.append(dict(name=row['name'],coefficients=row['recipe']['coefficients'],qualifies_upgrade=row['qualifies_upgrade'],one_percent_met=row['one_percent_met'],
            reports={ref:{group:short(row[ref][group]) for group in ['development','confirmation','all']} for ref in ['published','target']},
            predictions=row['predictions'],official_csv=row['official_csv']))
    seeds=[]
    for row in f.read(f.ROOT/'runs/seed_sensitivity.json')['rows']:
        seeds.append(dict(name=row['name'],seed=row['seed'],published_all=short(row['published']['all']),target_all=short(row['target']['all']),diagnostic_only=True))
    task=[f.read(p) for p in (f.ROOT/'runs/samples/log1p_c576').glob('*/*.json')]
    bound=['protocol.json','source_registration.json','selection_addendum.json','future_registration.json','runs/frozen.json','runs/confirmation_binding.json','runs/confirmation.json','runs/independent_audit.json','runs/sample_audit.json','runs/seed_sensitivity.json']
    result=dict(status='completed_confirmation_no_upgrade' if retained is None else 'completed_upgrade_candidate',retained_candidate=retained,default_unchanged=retained is None,selection_order='First ALL6-qualified candidate in original DEV frozen order; no ranking by CONF score.',
        expert_fits=48,matched_calibration_controls=6,development_eligible_count=sum(r['eligible_for_freeze'] for r in dev['candidates']),optimizer_success_count=sum(r['optimizer_success'] for r in dev['candidates']+dev['controls']),
        candidates=rows,seed_sensitivity=seeds,raw_sampling_tasks=task,environment=f.read(f.ROOT/'environment_runtime.json'),
        failure_interpretation='Both recipes improve the three development folds but worsen all three confirmation fold means versus the published anchor. MAPE benefit persists, while RMSE/M3/M6 deteriorate. This is compatible with development-specific correction/overfitting, not proof of a sampling or data bug.',
        benchmark=dict(performed=False,reason='Neither candidate met registered ALL6 retention or >=1% goal. Planned increment-only benchmark was not triggered.'),
        registered_sha256={p:f.c.sha(f.ROOT/p) for p in bound},historical_windows_previously_exposed=True,independent_blind_validation=False,no_POST_CONF_tuning=True,
        official_competition_submission=False,official_csv_status='Failure artifacts for reproducibility only, not recommended for submission.',seed_selection=False,main_point_decision='Pool384draws, then NumPy median; single-seed points are diagnostic only.',pretrained_weights_shared=False)
    f.write(f.ROOT/'delivery_summary.json',result);print('DELIVERY_SUMMARY',result['status'],flush=True)
if __name__=='__main__':main()
