"""Render closure facts from frozen records; never fit, predict, or select by CONF score."""
from pathlib import Path
import json,hashlib,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compact(row,phase=None):
    def extract(ref):
        a=row[ref] if phase is None else row[ref][phase]
        return {k:a[k] for k in ['mean_gain_percent','metric_gain_percent','metric_wins','fold_wins','worst_single_deterioration_percent','eligible'] if k in a}
    return dict(name=row['name'],coefficients=row.get('coefficients',row.get('recipe',{}).get('coefficients')),family=row.get('family',row.get('recipe',{}).get('family')),eligible_for_freeze=row.get('eligible_for_freeze',row.get('recipe',{}).get('eligible_for_freeze')),target=extract('target'),published=extract('published'))
def main():
    frozen=read(ROOT/'runs/frozen.json');dev=read(ROOT/'runs/development.json')
    assert frozen['development_sha256']==sha(ROOT/'runs/development.json')
    candidates=dev['candidates'];nonzero=[r for r in candidates if r['coefficients'][0]>1e-8]
    family_rows={family:sorted([r for r in candidates if r['family']==family],key=lambda r:-r['published']['mean_gain_percent'])[:1] for family in ['tabicl','lightgbm']}
    summary=dict(status='development_frozen_confirmation_pending' if frozen['selected'] else 'empty_development_freeze',upgrade=False,one_percent_goal=False,read_as_independent_blind_test=False,historical_windows_previously_exposed=True,metric_order=['MAE','RMSE','MAPE','M3','M6'],positive_gain_means_error_reduction=True,original_target='accuracy_seed_next/runs/objective_blend/equal_average',published_reference='foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',development_fits=len(candidates),matched_calibration_controls=len(dev['controls']),development_eligible=sum(r['eligible_for_freeze'] for r in candidates),frozen_order=[r['name'] for r in frozen['selected']],best_nonzero_development_diagnostic=compact(max(nonzero,key=lambda r:r['published']['mean_gain_percent'])) if nonzero else None,best_per_family_diagnostic={k:[compact(x) for x in rows] for k,rows in family_rows.items()},selected_development=[compact(r) for r in frozen['selected']],method_credit='LightGBM uses exactly the same prefix-only feature matrices. A tree-only win cannot be attributed to TabICL.',anchor_gain_note='A zero expert coefficient returns the published anchor (possibly scalar calibration); its gain over the older target is not improvement from the new family.',evidence_sha256={name:sha(ROOT/name) for name in ['protocol.json','source_registration.json','runs/development.json','runs/frozen.json']})
    summary['failure_diagnostics']=dict(optimizer_unsuccessful=sum(not r['optimizer_success'] for r in candidates),constraint_slack_below_tolerance=sum(r['minimum_slack'] < -1e-8 for r in candidates),published_user_requirements_failed=sum(not r['published']['eligible'] for r in candidates),target_user_requirements_failed=sum(not r['target']['eligible'] for r in candidates),actual_user_rule_but_failed_registered_fit_gate=[compact(r) for r in candidates if r['published']['eligible'] and r['target']['eligible'] and not r['valid']],counts_may_overlap=True,no_override_of_registered_selector=True)
    audit_path=ROOT/'runs/independent_audit.json'
    if not audit_path.exists():audit_path=ROOT/'runs/development_audit.json'
    if audit_path.exists():
        audit=read(audit_path);assert audit['passed'] and audit['frozen_sha256']==sha(ROOT/'runs/frozen.json')
        summary['native_experts_development']=[compact(r) for r in audit['native_reports']]
        summary['evidence_sha256'][audit_path.relative_to(ROOT).as_posix()]=sha(audit_path)
    confirmation=ROOT/'runs/confirmation.json'
    if not frozen['selected']:
        assert not confirmation.exists();summary['conclusion']='No DEV candidate meets the preregistered dual-reference retention rule; no CONF/final inference or upgrade.'
    elif confirmation.exists():
        report=read(confirmation);assert report['frozen_sha256']==sha(ROOT/'runs/frozen.json')
        assert [r['name'] for r in report['candidates']]==summary['frozen_order']
        retained=next((r for r in report['candidates'] if r['qualifies_upgrade']),None)
        summary.update(status='confirmation_completed',upgrade=retained is not None,one_percent_goal=bool(retained and retained['one_percent_met']),retained_name=retained['name'] if retained else None,confirmation_results=[compact(r,'all') for r in report['candidates']],conclusion='First ALL6-qualified candidate in fixed DEV order retained.' if retained else 'All frozen candidates failed ALL6 requirements; published default remains unchanged.')
        summary['evidence_sha256']['runs/confirmation.json']=sha(confirmation)
    (ROOT/'runs/delivery_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ['status','upgrade','one_percent_goal','development_eligible','frozen_order']},ensure_ascii=False))
if __name__=='__main__':main()
