"""Aggregate independently audited fixed results without fitting or reselection."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;P=R.parent

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    sources=['structure_round_20261018/round_protocol_v3.json','structure_round_20261018/global_frozen.json',
        'structure_round_20261018/pure_independent_audit.json','foundation_gate_20261018/runs/confirmation.json',
        'innovation_20261018/cumulative_gate_comparison.json','lstm_flatness_20261018/runs/all_dev_results.json',
        'lstm_flatness_20261018/runs/frozen.json','lstm_flatness_20261018/runs/budget.json','lstm_flatness_20261018/runs/audit_cuda.json',
        'lstm_flatness_seeds_20261018/protocol.json','lstm_flatness_seeds_20261018/runs/registration.json',
        'lstm_flatness_seeds_20261018/runs/all_dev_results.json','lstm_flatness_seeds_20261018/runs/frozen.json',
        'lstm_flatness_seeds_20261018/runs/budget.json','lstm_flatness_seeds_20261018/delivery_manifest.json',
        'structure_round_20261018/seed_average_independent_audit.json']
    protocol=read(R/'round_protocol_v3.json');global_frozen=read(R/'global_frozen.json')
    assert global_frozen['round_protocol_sha256']==sha(R/'round_protocol_v3.json')
    assert read(R/'pure_independent_audit.json')['passed']
    assert read(R/'seed_average_independent_audit.json')['passed']
    seed_results=read(P/'lstm_flatness_seeds_20261018/runs/all_dev_results.json')
    seed_freeze=read(P/'lstm_flatness_seeds_20261018/runs/frozen.json')
    stable=read(P/'foundation_gate_20261018/runs/confirmation.json')['candidates'][0]
    pure=read(P/'lstm_flatness_20261018/runs/all_dev_results.json');assert not read(P/'lstm_flatness_20261018/runs/frozen.json')['candidates']
    best_pure=max([r for r in pure if not r['diagnostic_only']],key=lambda r:r['comparisons']['bestpure']['mean_gain_percent'])
    branches={};lookup={}
    for folder,digest in protocol['hybrid_protocol_sha256'].items():
        assert sha(P/folder/'protocol.json')==digest
        assert sha(P/folder/'runs/frozen.json')==global_frozen['branch_frozen_sha256'][folder]
        if folder in ['difference_actual_four_20261018','tabicl_actual_four_20261018']:
            paths=[folder+'/protocol.json',folder+'/runs/frozen.json',folder+'/runs/independent_audit.json']
            dev=dict(candidates=[read(P/paths[0])['proposal']],controls=[]);frozen=read(P/paths[1]);audit=read(P/paths[2])
        else:
            paths=[folder+'/protocol.json',folder+'/source_registration.json',folder+'/runs/development.json',folder+'/runs/frozen.json',folder+'/runs/independent_audit.json']
            dev=read(P/paths[2]);frozen=read(P/paths[3]);audit=read(P/paths[4])
        sources+=paths;assert audit['passed'] and not audit.get('confirmation_pending')
        conf=[]
        if frozen['selected']:
            sources.append(folder+'/runs/confirmation.json');conf=read(P/sources[-1])['candidates']
            assert [r['name'] for r in conf]==[r['name'] for r in frozen['selected']]
            for r in conf:lookup[(folder,r['name'])]=r
        else:assert not (P/folder/'runs/confirmation.json').exists()
        branches[folder]=dict(candidates=len(dev['candidates']),controls=len(dev['controls']),selected=[r['name'] for r in frozen['selected']],
            best_DEV=max(dev['candidates'],key=lambda r:r['published']['mean_gain_percent']),confirmation=conf)
    retained=None
    for entry in global_frozen['ordered_candidates']:
        row=lookup[(entry['folder'],entry['name'])]
        if row['qualifies_upgrade']:
            retained=dict(folder=entry['folder'],candidate=row);break
    out=dict(status='completed_upgrade_selected' if retained else 'completed_no_upgrade',
        fixed_target='accuracy_seed_next/runs/objective_blend/equal_average',published_reference='foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',
        one_percent_met=bool(retained and retained['candidate']['one_percent_met']),default_changed=bool(retained),
        recommended_candidate=retained['candidate']['name'] if retained else stable['name'],retained_upgrade=retained,
        acceptance='At least four average metrics improve, overall mean falls, majority of windows improve, worst fold/metric regression <=2%, ratio tolerance1e-8. Five metric improvements preferred.',
        stable=dict(all=stable['all'],direct_initial_comparison=read(P/'innovation_20261018/cumulative_gate_comparison.json'),official_csv=stable['csv']),
        pure_flatness=dict(candidates=36,diagnostic_controls=4,best_DEV=best_pure,selected=[],gpu_budget=read(P/'lstm_flatness_20261018/runs/budget.json'),gpu_audit=dict(prediction_count=read(P/'lstm_flatness_20261018/runs/audit_cuda.json')['prediction_count'],reload_max_error=max(r['max_abs_reload_error'] for r in read(P/'lstm_flatness_20261018/runs/audit_cuda.json')['checks']))),
        pure_seed_average=dict(candidates=1,diagnostic_controls=1,results=seed_results,
            selected=[r['id'] for r in seed_freeze['candidates']],development_only=seed_freeze['development_only'],
            gpu_budget=read(P/'lstm_flatness_seeds_20261018/runs/budget.json'),hybrid_selection=False),
        hybrid_branches=branches,historical_exploratory=True,independent_blind_validation=False,competition_submitted=False,
        source_sha256={name:sha(P/name) for name in sources},builder_sha256=sha(Path(__file__)))
    (R/'round_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('ROUND_SUMMARY',out['status'],out['recommended_candidate'],out['one_percent_met'])

if __name__=='__main__':main()
