"""Read-only result aggregation; no fitting, selection or GPU work."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
P=ROOT.parent

def read(name):return json.loads((P/name).read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    sources=['foundation_gate_20261018/runs/confirmation.json',
        'innovation_20261018/cumulative_gate_comparison.json',
        'foundation_timemoe_20261018/delivery_summary.json',
        'sundial_decision_20261018/runs/development.json',
        'sundial_decision_20261018/runs/frozen.json',
        'strict_four_20261018/runs/confirmation.json',
        'signed_sundial_20261018/runs/confirmation.json',
        'lstm_mixup_20261018/runs/all_dev_results.json',
        'lstm_mixup_20261018/runs/frozen.json',
        'distribution_20261018/timemoe_independent_audit.json',
        'distribution_20261018/pure_independent_audit.json',
        'distribution_20261018/signed_independent_audit.json',
        'distribution_20261018/signed_samples_independent_audit.json']
    gate=read(sources[0])['candidates'][0]
    t=read(sources[2]);risk=read(sources[3]);strict=read(sources[5]);signed=read(sources[6]);pure=read(sources[7])
    assert not t['selected'] and not read(sources[4])['selected'] and not read(sources[8])['candidates']
    assert all(not r['qualifies_upgrade'] for r in strict['candidates']+signed['candidates'])
    assert all(read(s)['passed'] for s in sources[-4:])
    def compact(r):
        return dict(name=r['name'],target=r['target']['all'],published=r['published']['all'],
            published_development=r['published']['development'],published_confirmation=r['published']['confirmation'],
            qualifies_upgrade=r['qualifies_upgrade'])
    best_pure=max(pure,key=lambda r:r['comparisons']['bestpure']['mean_gain_percent'])
    best_risk=max(risk['candidates'],key=lambda r:r['published']['mean_gain_percent'])
    out=dict(status='completed_no_upgrade',fixed_target='accuracy_seed_next/runs/objective_blend/equal_average',
        published_reference='foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',
        one_percent_met=False,recommended_candidate=gate['name'],default_changed=False,
        acceptance='At least four mean metrics improve; overall mean improves; majority of windows improve; worst fold/metric deterioration <=2%; ratio tolerance1e-8.',
        stable=dict(all=gate['all'],direct_initial_comparison=read(sources[1]),official_csv=gate['csv']),
        timemoe=dict(experts=8,expert_fits=48,controls=6,selected=[],
            best_native=max(t['native_DEV'],key=lambda r:r['published']['mean_gain_percent'])),
        risk_decoding=dict(experts=8,expert_fits=48,controls=6,selected=[],best_DEV=best_risk),
        strict_four=[compact(r) for r in strict['candidates']],
        signed_sundial=[compact(r) for r in signed['candidates']],
        pure_mixup=dict(candidates=len(pure),weights=108,selected=[],best_DEV=best_pure,
            gpu_budget=read('lstm_mixup_20261018/runs/budget.json')),
        historical_exploratory=True,independent_blind_validation=False,competition_submitted=False,
        source_sha256={name:sha(P/name) for name in sources},builder_sha256=sha(Path(__file__)))
    (ROOT/'round_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('SUMMARY_COMPLETE_NO_UPGRADE',gate['all']['mean_gain_percent'])
if __name__=='__main__':main()
