"""Collect completed evidence without refitting or selecting on confirmation."""
from pathlib import Path
import json
from audit_fusion import sha, read

ROOT=Path(__file__).resolve().parent
P=ROOT.parent

def main():
    old=read(P/'innovation_20261018/round_summary.json')
    fusion=read(P/'fusion_refine_20261018/runs/confirmation.json')
    pure=read(P/'lstm_refine_20261018/runs/cache_confirmation.json')
    ssl=read(P/'lstm_refine_20261018/runs/ssl_confirmation.json')
    scale=read(P/'foundation_toto_scale_20261018/runs/frozen.json')
    assert not scale['selected'], 'Update delivery logic explicitly if scale retained a candidate'
    audits={name:ROOT/f'{name}_independent_audit.json' for name in ['fusion','pure','scale']}
    for file in audits.values():assert read(file)['passed']
    result=dict(
        fixed_target=old['reference'],stable_recommended=old['recommended'],
        stable_gain_percent=old['six_fold_gain_percent'],
        stable_initial_aligned_gain_percent=old['initial_aligned_gain_percent'],
        stable_metric_gains=old['metrics'],stable_default_changed=False,
        one_percent_target_reached=False,
        hybrid_research_candidates=[dict(name=r['name'],original_target=r['target']['all'],
                                         published_reference=r['published']['all']) for r in fusion['candidates']],
        pure_retained=[dict(id=r['id'],**r['comparisons']) for r in pure],
        new_training=[dict(name=r['name'],**r['comparisons']) for r in ssl if r['seed']=='equal_average'],
        empty_dev_freezes=['branch_transfer_20261018','quantile_decision_20261018','foundation_toto_scale_20261018'],
        audits={k:dict(path=v.relative_to(P).as_posix(),sha256=sha(v)) for k,v in audits.items()},
        post_confirmation_exploration=True,independent_blind_validation=False,
        automatic_competition_submission=False,next_directions_not_evaluated_here=['t0-gamma','Sundial'])
    (ROOT/'round_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print('SUMMARY_READY_DEFAULT_UNCHANGED',result['stable_gain_percent'])

if __name__=='__main__':main()
