"""One fixed complementary combination per track; no coefficient search."""
from common import *

ORIGINS=[576,720,864,1008,1152,1439,1728]

def main():
    d=Data();out=RUN/'complementary_fusion_20261101'
    components=(['calendar_shrinkage_20261101/latest','load_gated_ablation_20261101/toto_low_load']
        if TRACK=='cell30' else ['toto25b_fixed_20261101/fixed_weight_0.1','load_gated_ablation_20261101/cross_track_high_load'])
    write(out/'registration.json',dict(source=sha(__file__),components=components,
        rule='base + sum(component - base)',coefficient_search=False,
        exposed_history=True,post_diagnostic_exploration=True))
    scores=[];refs=[]
    for o in ORIGINS:
        b=np.load(RUN/'reference_recovery_20261101'/f'latest_{o}.npy')
        p=np.maximum(b+sum(np.load(RUN/c/f'prediction_{o}.npy')-b for c in components),0)
        np.save(out/f'prediction_{o}.npy',p)
        if o<1728:scores.append(evaluate(d,o,p));refs.append(evaluate(d,o,b))
    r=compare(scores,refs);valid=qualifies(r,6)
    replay=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close']
    report=dict(comparison=r,qualifies_vs_rebuilt=valid,reference_reproduced=replay,
        qualifies_historical=valid and replay,goal_1pct=valid and replay and r['gain_percent']>=1,
        warning='Exploratory exposed history. Grid reference is rebuilt and differs from the original submission. No official accuracy claim.')
    write(out/'result.json',report)
    if valid:
        label='candidate' if replay else 'rebuilt_reference_research_candidate'
        csv(d,p,out/f'{TRACK}_complementary_{label}.csv')
    print('COMPLEMENTARY',TRACK,report,flush=True)

if __name__=='__main__':main()
