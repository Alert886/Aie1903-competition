"""One fixed complementary pairing per track, no weight search."""
from common import *

ORIGINS=[576,720,864,1008,1152,1439,1728]

def main():
    d=Data();out=RUN/'paired_decision_20261101'
    reg=dict(source=sha(__file__),exposed_history=True,
        cell_rule='distribution decision + fixed calendar residual',
        grid_rule='equal average of distribution decision and uncertainty-quantile decision',
        rationale='Balance metric-specific point decisions while keeping expert budget fixed',
        coefficient_search=False,official_scores_used_in_fitting=False)
    path=out/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    scores=[];refs=[]
    for o in ORIGINS:
        b=np.load(RUN/'reference_recovery_20261101'/f'latest_{o}.npy')
        a=np.load(RUN/'distribution_decision_20261101'/f'prediction_{o}.npy')
        if TRACK=='cell30':
            c=np.load(RUN/'calendar_shrinkage_20261101/latest'/f'prediction_{o}.npy')
            p=np.maximum(a+c-b,0)
        else:
            c=np.load(RUN/'causal_risk_fusion_20261101/fixed_budget_025'/f'prediction_{o}.npy')
            p=.5*(a+c)
        np.save(out/f'prediction_{o}.npy',p)
        if o<1728:scores.append(evaluate(d,o,p));refs.append(evaluate(d,o,b))
    r=compare(scores,refs);valid=qualifies(r,6)
    replay=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close']
    write(out/'result.json',dict(comparison=r,qualifies_vs_rebuilt=valid,reference_reproduced=replay,
        qualifies_historical=valid and replay,goal_1pct=valid and replay and r['gain_percent']>=1,
        warning='Previously exposed historical intervals; not an official score gain.'))
    if valid:csv(d,p,out/f'{TRACK}_paired_decision_research.csv')
    print('PAIRED_DECISION',TRACK,r,flush=True)

if __name__=='__main__':main()
