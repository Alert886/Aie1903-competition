"""Two fixed prediction-only gates after diagnosing conflicting metric movements.

Exploratory ablations: thresholds are official metric thresholds, not searched.
No hidden-test feedback or future truth is used to compute a gate.
"""
from common import *

ORIGINS=[576,720,864,1008,1152,1439,1728]

def main():
    d=Data();out=RUN/'load_gated_ablation_20261101'
    write(out/'registration.json',dict(source=sha(__file__),exposed_history=True,
        policies=['toto_low_load','cross_track_high_load'],coefficient_search=False,
        thresholds=list(THRESHOLDS),rationale='Suppress Toto peak changes; suppress cross-track near-zero changes.'))
    rows=[]
    for policy in ['toto_low_load','cross_track_high_load']:
        folder=out/policy;folder.mkdir(exist_ok=True);scores=[];refs=[]
        for o in ORIGINS:
            b=np.load(RUN/'reference_recovery_20261101'/f'latest_{o}.npy')
            if policy=='toto_low_load':
                e=np.load(RUN/'toto25b_fixed_20261101'/f'point_{o}.npy')
                gate=1/(1+(b/THRESHOLDS[1])**2)
                p=b+.1*gate*np.clip(e-b,-.25*b,.25*b)
            else:
                e=np.load(RUN/'cross_track_shrinkage_20261101'/f'prediction_{o}.npy')
                gate=b/(b+THRESHOLDS[0])
                p=np.maximum(np.expm1(np.log1p(b)+gate*(np.log1p(e)-np.log1p(b))),0)
            np.save(folder/f'prediction_{o}.npy',p)
            if o<1728:scores.append(evaluate(d,o,p));refs.append(evaluate(d,o,b))
        r=compare(scores,refs)
        replay=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close']
        accepted=qualifies(r,6) and replay
        if accepted:csv(d,p,folder/f'{TRACK}_{policy}_candidate.csv')
        rows.append(dict(policy=policy,comparison=r,reference_reproduced=replay,
            qualifies_historical=accepted,goal_1pct=accepted and r['gain_percent']>=1))
        print('LOAD_GATE',TRACK,rows[-1],flush=True)
    write(out/'result.json',dict(rows=rows,warning='Exploratory historical checks, not independent validation.'))

if __name__=='__main__':main()
