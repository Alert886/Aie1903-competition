"""Fixed distribution-aware expert decisions prompted by aggregate score tradeoffs.

Does not read portal scores or hidden labels. All historical checks are exposed.
"""
from common import *

ORIGINS=[576,720,864,1008,1152,1439,1728]
POLICIES=['load_quantile','uncertainty_shrink','smooth_innovation']

def correction(base,quantiles,policy):
    # Higher predicted loads trade absolute-error risk against relative error.
    high=base/(base+THRESHOLDS[1])
    level=.35+.20*high
    pos=np.clip(level*10-1,0,7.999999);lo=pos.astype(int);fraction=pos-lo
    q0=np.take_along_axis(quantiles,lo[None],axis=0)[0]
    q1=np.take_along_axis(quantiles,(lo+1)[None],axis=0)[0]
    expert=q0+fraction*(q1-q0)
    delta=np.clip(expert-base,-.25*base,.25*base)
    if policy=='uncertainty_shrink':
        spread=np.maximum(quantiles[6]-quantiles[2],0)
        delta=delta/(1+spread/np.maximum(base,THRESHOLDS[0]))
    if policy=='smooth_innovation':
        padded=np.pad(delta,((6,6),(0,0)),mode='edge')
        cumulative=np.concatenate([np.zeros_like(padded[:1]),np.cumsum(padded,axis=0)])
        delta=(cumulative[13:]-cumulative[:-13])/13
        delta=np.clip(delta,-.25*base,.25*base)
    return .1*delta

def main():
    d=Data();out=RUN/'quantile_risk_20261101'
    registry=dict(source=sha(__file__),policies=POLICIES,quantile_range=[.35,.55],
        expert_weight=.1,clip=.25,smoothing=13,exposed_history=True,
        inference_features='own base forecast and native expert quantiles only',
        data=d.fingerprint,official_scores_used_in_fitting=False)
    path=out/'registration.json'
    if path.exists():assert read(path)==registry
    else:write(path,registry)
    rows=[]
    for policy in POLICIES:
        folder=out/policy;folder.mkdir(exist_ok=True);scores=[];refs=[]
        for o in ORIGINS:
            base=np.load(RUN/'reference_recovery_20261101'/f'latest_{o}.npy')
            q=np.load(RUN/'toto25b_fixed_20261101'/f'quantiles_{o}.npy')
            assert q.shape==(9,289,CELLS) and np.isfinite(q).all()
            p=np.maximum(base+correction(base,q,policy),0)
            np.save(folder/f'prediction_{o}.npy',p)
            if o<1728:scores.append(evaluate(d,o,p));refs.append(evaluate(d,o,base))
        result=compare(scores,refs)
        exact=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close']
        valid=qualifies(result,6)
        row=dict(policy=policy,comparison=result,qualifies_vs_rebuilt=valid,
            reference_reproduced=exact,qualifies_historical=valid and exact,
            goal_1pct=valid and exact and result['gain_percent']>=1)
        if valid:csv(d,p,folder/f'{TRACK}_{policy}_research.csv')
        rows.append(row);print('QUANTILE_RISK',TRACK,row,flush=True)
    write(out/'result.json',dict(rows=rows,exposed_history=True))

if __name__=='__main__':main()
