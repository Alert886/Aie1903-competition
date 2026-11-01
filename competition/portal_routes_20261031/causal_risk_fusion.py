"""Two fixed follow-ups to the uncertainty-shrunk quantile expert.

Weight 0.25 is the existing fusion budget, not optimized against portal scores.
The online policy fits only observations strictly preceding each forecast origin.
"""
from common import *
from sequential_fusion import fit
from quantile_risk_round import correction

ORIGINS=[576,720,864,1008,1152,1439,1728]

def main():
    d=Data();out=RUN/'causal_risk_fusion_20261101'
    reg=dict(source=sha(__file__),decision_source=sha(ROOT/'quantile_risk_round.py'),
        policies=['fixed_budget_025','past_visible_budget_025'],budget=.25,
        cell_calendar=True,exposed_history=True,selection='Follow-up after inspecting quantile ablations; not an independent test',
        official_scores_used_in_fitting=False)
    path=out/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    bases={o:np.load(RUN/'reference_recovery_20261101'/f'latest_{o}.npy') for o in ORIGINS}
    deltas={o:correction(bases[o],np.load(RUN/'toto25b_fixed_20261101'/f'quantiles_{o}.npy'),'uncertainty_shrink')/.1 for o in ORIGINS}
    anchors={o:np.load(RUN/'calendar_shrinkage_20261101/latest'/f'prediction_{o}.npy') if TRACK=='cell30' else bases[o] for o in ORIGINS}
    refs=[evaluate(d,o,bases[o]) for o in ORIGINS[:-1]];rows=[]
    for policy in reg['policies']:
        folder=out/policy;folder.mkdir(exist_ok=True);scores=[];records=[]
        for o in ORIGINS:
            old=[s for s in ORIGINS if s<o]
            if policy=='fixed_budget_025':alpha=.25;info=dict(fitted=False)
            elif not old:alpha=0.;info=dict(fitted=False,max_label=None)
            else:
                y=[];b=[];z=[];timestamps=[];leads=[]
                for s in old:
                    n=min(289,o-s);y.append(d.values[s:s+n]);b.append(anchors[s][:n]);z.append(deltas[s][:n,...,None])
                    timestamps.extend(range(s,s+n));leads.extend(range(n))
                ts=np.array(timestamps);unique,counts=np.unique(ts,return_counts=True);weights=1/counts[np.searchsorted(unique,ts)]
                beta,solver=fit(np.concatenate(y),np.concatenate(b),np.concatenate(z),weights)
                alpha=float(beta[0]);info=dict(fitted=True,max_label=int(ts.max()),**solver)
                assert ts.max()<o
            change=alpha*deltas[o]
            if policy=='past_visible_budget_025' and old:change[~np.isin(np.arange(289),leads)]=0
            p=np.maximum(anchors[o]+change,0);np.save(folder/f'prediction_{o}.npy',p)
            records.append(dict(origin=o,weight=alpha,**info))
            if o<1728:scores.append(evaluate(d,o,p))
        r=compare(scores,refs);valid=qualifies(r,6)
        replay=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close']
        row=dict(policy=policy,comparison=r,records=records,qualifies_vs_rebuilt=valid,
            reference_reproduced=replay,qualifies_historical=valid and replay,goal_1pct=valid and replay and r['gain_percent']>=1)
        if valid:csv(d,p,folder/f'{TRACK}_{policy}_research.csv')
        rows.append(row);print('CAUSAL_RISK',TRACK,row,flush=True)
    write(out/'result.json',dict(rows=rows,exposed_history=True))

if __name__=='__main__':main()
