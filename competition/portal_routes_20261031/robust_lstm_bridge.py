"""Test whether pure LSTMs add value to the retained distribution decisions."""
from common import *
from sequential_fusion import fit

ORIGINS=[576,720,864,1008,1152,1439,1728]
MEMBERS=['control_500','sam_500','window_risk_500']

def main():
    d=Data();out=RUN/'robust_lstm_bridge_20261101'
    reg=dict(source=sha(__file__),members=MEMBERS,seeds=[42,1903],residual_clip=.25,
        cap=.25,L2=.1,weights='past visible errors only, no per-cell parameters',exposed_history=True)
    path=out/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    bases={o:np.load(RUN/'paired_decision_20261101'/f'prediction_{o}.npy') for o in ORIGINS}
    deltas={o:np.stack([np.clip(np.load(RUN/'robust_lstm_20261101/ensemble'/m/f'pure_{o}.npy')-bases[o],-.25*bases[o],.25*bases[o]) for m in MEMBERS],axis=-1) for o in ORIGINS}
    scores=[];parent_scores=[];original_scores=[];records=[]
    for o in ORIGINS:
        old=[s for s in ORIGINS if s<o]
        if not old:p=bases[o];info=dict(weights=[0.]*3,max_label=None)
        else:
            yy=[];bb=[];zz=[];times=[];leads=[]
            for s in old:
                n=min(289,o-s);yy.append(d.values[s:s+n]);bb.append(bases[s][:n]);zz.append(deltas[s][:n])
                times.extend(range(s,s+n));leads.extend(range(n))
            ts=np.array(times);unique,counts=np.unique(ts,return_counts=True);w=1/counts[np.searchsorted(unique,ts)]
            beta,solver=fit(np.concatenate(yy),np.concatenate(bb),np.concatenate(zz),w)
            change=deltas[o]@beta;change[~np.isin(np.arange(289),leads)]=0
            p=bases[o]+change;info=dict(weights=beta.tolist(),max_label=int(ts.max()),**solver)
            assert ts.max()<o
        np.save(out/f'prediction_{o}.npy',p);records.append(dict(origin=o,**info))
        if o<1728:
            scores.append(evaluate(d,o,p));parent_scores.append(evaluate(d,o,bases[o]))
            original_scores.append(evaluate(d,o,np.load(RUN/'reference_recovery_20261101'/f'latest_{o}.npy')))
    vs_parent=compare(scores,parent_scores);vs_original=compare(scores,original_scores)
    valid=qualifies(vs_parent,6) and qualifies(vs_original,6)
    write(out/'result.json',dict(vs_parent=vs_parent,vs_original=vs_original,records=records,
        adopt_vs_parent=valid,reference_reproduced=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close'],
        warning='A positive gain against the old baseline alone is insufficient to replace the retained parent.'))
    if valid:csv(d,p,out/f'{TRACK}_robust_lstm_bridge_research.csv')
    print('LSTM_BRIDGE',TRACK,'vs parent',vs_parent,'vs original',vs_original,'ADOPT',valid,flush=True)

if __name__=='__main__':main()
