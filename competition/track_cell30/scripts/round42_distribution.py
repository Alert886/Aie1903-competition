"""Second registered weekday-only experiment: traffic-band membership uncertainty.

Motivated by R42 weekday diagnostics, so these are development results, not a
new independent test. Sunday is never loaded. No new expert training/search.
"""
import numpy as np
import pandas as pd
from round42_midrange import OUT as FIRST,DATA,ALL,ORIGINS,H,METRICS,metrics,flow_scores,design,predict
from round33_protocol import write,read,sha
from round41_fit import at_quantile

OUT=FIRST/'distribution_followup'
METHODS=('distribution_gate','distribution_history')

def masses(q,levels):
    edges=np.r_[0,(levels[:-1]+levels[1:])/2,1]
    weights=np.diff(edges)[:,None,None]
    mid=np.sum(weights*((q>=3e5)&(q<1e6)),axis=0)
    high=np.sum(weights*(q>=1e6),axis=0)
    return mid,high

def history_masses(y,o):
    phase=np.arange(o)%288;mid=[];high=[]
    for c in np.arange(o,o+H)%288:
        samples=y[:o][phase==c]
        mid.append(((samples>=3e5)&(samples<1e6)).mean(0));high.append((samples>=1e6).mean(0))
    return np.stack(mid),np.stack(high)

def distribution_design(t,l,q,levels,hmid,hhigh,method):
    mid,high=masses(q,levels)
    if method=='distribution_history':mid=.5*(mid+hmid);high=np.sqrt(high*hhigh)
    original=design(t,l,t,t,'high_only_learned')[...,0]
    q25=at_quantile(q,levels,.25)
    lower=np.minimum(.1*t,np.maximum(t-q25,0))
    return np.stack([original*high,-lower*mid/1e6],axis=-1)

def main():
    assert not (OUT/'results.json').exists(),'No post-score repeat search'
    write(OUT/'plan.json',dict(methods=list(METHODS),motivated_by='R42 weekday OOF midpoint misclassification, not new Sunday scoring',
        fixed_design='quantile-cell probability mass; high LSTM gate times high mass; mid downshift bounded by both q25 gap and 10% of median',
        history_variant='mid mass equals arithmetic mean of quantile and prefix clock empirical masses; high mass geometric mean',
        fitting='same R42 two coefficients, bounds, five cell groups, five protected risks and L2 .01',
        evaluation='same three weekday blocks, reused development data; no independent confirmation',
        promotion='same R42 criteria vs Timestral',sunday_read=False,automatic_submission=False))
    y=pd.read_csv(DATA).iloc[:,1:].to_numpy(float);t={};l={};qs={};levels={};hist={}
    for o in ALL:
        t[o]=np.load(FIRST/f'predictions/Timestral/prediction_{o}.npy');l[o]=np.load(FIRST/f'predictions/pure_LSTM/prediction_{o}.npy')
        qs[o]=np.load(FIRST/f'experts/timestral/{o}/quantiles.npy');levels[o]=np.array(read(FIRST/f'experts/timestral/{o}/complete.json')['levels'])
        hist[o]=history_masses(y,o)
    pool={};records={}
    for method in METHODS:
        ds={o:distribution_design(t[o],l[o],qs[o],levels[o],*hist[o],method) for o in ALL}
        pool[method]={}
        for o in ALL:pool[method][o],records[f'{method}_{o}']=predict(y,o,t,ds)
        print('FITTED',method,flush=True)
    write(OUT/'models.json',records)
    for name,ps in pool.items():
        path=OUT/'predictions'/name;path.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(path/f'prediction_{o}.npy',p)
    yy=np.concatenate([y[o:o+H] for o in ORIGINS]);bb=np.concatenate([t[o] for o in ORIGINS]);ref=metrics(yy,bb);rf=flow_scores(yy,bb)
    rows=[];folds=[]
    for name,ps in pool.items():
        pp=np.concatenate([ps[o] for o in ORIGINS]);score=metrics(yy,pp);flow=flow_scores(yy,pp);mw=dw=0
        for o in ORIGINS:
            actual=y[o:o+H];a=metrics(actual,ps[o]);b=metrics(actual,t[o]);f=flow_scores(actual,ps[o]);bf=flow_scores(actual,t[o])
            mw+=f['middle_MAE']<bf['middle_MAE']-1e-8;dw+=np.mean(a/b)<1-1e-10
            folds.append(dict(model=name,origin=o,**dict(zip(METRICS,a)),**f))
        wins=int((score<ref-1e-8).sum());protected=bool(np.all(score[:2]<=ref[:2]+1e-8) and flow['high_MAE']<=rf['high_MAE']+1e-8 and flow['high_RMSE']<=rf['high_RMSE']+1e-8)
        qualifies=bool(wins>=4 and protected and mw>=2 and dw>=2)
        rows.append(dict(model=name,**dict(zip(METRICS,score)),**flow,metric_wins=wins,middle_day_wins=int(mw),mean_five_day_wins=int(dw),qualified=qualifies))
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False);pd.DataFrame(folds).to_csv(OUT/'per_day.csv',index=False)
    write(OUT/'results.json',dict(rows=rows,no_sunday_evaluation=True,no_submission=True,source_sha256=sha(__file__),
        caveat='hypothesis adjusted using R42 weekday diagnostics; reused development windows'))
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
