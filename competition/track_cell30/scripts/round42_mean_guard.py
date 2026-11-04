"""Re-run the registered gates after removing the constant-worst-risk impasse."""
import numpy as np
import pandas as pd
from round42_midrange import OUT as FIRST,DATA,ALL,ORIGINS,H,METRICS,metrics,flow_scores,design,predict,historic_q75,METHODS
from round42_distribution import distribution_design,history_masses
from round33_protocol import write,read,sha
from round41_fit import at_quantile

OUT=FIRST/'mean_objective_followup'

def main():
    assert not (OUT/'results.json').exists(),'Do not tune again on these scored windows'
    methods=METHODS+('distribution_gate','distribution_history')
    write(OUT/'plan.json',dict(methods=list(methods),change='mean of five normalized protected risks, instead of maximum; unchanged per-day no-regression constraints, bounds and L2',
        regression_test='constant high-risk toy: worst stays at beta0; mean improves middle with high predictions identical',
        origins=list(ORIGINS),sunday_read=False,automatic_submission=False,
        limitation='same reused weekday development windows; this is an objective-design repair, not independent confirmation'))
    y=pd.read_csv(DATA).iloc[:,1:].to_numpy(float);t={};l={};qs={};levels={};hist={};hq={}
    for o in ALL:
        t[o]=np.load(FIRST/f'predictions/Timestral/prediction_{o}.npy');l[o]=np.load(FIRST/f'predictions/pure_LSTM/prediction_{o}.npy')
        qs[o]=np.load(FIRST/f'experts/timestral/{o}/quantiles.npy');levels[o]=np.array(read(FIRST/f'experts/timestral/{o}/complete.json')['levels'])
        hist[o]=history_masses(y,o);hq[o]=historic_q75(y,o)
    pool={};records={}
    for method in methods:
        if method.startswith('distribution_'):ds={o:distribution_design(t[o],l[o],qs[o],levels[o],*hist[o],method) for o in ALL}
        else:ds={o:design(t[o],l[o],at_quantile(qs[o],levels[o],.75),hq[o],method) for o in ALL}
        pool[method]={}
        for o in ALL:pool[method][o],records[f'{method}_{o}']=predict(y,o,t,ds,objective_kind='mean')
        print('FITTED_MEAN',method,flush=True)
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
        caveat='same weekday windows reused after objective correction; not an independent confirmation'))
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
