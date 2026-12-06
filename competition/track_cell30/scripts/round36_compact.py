"""Second registered batch: sign-separated compact experts and constrained MAPE."""
import numpy as np
import pandas as pd
from round36_robust import inputs,basis,fit,EXPERTS,CAP,REG
from round33_protocol import ROOT,ALL,OUTER,H,METRICS,data,evaluate,mature_origins,assert_separate,read,write,sha

OUT=ROOT.parent/'round36b_cell30_compact_20261103'
METHODS=['compact_worst','compact_mape','stable_flow_mape']


def views(base,ex,method):
    if method=='stable_flow_mape':return ex[...,:-1].copy()
    med=[i for i,n in enumerate(EXPERTS) if n not in ['early_rebuilt','R34_forward'] and not n.endswith('integral')]
    means=[EXPERTS.index(n) for n in ['timestral_raw_uni_clock_integral','t0gamma_raw_uni_clock_integral']]
    lower=np.minimum(base,np.median(ex[...,med],axis=-1))
    upper=np.maximum(base,np.median(ex[...,means],axis=-1))
    return np.stack([lower,upper,ex[...,EXPERTS.index('early_rebuilt')]],axis=-1)


def gate(y,o,base,experts,method):
    mature=mature_origins(o);assert_separate(mature,[o])
    if not mature:return base[o].copy(),dict(origin=o,training_origins=[],groups=[])
    vv={s:views(base[s],experts[s],method) for s in mature+[o]}
    bs={s:basis(base[s],vv[s],'flow_safe') for s in mature+[o]}
    pred=base[o].copy();groups=[]
    for fold in range(5):
        val=np.arange(30)%5==fold;tr=~val
        blocks=[(y[s:s+H,tr].ravel()/1e6,base[s][:,tr].ravel()/1e6,
                 bs[s][:,tr].reshape(-1,bs[s].shape[-1])) for s in mature]
        model=fit(blocks,'flow_worst_day' if method=='compact_worst' else 'flow_safe',vv[o].shape[-1],
                  criterion='balanced' if method=='compact_worst' else 'mape')
        pred[:,val]+=1e6*(bs[o][:,val]@np.array(model['weights']))
        groups.append(dict(excluded_cells=np.flatnonzero(val).tolist(),model=model))
    assert np.isfinite(pred).all() and (pred>=0).all()
    assert np.max(abs(pred-base[o])/np.maximum(base[o],1e-8))<=CAP+1e-7
    return pred,dict(origin=o,training_origins=mature,last_label=max(mature)+H-1,groups=groups)


def main():
    OUT.mkdir(exist_ok=True);y,_,template=data();early,base,experts=inputs()
    plan=dict(methods=METHODS,primary='compact_worst',cap=CAP,l2=REG,outer=list(OUTER),
              compact_directions=['negative part of median of median experts','positive part of median of two quantile-integral experts','early reconstructed reference'],
              parameters_per_group={'compact':9,'stable_flow_mape':33},
              constraints='all three metrics no worse on every mature training block; convex weights in each predicted-flow band',
              stability='remove adaptive R34 recipe; five excluded destination cell groups; same disjoint mature windows',
              batch='registered after R36 diagnostics; historical exploration, not a fresh holdout',submission=False)
    if (OUT/'plan.json').exists():assert read(OUT/'plan.json')==plan
    else:write(OUT/'plan.json',plan)
    results={};rows=[];folds=[]
    for method in METHODS:
        folder=OUT/method;folder.mkdir(exist_ok=True);ps={}
        for o in ALL:
            ps[o],rec=gate(y,o,base,experts,method)
            np.save(folder/f'prediction_{o}.npy',ps[o]);write(folder/f'model_{o}.json',rec)
            print('COMPLETE',method,o,flush=True)
        a=evaluate(y,ps,base);b=evaluate(y,ps,early)
        results[method]=dict(vs_R30=a,vs_early=b)
        rows.append(dict(method=method,**a['pooled_metrics'],**{f'gain_{k}_pct':v for k,v in a['pooled_gains'].items()},dual_wins=a['both_metric_fold_wins']))
        for i,o in enumerate(OUTER):folds.append(dict(method=method,origin=o,**dict(zip(METRICS,a['scores'][i])),
            **{f'gain_{k}_pct':v for k,v in zip(METRICS,a['fold_gains'][i])}))
        frame=template.copy();frame.iloc[:,1:]=ps[1728]
        frame.to_csv(OUT/f'cell30_R36B_{method}_RESEARCH.csv',index=False,float_format='%.10f')
        write(OUT/'results.json',dict(results=results,source_sha256=sha(__file__),fit_source_sha256=sha(ROOT/'round36_robust.py'),submission=False))
        pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False);pd.DataFrame(folds).to_csv(OUT/'per_fold.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
