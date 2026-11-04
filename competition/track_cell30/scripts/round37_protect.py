"""Five-risk temporal guards around frozen R36, without fitting portal scores."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from round33_protocol import ROOT,ALL,OUTER,H,METRICS,data,evaluate,metrics,mature_origins,assert_separate,read,write,sha
from round36_robust import inputs

OUT=ROOT.parent/'round37_cell30_protection_20261103'
METHODS=['five_guard','five_minimax','tail_retract']
CAP=.10
REG=.003


def load():
    _,r30,old=inputs()
    r36={o:np.load(ROOT.parent/f'round36_cell30_robust_20261103/flow_worst_day/prediction_{o}.npy') for o in ALL}
    # R34's adaptive recipe is omitted; the fixed early recipe remains.
    ex={o:np.concatenate([old[o][...,:-1],r30[o][...,None]],-1) for o in ALL}
    return r30,r36,ex


def basis(b,ex,r30,method):
    if method=='tail_retract':
        # Retraction depends on predicted level only; no future ground-truth mask.
        high=(b/(b+1e6))**2
        return ((r30-b)*high/1e6)[...,None]
    low=b/(b+3e5);high=b/(b+1e6)
    g=np.stack([1-low,low-high,high],-1)
    d=np.clip(ex-b[...,None],-CAP*b[...,None],CAP*b[...,None])/1e6
    return (g[...,None]*d[...,None,:]).reshape(*b.shape,-1)


def risks(y,b,d,w):
    e=b+d@w-y;n=len(y);rmse=np.sqrt(np.mean(e*e)+1e-24)
    values=[np.mean(abs(e)),rmse];grads=[np.sign(e)@d/n,e@d/(n*rmse)]
    for mask in [y>0,y>=.3,y>=1.]:
        if mask.any():values.append(np.mean(abs(e[mask])/y[mask]));grads.append((np.sign(e[mask])/y[mask])@d[mask]/mask.sum())
        else:values.append(0.);grads.append(np.zeros(d.shape[-1]))
    return np.array(values),np.stack(grads)


def fit(blocks,k,method):
    dim=blocks[0][2].shape[-1];groups=dim//k
    scales=[risks(y,b,d,np.zeros(dim))[0].clip(1e-12) for y,b,d in blocks]
    active=[np.flatnonzero(s>1e-11) for s in scales]
    def calc(w):
        values=[];jac=[];obj_indices=[];idx=0
        for (y,b,d),s,a in zip(blocks,scales,active):
            v,j=risks(y,b,d,w);values.extend((v/s)[a]);jac.extend((j/s[:,None])[a])
            obj_indices.extend(idx+i for i,m in enumerate(a) if method=='five_minimax' or m<3)
            idx+=len(a)
        return np.array(values),np.array(jac),np.array(obj_indices,dtype=int)
    def objective(z):return z[-1]+REG*np.dot(z[:-1],z[:-1]),np.r_[2*REG*z[:-1],1.]
    def con(z):
        v,j,ix=calc(z[:-1]);return np.r_[1-z[:-1].reshape(groups,k).sum(1),1-v,z[-1]-v[ix]]
    def cj(z):
        v,j,ix=calc(z[:-1]);s=np.zeros((groups,dim))
        for i in range(groups):s[i,i*k:(i+1)*k]=-1
        return np.concatenate([np.c_[s,np.zeros(groups)],np.c_[-j,np.zeros(len(v))],np.c_[-j[ix],np.ones(len(ix))]])
    start=np.r_[np.zeros(dim),1.]
    sol=minimize(objective,start,jac=True,method='SLSQP',bounds=[(0,1)]*(dim+1),
        constraints=[dict(type='ineq',fun=con,jac=cj)],options={'maxiter':150,'ftol':1e-9})
    ok=bool(sol.success and np.isfinite(sol.x).all() and min(con(sol.x))>=-1e-7)
    return dict(weights=(sol.x[:-1] if ok else np.zeros(dim)).tolist(),accepted=ok,
                solver_success=bool(sol.success),message=str(sol.message),iterations=int(sol.nit),
                training_ratios=calc(sol.x[:-1])[0].tolist(),constraint_min=float(min(con(sol.x))))


def gate(y,o,base,ex,r30,method):
    mature=mature_origins(o);assert_separate(mature,[o]);pred=base[o].copy()
    if not mature:return pred,dict(origin=o,training_origins=[],groups=[])
    ds={s:basis(base[s],ex[s],r30[s],method) for s in mature+[o]};records=[]
    for group in range(5):
        val=np.arange(30)%5==group;train=~val
        blocks=[(y[s:s+H,train].ravel()/1e6,base[s][:,train].ravel()/1e6,ds[s][:,train].reshape(-1,ds[s].shape[-1])) for s in mature]
        model=fit(blocks,1 if method=='tail_retract' else ex[o].shape[-1],method)
        pred[:,val]+=1e6*(ds[o][:,val]@np.array(model['weights']))
        records.append(dict(excluded_cells=np.flatnonzero(val).tolist(),model=model))
    assert np.isfinite(pred).all() and (pred>=0).all()
    if method!='tail_retract':assert np.max(abs(pred-base[o])/np.maximum(base[o],1e-8))<=CAP+1e-7
    return pred,dict(origin=o,training_origins=mature,last_label=max(mature)+H-1,groups=records)


def main():
    OUT.mkdir(exist_ok=True);y,_,template=data();r30,r36,ex=load()
    plan=dict(methods=METHODS,primary='five_guard',cap=CAP,l2=REG,baseline='frozen R36 flow_worst_day',
              train='only complete past disjoint windows; exclude each destination cell group',
              constraints='all FIVE metrics no worse than R36 on every training block',
              objectives={'five_guard':'worst of first three risks across blocks','five_minimax':'worst of all five risks across blocks',
                          'tail_retract':'one parameter: reduce R36 correction toward R30 using predicted high-flow membership'},
              outer=list(OUTER),official_scores_used_in_fit=False,submission=False,
              historical_data_previously_exposed=True)
    if (OUT/'plan.json').exists():assert read(OUT/'plan.json')==plan
    else:write(OUT/'plan.json',plan)
    rows=[];folds=[];results={}
    for method in METHODS:
        folder=OUT/method;folder.mkdir(exist_ok=True);ps={}
        for o in ALL:
            ps[o],record=gate(y,o,r36,ex,r30,method)
            np.save(folder/f'prediction_{o}.npy',ps[o]);write(folder/f'model_{o}.json',record)
            print('COMPLETE',method,o,flush=True)
        a=evaluate(y,ps,r36);b=evaluate(y,ps,r30);results[method]=dict(vs_R36=a,vs_R30=b)
        rows.append(dict(method=method,**a['pooled_metrics'],**{f'vs_R36_{k}_pct':v for k,v in a['pooled_gains'].items()},
                         **{f'vs_R30_{k}_pct':v for k,v in b['pooled_gains'].items()}))
        for i,o in enumerate(OUTER):folds.append(dict(method=method,origin=o,**dict(zip(METRICS,a['scores'][i])),
            **{f'vs_R36_{k}_pct':v for k,v in zip(METRICS,a['fold_gains'][i])}))
        frame=template.copy();frame.iloc[:,1:]=ps[1728]
        frame.to_csv(OUT/f'cell30_R37_{method}_RESEARCH.csv',index=False,float_format='%.10f')
        write(OUT/'results.json',dict(results=results,source_sha256=sha(__file__),submission=False))
        pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False);pd.DataFrame(folds).to_csv(OUT/'per_fold.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
