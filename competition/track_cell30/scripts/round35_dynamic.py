"""Causal expert routing over frozen predictions, anchored to R30; no portal calls."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import minimize
from round33_protocol import ROOT,ALL,OUTER,H,METRICS,data,anchor,evaluate,metrics,mature_origins,assert_separate,write,read,sha,select
from round34_gates import load_pool,features,risk

OUT=ROOT.parent/'round35_cell30_dynamic_20261103'
METHODS=['global','linear','nonlinear']
CAP=.35
REG=.003


def load():
    early,pool,_,raw=load_pool()
    names=sorted(n for n in raw if n.endswith(('_median','_integral')))
    names+=['timesfm_raw','timesfm_log','chronos_log','toto','pure_lstm_3seeds','early_rebuilt']
    experts={}
    for o in ALL:
        old=np.load(ROOT.parent/f'round25_cell30_20261103/prepared/{o}.npz')['p']
        experts[o]=np.stack([raw[n][o] for n in names[:-6]]+[old[...,j] for j in range(5)]+[early[o]],axis=-1)
    return early,pool['round30'],experts,names


def xfeatures(y,o,b,ex,method):
    if method=='global': return np.ones((*b.shape,1))
    x=features(y[:o],o,b,ex,False)
    # Predicted level, never true future level; gives a smooth transition across flow bands.
    level=np.log1p(b/3e5).clip(0,4)
    x=np.concatenate([x,level[...,None],np.tanh(level-1)[...,None],np.tanh(level-2)[...,None]],axis=-1)
    if method=='nonlinear':
        rng=np.random.default_rng(42);proj=rng.normal(size=(x.shape[-1],16))/np.sqrt(x.shape[-1])
        x=np.concatenate([x,np.tanh(x@proj)],axis=-1)
    return x


def directions(b,ex):
    d=np.clip(ex-b[...,None],-CAP*b[...,None],CAP*b[...,None])/1e6
    return np.concatenate([np.zeros((*b.shape,1)),d],axis=-1)


def objective(v,x,d,b,y,prior,scale):
    theta=v.reshape(x.shape[1],d.shape[1]);w=softmax(np.log(prior)+x@theta,axis=1)
    correction=(w*d).sum(1);error=b+correction-y
    smooth=np.sqrt(error**2+(.01*scale[0])**2);rms=np.sqrt(np.mean(error**2)+1e-16)
    loss=.5*(smooth.mean()/scale[0]+rms/scale[1])+REG*np.sum(theta**2)
    dp=.5*(error/smooth/scale[0]+error/rms/scale[1])/len(y)
    gradient=x.T@(dp[:,None]*w*(d-correction[:,None]))+2*REG*theta
    return loss,gradient.ravel()


def fit(x,d,b,y):
    k=d.shape[1];prior=np.r_[.6,np.full(k-1,.4/(k-1))];scale=risk(y,b).clip(1e-8)
    sol=minimize(objective,np.zeros(x.shape[1]*k),args=(x,d,b,y,prior,scale),jac=True,
                 method='L-BFGS-B',options={'maxiter':300,'ftol':1e-11,'gtol':1e-7})
    theta=sol.x.reshape(x.shape[1],k)
    pred=b+(softmax(np.log(prior)+x@theta,axis=1)*d).sum(1)
    ratios=risk(y,pred)/scale
    accepted=bool(sol.success and np.isfinite(theta).all() and np.all(ratios<=1+1e-10))
    return dict(theta=theta.tolist(),prior=prior.tolist(),accepted=accepted,training_ratios=ratios.tolist(),
                solver_success=bool(sol.success),message=str(sol.message))


def gate(y,o,base,experts,method):
    mature=mature_origins(o); assert_separate(mature,[o])
    if not mature:return base[o].copy(),dict(origin=o,training_origins=[],cold_start=True,groups=[])
    yy=np.concatenate([y[s:s+H] for s in mature])/1e6
    bb=np.concatenate([base[s] for s in mature])/1e6
    xx=np.concatenate([xfeatures(y,s,base[s],experts[s],method) for s in mature])
    dd=np.concatenate([directions(base[s],experts[s]) for s in mature])
    xf=xfeatures(y,o,base[o],experts[o],method);df=directions(base[o],experts[o])
    pred=base[o].copy();groups=[]
    for fold in range(5):
        val=np.arange(30)%5==fold;tr=~val
        model=fit(xx[:,tr].reshape(-1,xx.shape[-1]),dd[:,tr].reshape(-1,dd.shape[-1]),bb[:,tr].ravel(),yy[:,tr].ravel())
        x=xf[:,val].reshape(-1,xf.shape[-1]);d=df[:,val].reshape(-1,df.shape[-1])
        w=softmax(np.log(model['prior'])+x@np.array(model['theta']),axis=1)
        if not model['accepted']:w[:]=0;w[:,0]=1
        pred[:,val]=base[o][:,val]+1e6*(w*d).sum(1).reshape(H,val.sum())
        groups.append(dict(excluded_cells=np.flatnonzero(val).tolist(),model=model,
                           mean_weights=w.mean(0).tolist(),weight_std=w.std(0).tolist()))
    assert np.isfinite(pred).all() and (pred>=0).all()
    assert np.max(abs(pred-base[o])/np.maximum(base[o],1e-8))<=CAP+1e-10
    return pred,dict(origin=o,training_origins=mature,last_training_label=max(mature)+H-1,groups=groups)


def main():
    OUT.mkdir(exist_ok=True);y,_,template=data();early,base,ex,names=load()
    plan=dict(methods=METHODS,primary_experimental_method='nonlinear',baseline='R30',expert_names=names,
              cap=CAP,l2=REG,baseline_prior=.6,seed=42,outer=list(OUTER),
              crossfit='5 fixed cell groups; exclude destination group',
              train_windows='complete nonoverlapping windows ending before forecast origin',
              features='past values, known clock, predicted levels and expert disagreement; no future truth',
              all_history_previously_exposed=True,submission=False,
              export='nonlinear experimental candidate and forward-only guarded policy; no outer winner selection')
    if (OUT/'plan.json').exists():assert read(OUT/'plan.json')==plan
    else:write(OUT/'plan.json',plan)
    pool={};all_records={}
    for method in METHODS:
        ps={};records=[];folder=OUT/method;folder.mkdir(exist_ok=True)
        for o in ALL:
            ps[o],record=gate(y,o,base,ex,method);records.append(record)
            np.save(folder/f'prediction_{o}.npy',ps[o]);write(folder/f'model_{o}.json',record)
        pool[method]=ps;all_records[method]=records
        print('COMPLETE',method,flush=True)
    # select() uses a historical literal fallback name; map that explicitly to R30 here.
    selection_pool={'early_rebuilt':base,**pool};selected={};choices=[]
    for o in ALL:
        name,record=select(o,y,selection_pool,base,allow_cold_start_ties=True)
        selected[o]=selection_pool[name][o]
        record['selected']='R30_fallback' if name=='early_rebuilt' else name;choices.append(record)
    pool['forward_guarded']=selected;pool['R30']=base
    result={};rows=[];folds=[]
    for name,ps in pool.items():
        a=evaluate(y,ps,base);b=evaluate(y,ps,early)
        result[name]=dict(vs_R30=a,vs_early=b)
        rows.append(dict(model=name,**a['pooled_metrics'],**{f'gain_vs_R30_{k}_pct':v for k,v in a['pooled_gains'].items()},
                         dual_wins_vs_R30=a['both_metric_fold_wins']))
        for i,o in enumerate(OUTER):folds.append(dict(model=name,origin=o,**dict(zip(METRICS,a['scores'][i])),
            **{f'gain_vs_R30_{k}_pct':v for k,v in zip(METRICS,a['fold_gains'][i])}))
    for label,ps in [('cell30_DYNAMIC_GATE_R35_EXPERIMENTAL',pool['nonlinear']),('cell30_DYNAMIC_GATE_R35_GUARDED',selected)]:
        frame=template.copy();frame.iloc[:,1:]=ps[1728];path=OUT/f'{label}.csv';frame.to_csv(path,index=False,float_format='%.10f')
        check=pd.read_csv(path);assert check.shape==(289,31) and list(check)==list(template)
        assert check.iloc[:,0].equals(template.iloc[:,0])
        np.testing.assert_allclose(check.iloc[:,1:].to_numpy(),ps[1728],rtol=1e-10,atol=1e-8)
    write(OUT/'results.json',dict(results=result,choices=choices,source_sha256=sha(__file__),automatic_submission=False))
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False);pd.DataFrame(folds).to_csv(OUT/'per_fold.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False));print('CHOICES',[(c['origin'],c['selected']) for c in choices])


if __name__=='__main__':main()
