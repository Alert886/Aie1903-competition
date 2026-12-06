"""MAE/RMSE-only causal convex experts and nonlinear residual correction."""
import os
os.environ['TRACK']='cell30';os.environ['OPENBLAS_NUM_THREADS']='4'
from common import *
from scipy.optimize import minimize
from scipy.special import expit
import lightgbm as lgb
import argparse,time,itertools

OUT=ROOT.parent/'round30_cell30_dual_20261103'
ORIGINS=[576,720,864,1008,1152,1439];ALL=ORIGINS+[1728]

def two(y,p,w=None):
    if w is None:w=np.ones_like(y)
    e=p-y;return np.array([(w*abs(e)).sum()/w.sum(),np.sqrt((w*e*e).sum()/w.sum())])

def weights(t):
    _,ix,n=np.unique(t,return_inverse=True,return_counts=True)
    return np.broadcast_to(1/n[ix,None],(len(t),30)).copy()

def load():
    aa={}
    for o in ALL:
        with np.load(ROOT.parent/f'round25_cell30_20261103/prepared/{o}.npz') as f:a={k:f[k] for k in f.files}
        a['p']=np.concatenate([a['b'][...,None],a['p'],a['r06'][...,None]],-1)
        a['x']=np.concatenate([a['x'],np.broadcast_to(np.arange(30),(289,30))[...,None]],-1)
        aa[o]=a
    return aa

def mature(d,aa,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);a=aa[s]
        rows.append((d.values[s:s+n],a['b'][:n],a['p'][:n],a['x'][:n],np.arange(s,s+n)))
    return None if not rows else dict(zip(['y','b','p','x','t'],[np.concatenate(v) for v in zip(*rows)]))

def assess(d,aa,ps):
    s=np.array([two(d.values[o:o+289],ps[o]) for o in ORIGINS]);r=np.array([two(d.values[o:o+289],aa[o]['b']) for o in ORIGINS]);ratio=s/r
    gain=100*(1-ratio.mean(0));raw=100*(1-s.mean(0)/r.mean(0));fold=100*(1-ratio.mean(1))
    return dict(scores=s.tolist(),mean_metrics=dict(zip(KEYS[:2],s.mean(0).tolist())),gains=dict(zip(KEYS[:2],gain.tolist())),
        raw_gains=dict(zip(KEYS[:2],raw.tolist())),dual_gain=float(gain.mean()),fold_gains=fold.tolist(),fold_wins=int((fold>0).sum()),
        reaches_target=bool((gain>=5).all() and (raw>=5).all() and (fold>0).sum()>=4))

def gate(b,mode):
    if mode=='global':return np.ones((*b.shape,1))
    z=np.log1p(b);low=expit((np.log(3e5)-z)/.4);high=expit((z-np.log(1e6))/.4)
    return np.stack([low,(1-low)*(1-high),(1-low)*high],-1)

def convex_fit(pack,take,cfg):
    y=pack['y'][take]/1e6;b=pack['b'][take]/1e6;p=pack['p'][take]/1e6;w=weights(pack['t'][take]);g=gate(b*1e6,cfg['mode'])
    design=(g[..., :,None]*p[...,None,:]).reshape(*b.shape,-1);x=design.reshape(-1,design.shape[-1]);yy=y.ravel();ww=w.ravel()/w.sum();scale=two(y,b,w)
    n=design.shape[-1];groups=g.shape[-1];k=p.shape[-1];start=np.zeros(n);start[::k]=1
    sums=np.zeros((groups,n))
    for i in range(groups):sums[i,i*k:(i+1)*k]=1
    def fun(theta):
        e=x@theta-yy;rms=np.sqrt(ww@(e*e));value=.5*(ww@abs(e)/scale[0]+rms/scale[1])+cfg['reg']*np.sum((theta-start)**2)
        grad=.5*(x.T@(ww*np.sign(e))/scale[0]+x.T@(ww*e)/max(rms,1e-12)/scale[1])+2*cfg['reg']*(theta-start)
        return value,grad
    res=minimize(fun,start,jac=True,method='SLSQP',bounds=[(0,1.25)]*n,
        constraints=[dict(type='ineq',fun=lambda v:np.r_[sums@v-.75,1.25-sums@v],jac=lambda v:np.concatenate([sums,-sums]))],
        options=dict(maxiter=200,ftol=1e-9))
    accepted=bool(res.success and np.isfinite(res.x).all() and fun(res.x)[0]<=1+1e-8)
    theta=res.x if accepted else start
    return dict(coefficients=theta.tolist(),success=bool(res.success),accepted=accepted,message=str(res.message),objective=float(fun(theta)[0]))

def convex_predict(a,model,cfg):
    g=gate(a['b'],cfg['mode']);z=(g[..., :,None]*a['p'][...,None,:]).reshape(*a['b'].shape,-1)
    return z@np.array(model['coefficients'])

def convex():
    d=Data();aa=load();configs=[dict(name=f'{mode}_reg{reg}',mode=mode,reg=reg) for mode,reg in itertools.product(['global','load'],[0.,.001,.01])];rows=[]
    write(OUT/'convex/protocol.json',dict(configs=configs,source=sha(__file__),objective='equal MAE/RMSE only',automatic_submission=False))
    for cfg in configs:
        folder=OUT/'convex'/cfg['name'];folder.mkdir(parents=True,exist_ok=True);ps={m:{} for m in ['direct','guarded']};records=[];tick=time.monotonic()
        for o,a in aa.items():
            pack=mature(d,aa,o);p=a['b'].copy();pg=p.copy();rec=dict(origin=o)
            if pack is None:rec['fallback']=True
            else:
                unique=np.unique(pack['t']);cut=unique[-len(unique)//3];train=pack['t']<cut;valid=~train;full=np.ones(len(pack['t']),bool)
                inner=convex_fit(pack,train,cfg);v={k:pack[k][valid] for k in ['b','p']};pv=convex_predict(v,inner,cfg)
                ratios=two(pack['y'][valid],pv,weights(pack['t'][valid]))/two(pack['y'][valid],v['b'],weights(pack['t'][valid]))
                model=convex_fit(pack,full,cfg);p=convex_predict(a,model,cfg);good=bool((ratios<1).all())
                if good:pg=p.copy()
                rec.update(model=model,inner=inner,validation_ratios=ratios.tolist(),guard_accepted=good,last_label=int(pack['t'].max()),cut=int(cut))
            for mode,pred in [('direct',p),('guarded',pg)]:
                assert np.isfinite(pred).all() and pred.min()>=0
                (folder/mode).mkdir(exist_ok=True);np.save(folder/mode/f'prediction_{o}.npy',pred);ps[mode][o]=pred
            records.append(rec)
        row=dict(**cfg,seconds=time.monotonic()-tick,records=records,**{m:assess(d,aa,p) for m,p in ps.items()})
        rows.append(row);write(folder/'result.json',row);write(OUT/'convex/screen.json',dict(rows=rows,complete=len(rows)==len(configs)))
        print('CONVEX30',cfg['name'],row['direct']['gains'],row['guarded']['gains'],flush=True)

def tree_fit(pack,take,cfg):
    b=pack['b'][take]/1e6;y=pack['y'][take]/1e6;w=weights(pack['t'][take]);target=(y-b).ravel();scale=two(y,b,w)
    def dual_loss(pred,dataset):
        e=pred-dataset.get_label();smooth=max(.05*scale[0],1e-4);t=np.tanh(e/smooth)
        grad=.5*t/scale[0]+.5*e/scale[1]**2;hess=.5*(1-t*t)/(smooth*scale[0])+.5/scale[1]**2
        wt=dataset.get_weight()
        return (grad,hess) if wt is None else (grad*wt,hess*wt)
    objective=dual_loss if cfg['loss']=='dual' else ('regression_l1' if cfg['loss']=='mae' else 'regression')
    x=pack['x'][take].reshape(-1,pack['x'].shape[-1]);data=lgb.Dataset(x,label=target,weight=w.ravel(),categorical_feature=[x.shape[-1]-1])
    params=dict(objective=objective,num_leaves=cfg['leaves'],min_data_in_leaf=200,learning_rate=.03,lambda_l2=20.,
        verbosity=-1,num_threads=4,seed=42,deterministic=True,force_col_wise=True)
    return lgb.train(params,data,num_boost_round=256)

def tree_predict(a,model,steps,amount):
    x=a['x'];return np.maximum(0,a['b']+amount*1e6*model.predict(x.reshape(-1,x.shape[-1]),num_iteration=steps,num_threads=4).reshape(a['b'].shape))

def trees():
    d=Data();aa=load();configs=[dict(name=f'{loss}_l{leaves}',loss=loss,leaves=leaves) for loss,leaves in itertools.product(['mae','rmse','dual'],[7,31])];rows=[]
    write(OUT/'trees/protocol.json',dict(configs=configs,steps=[64,256],amounts=[.5,1.],source=sha(__file__),automatic_submission=False))
    for cfg in configs:
        folder=OUT/'trees'/cfg['name'];folder.mkdir(parents=True,exist_ok=True);tick=time.monotonic();ps={(step,amount,mode):{} for step,amount,mode in itertools.product([64,256],[.5,1.],['direct','guarded'])};records=[]
        cached=[folder/f's{step}_a{amount}/result.json' for step,amount in itertools.product([64,256],[.5,1.])]
        if all(p.exists() for p in cached):
            rows.extend(read(p) for p in cached)
            continue
        for o,a in aa.items():
            pack=mature(d,aa,o);rec=dict(origin=o)
            if pack is None:
                rec['fallback']=True
                for key in ps:ps[key][o]=a['b'].copy()
            else:
                unique=np.unique(pack['t']);cut=unique[-len(unique)//3];train=pack['t']<cut;valid=~train;full=np.ones(len(pack['t']),bool)
                inner=tree_fit(pack,train,cfg);model=tree_fit(pack,full,cfg)
                (folder/f'model_{o}.txt').write_text(model.model_to_string(),encoding='utf-8')
                (folder/f'inner_{o}.txt').write_text(inner.model_to_string(),encoding='utf-8')
                v={k:pack[k][valid] for k in ['b','x']};decisions=[]
                for step,amount in itertools.product([64,256],[.5,1.]):
                    pv=tree_predict(v,inner,step,amount);ratio=two(pack['y'][valid],pv,weights(pack['t'][valid]))/two(pack['y'][valid],v['b'],weights(pack['t'][valid]))
                    pred=tree_predict(a,model,step,amount);good=bool((ratio<1).all())
                    ps[step,amount,'direct'][o]=pred;ps[step,amount,'guarded'][o]=pred if good else a['b'].copy()
                    decisions.append(dict(step=step,amount=amount,ratios=ratio.tolist(),accepted=good))
                rec.update(last_label=int(pack['t'].max()),cut=int(cut),decisions=decisions)
            records.append(rec)
        for (step,amount,mode),preds in ps.items():
            dest=folder/f's{step}_a{amount}'/mode;dest.mkdir(parents=True,exist_ok=True)
            for o,p in preds.items():
                assert np.isfinite(p).all() and p.min()>=0;np.save(dest/f'prediction_{o}.npy',p)
        for step,amount in itertools.product([64,256],[.5,1.]):
            row=dict(**cfg,step=step,amount=amount,records=records,**{mode:assess(d,aa,ps[step,amount,mode]) for mode in ['direct','guarded']})
            rows.append(row);write(folder/f's{step}_a{amount}/result.json',row)
            print('TREE30',cfg['name'],step,amount,row['direct']['gains'],row['guarded']['gains'],flush=True)
        write(OUT/'trees/screen.json',dict(rows=rows,complete=len(rows)==len(configs)*4))
    write(OUT/'trees/screen.json',dict(rows=rows,complete=len(rows)==len(configs)*4))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['convex','trees']);args=parser.parse_args();globals()[args.command]()
