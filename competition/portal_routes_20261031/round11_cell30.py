"""Cell30 balanced refinement. Portal scores are records, never fitting inputs."""
import os
os.environ['TRACK']='cell30'
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from common import *
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from round05_fusion import metric_function
import argparse

OUT=ROOT.parent/'round11_cell30_20261102'
ORIGINS=[576,720,864,1008,1152,1439]
ALL=ORIGINS+[1728]
EXPERTS=['previous','anti','pure','harmonic','toto','timesfm_log','timesfm_sqrt','chronos_log']

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def prepare():
    d=Data();folder=OUT/'prepared';folder.mkdir(parents=True,exist_ok=True);records=[]
    for o in ALL:
        sources={}
        def get(name,path):
            p=Path(path);sources[name]=dict(path=p.relative_to(ROOT.parent).as_posix(),sha256=sha(p));return np.load(p)
        b=get('base',RUN/f'round06_20261101/selected/primary/prediction_{o}.npy')
        a=dict(b=b,previous=get('previous',RUN/f'round05_20261101/selected/primary/prediction_{o}.npy'),
            anti=get('anti',RUN/f'reference_recovery_20261101/latest_{o}.npy'),
            first=get('first',RUN/f'reference_recovery_20261101/first_{o}.npy'),
            harmonic=get('harmonic',RUN/f'round06_20261101/pure/ensemble/harmonic3_250/pure_{o}.npy'))
        members=[]
        for seed in [42,1903,2026]:
            p=RUN/f'generalization_20261101/larger/s{seed}/{o}/prediction250.npy'
            if not p.exists():p=ROOT.parent/f'pure_selection_20261101/completion_local/cell30/s{seed}/prediction.npy'
            assert o==1728 or 'completion_local' not in p.parts
            members.append(get(f'pure_s{seed}',p))
        a['pure']=np.mean(members,axis=0)
        paths=dict(toto=RUN/f'toto25b_fixed_20261101/quantiles_{o}.npy',
            timesfm_log=RUN/f'round05_20261101/hybrid/timesfm_log1p/quantiles_{o}.npy',
            timesfm_sqrt=RUN/f'round06_20261101/transforms/native/timesfm_sqrt/quantiles_{o}.npy',
            chronos_log=RUN/f'round05_20261101/hybrid/chronos_log1p/quantiles_{o}.npy')
        for k,p in paths.items():
            q=get(k+'_quantiles',p);assert q.shape==(9,289,30);a[k]=q[4];a[k+'_spread']=(q[7]-q[1]).clip(0)
        for k,v in a.items():assert v.shape==(289,30) and np.isfinite(v).all() and (v>=0).all(),k
        np.savez_compressed(folder/f'{o}.npz',**a);records.append(dict(origin=o,sources=sources))
    saved=pd.read_csv(ROOT/'submission_download_20261101/cell30_FULL_FUSION_ROUND06.csv').iloc[:,1:].to_numpy()
    np.testing.assert_allclose(a['b'],saved,rtol=1e-12,atol=1e-8)
    write(OUT/'inputs.json',dict(data=d.fingerprint,records=records,baseline_csv_match=True))
    scores={k:[evaluate(d,o,load(o)[k]) for o in ORIGINS] for k in ['b','anti','first','pure']}
    write(OUT/'baseline_scores.json',scores)
    print('PREPARED',flush=True)

def assess(ps):
    d=Data();scores=[evaluate(d,o,ps[o]) for o in ORIGINS];refs=[evaluate(d,o,load(o)['b']) for o in ORIGINS]
    c=compare(scores,refs)
    raw_wins=int(sum(np.mean([s[k] for s in scores])<np.mean([r[k] for r in refs]) for k in KEYS))
    return dict(comparison=c,raw_metric_wins=int(raw_wins),qualifies=qualifies(c,6),all_five=qualifies(c,6) and c['metric_wins']==5 and raw_wins==5,scores=scores)

def save(name,ps,**meta):
    folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():
        assert p.shape==(289,30) and np.isfinite(p).all() and (p>=0).all()
        np.save(folder/f'prediction_{o}.npy',p)
    row=dict(name=name,**assess(ps),**meta);write(folder/'result.json',row)
    print(name,row['comparison'],flush=True);return row

def directions(a,mode):
    b=a['b'];parts=[];names=[]
    for k in EXPERTS:
        raw=np.clip(a[k]-b,-.25*b,.25*b)
        if mode=='global':pieces=[('all',np.ones_like(b))]
        elif mode=='load':
            low=1/(1+(b/3e5)**2);high=1-1/(1+(b/1e6)**2)
            pieces=[('low',low),('mid',1-low-high),('high',high)]
        else:
            slow=uniform_filter1d(raw,size=25,axis=0,mode='nearest')
            parts.extend([np.clip(slow,-.25*b,.25*b),np.clip(raw-slow,-.25*b,.25*b)])
            names.extend([k+'_slow',k+'_fast']);continue
        for suffix,w in pieces:parts.append(raw*w);names.append(k+'_'+suffix)
    return np.stack(parts,-1),names

def fixed():
    aa={o:load(o) for o in ALL};rows=[]
    for k in EXPERTS:
        for mode in ['plain','smooth','confidence']:
            if mode=='confidence' and k+'_spread' not in aa[576]:continue
            for amount in [.1,.25,.5]:
                ps={}
                for o,a in aa.items():
                    b=a['b'];delta=np.clip(a[k]-b,-.25*b,.25*b)
                    if mode=='smooth':delta=np.clip(uniform_filter1d(delta,25,axis=0,mode='nearest'),-.25*b,.25*b)
                    if mode=='confidence':delta/=1+(a[k+'_spread']/(b+1))**2
                    ps[o]=b+amount*delta
                rows.append(save(f'fixed/{k}_{mode}_{amount}',ps,expert=k,mode=mode,amount=amount))
    write(OUT/'fixed/result.json',dict(rows=rows))

def fit(y,b,z,times,groups,objective,penalty,budget=.5):
    _,ix,cnt=np.unique(times,return_inverse=True,return_counts=True);w=1/cnt[ix];m=z.shape[-1]
    selections=[np.ones(len(y),dtype=bool)]+[groups==g for g in np.unique(groups)]
    measures=[metric_function(y[s],b[s],z[s],w[s]) for s in selections]
    cache={}
    def calc(beta):
        key=tuple(beta)
        if cache.get('key')!=key:
            pairs=[f(beta) for f in measures];cache.update(key=key,v=np.concatenate([v for v,g in pairs]),j=np.concatenate([g for v,g in pairs]))
        return cache['v'],cache['j']
    if objective=='mean':
        def fun(x):
            v,j=calc(x);return v[:5].mean()+penalty*np.dot(x,x),j[:5].mean(0)+2*penalty*x
        cons=[dict(type='ineq',fun=lambda x:1.002-calc(x)[0],jac=lambda x:-calc(x)[1]),dict(type='ineq',fun=lambda x:budget-x.sum(),jac=lambda x:-np.ones(m))]
        r=minimize(fun,np.zeros(m),jac=True,method='SLSQP',bounds=[(0,budget)]*m,constraints=cons,options=dict(maxiter=150,ftol=1e-10));beta=r.x
    else:
        cons=[dict(type='ineq',fun=lambda x:x[-1]-calc(x[:-1])[0],jac=lambda x:np.column_stack([-calc(x[:-1])[1],np.ones(len(calc(x[:-1])[0]))])),dict(type='ineq',fun=lambda x:budget-x[:-1].sum(),jac=lambda x:np.r_[-np.ones(m),0.])]
        r=minimize(lambda x:(x[-1]+penalty*np.dot(x[:-1],x[:-1]),np.r_[2*penalty*x[:-1],1.]),np.r_[np.zeros(m),1.],jac=True,method='SLSQP',bounds=[(0,budget)]*m+[(0,1)],constraints=cons,options=dict(maxiter=150,ftol=1e-10));beta=r.x[:-1]
    ratios=calc(beta)[0];limit=1.002 if objective=='mean' else 1.
    feasible=bool(r.success and beta.min()>=-1e-8 and beta.sum()<=budget+1e-6 and ratios.max()<=limit+1e-6)
    if not feasible:beta=np.zeros(m)
    return beta,dict(success=bool(r.success),accepted=feasible,message=str(r.message),iterations=int(r.nit),fit_ratios=ratios.tolist(),beta=beta.tolist())

def mature(d,aa,zz,o):
    ys=[];bs=[];zs=[];tt=[];gg=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);ys.append(d.values[s:s+n]);bs.append(aa[s]['b'][:n]);zs.append(zz[s][:n]);tt.extend(range(s,s+n));gg.extend([s]*n)
    return (np.concatenate(ys),np.concatenate(bs),np.concatenate(zs),np.array(tt),np.array(gg)) if tt else None

def learned():
    d=Data();aa={o:load(o) for o in ALL};rows=[]
    for mode in ['global','load','frequency']:
        zz={o:directions(a,mode)[0] for o,a in aa.items()}
        for objective in ['mean','minimax']:
            for penalty in [.001,.02]:
                ps={};records=[]
                for o in ALL:
                    inputs=mature(d,aa,zz,o)
                    if inputs is None:ps[o]=aa[o]['b'];records.append(dict(origin=o,fit=False));continue
                    beta,info=fit(*inputs,objective,penalty);tt=inputs[3]
                    delta=zz[o]@beta;support=max(min(289,o-s) for s in ORIGINS if s<o);delta[support:]=0
                    ps[o]=aa[o]['b']+delta;assert max(tt)<o
                    records.append(dict(origin=o,last_label=max(tt),support=support,**info))
                for shrink in [.25,.5,1.]:
                    cur={o:aa[o]['b']+shrink*(ps[o]-aa[o]['b']) for o in ALL}
                    rows.append(save(f'learned/{mode}_{objective}_{penalty}_{shrink}',cur,mode=mode,objective=objective,penalty=penalty,shrink=shrink,names=directions(aa[576],mode)[1],records=records))
    write(OUT/'learned/result.json',dict(rows=rows))

def residual():
    d=Data();aa={o:load(o) for o in ALL};rows=[]
    for prior in [288,1152]:
        for mode in ['global','cell','clock']:
            for amount in [.1,.25,.5]:
                ps={};records=[]
                for o,a in aa.items():
                    times=[];res=[]
                    for s in ORIGINS:
                        if s>=o:continue
                        n=min(289,o-s);times.extend(range(s,s+n));res.extend(((d.values[s:s+n]-aa[s]['b'][:n])/(aa[s]['b'][:n]+1)).clip(-.5,.5))
                    if not times:ps[o]=a['b'];continue
                    times=np.array(times);res=np.array(res);_,rev=np.unique(times[::-1],return_index=True);idx=np.sort(len(times)-1-rev);times=times[idx];res=res[idx]
                    if mode=='global':correction=np.full_like(a['b'],res.sum()/(res.size+prior*30))
                    elif mode=='cell':correction=np.broadcast_to(res.sum(0)/(len(res)+prior),a['b'].shape)
                    else:
                        buckets=(times%288)//48;future=((o+np.arange(289))%288)//48
                        estimates=np.array([res[buckets==k].sum(0)/(sum(buckets==k)+prior/6) for k in range(6)]);correction=estimates[future]
                    correction=np.clip(correction,-.1,.1);support=max(min(289,o-s) for s in ORIGINS if s<o);correction=np.array(correction);correction[support:]=0
                    ps[o]=a['b']*(1+amount*correction);records.append(dict(origin=o,last_label=int(times.max())))
                rows.append(save(f'residual/{mode}_{prior}_{amount}',ps,mode=mode,prior=prior,amount=amount,records=records))
    write(OUT/'residual/result.json',dict(rows=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','fixed','learned','residual']);a=p.parse_args();globals()[a.command]()
