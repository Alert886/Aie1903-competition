"""Small declared family of prefix-only calibration with magnitude/volume guards."""
from round19_core import ALL,ORIGINS,Data,ROOT,KEYS,load as old_load,write,read,sha,np,metrics,compare,csv,pd,qualifies
from round19_core import basis as expert_basis
from round18_centered import support
from scipy.optimize import minimize
import argparse,time

OUT=ROOT.parent/'round20_robust_20261103'

def prepare():
    (OUT/'prepared').mkdir(parents=True,exist_ok=True)
    for o in ALL:
        a=old_load(o);a['b']=a['b16'];np.savez_compressed(OUT/'prepared'/f'{o}.npz',**a)

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def context(d,o):
    v=d.values[:o][-288:];mu=np.log1p(v.mean(0));sd=np.log1p(v.std(0))
    return np.stack([mu/14,sd/14,(v==0).mean(0),(v>=1e5).mean(0)],-1)

def basis(d,o,a,mode,cap):
    raw=expert_basis(a).astype('float64')
    if mode=='frequency':
        clock=d.clock[o:o+289].astype('float64');lead=np.arange(289)/288
        extra=np.broadcast_to(np.column_stack([np.ones(289),clock,2*lead-1])[:,None,:],(289,273,4))
        raw=np.concatenate([raw,extra],-1)
    return cap*a['b'][...,None]*raw

def mature(d,aa,zz,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);t=np.arange(s,s+n)
        rows.append((d.values[s:s+n],aa[s]['b'][:n],zz[s][:n],t,np.full(n,s)))
    return None if not rows else dict(zip(['y','b','z','t','g'],[np.concatenate(v) for v in zip(*rows)]))

def risk_function(y,b,z,w):
    den=w.sum();masks=[y>0,y>=1e4,y>=1e5]
    ww=[w*m/np.maximum(y,1)/max((w*m).sum(),1) for m in masks]
    def raw(beta):
        q=b+np.einsum('tck,k->tc',z,beta);p=np.maximum(q,1);e=p-y;sg=np.sign(e)*(q>1)
        rmse=np.sqrt((w*e*e).sum()/den);val=np.array([(w*abs(e)).sum()/den,rmse,*[(v*abs(e)).sum() for v in ww]])
        jac=np.stack([np.einsum('tc,tck->k',w*sg,z)/den,np.einsum('tc,tck->k',w*e*(q>1),z)/den/max(rmse,1e-12),*[np.einsum('tc,tck->k',v*sg,z) for v in ww]])
        return val,jac
    ref=raw(np.zeros(z.shape[-1]))[0]
    cache={}
    def normalized(beta):
        if 'beta' not in cache or not np.array_equal(cache['beta'],beta):
            v,j=raw(beta);cache.update(beta=beta.copy(),value=v/ref,jac=j/ref[:,None])
        return cache['value'],cache['jac']
    return normalized

def fit(pack,weights,ztest,btest,curve_penalty):
    y,b,z=[pack[k] for k in ['y','b','z']];n=z.shape[-1];f=risk_function(y,b,z,weights)
    curve=np.diff(z/np.maximum(b[...,None],1),n=2,axis=0)
    # Only adjacent rows from the same forecast contribute to temporal smoothness.
    valid=(np.diff(pack['t'])[:-1]==1)&(np.diff(pack['t'])[1:]==1)&(pack['g'][:-2]==pack['g'][2:])
    flat=curve[valid].reshape(-1,n);gram=flat.T@flat/max(len(flat),1)
    total=ztest.sum((0,1))/btest.sum()
    def fun(beta):
        r,j=f(beta);pen=np.maximum(r-1,0)
        return r.mean()+10*np.sum(pen**2)+.003*np.dot(beta,beta)+curve_penalty*(beta@gram@beta),j.mean(0)+20*(pen@j)+.006*beta+2*curve_penalty*gram@beta
    constraints=[dict(type='ineq',fun=lambda v:1-np.abs(v).sum(),jac=lambda v:-np.sign(v)),
      dict(type='ineq',fun=lambda v:1.002-f(v)[0],jac=lambda v:-f(v)[1]),
      dict(type='ineq',fun=lambda v:.002-np.array([total@v,-total@v]),jac=lambda v:np.stack([-total,total]))]
    result=minimize(fun,np.zeros(n),jac=True,method='SLSQP',bounds=[(-1,1)]*n,constraints=constraints,options=dict(maxiter=100,ftol=1e-9))
    beta=result.x;accepted=bool(np.isfinite(beta).all() and abs(beta).sum()<=1.000001 and f(beta)[0].max()<=1.002001 and abs(total@beta)<=.002001 and fun(beta)[0]<1-1e-8)
    if not accepted:beta=np.zeros(n)
    return beta,dict(accepted=accepted,success=bool(result.success),message=str(result.message),ratios=f(beta)[0].tolist())

def assess(ps,aa):
    d=Data();ss=[metrics(d.values[o:o+289],ps[o]) for o in ORIGINS];rr=[metrics(d.values[o:o+289],aa[o]['b']) for o in ORIGINS]
    c=compare(ss,rr);means={k:float(np.mean([s[k] for s in ss])) for k in KEYS}
    raw=sum(means[k]<np.mean([s[k] for s in rr]) for k in KEYS)
    leave=[compare([s for j,s in enumerate(ss) if j!=i],[s for j,s in enumerate(rr) if j!=i]) for i in range(6)]
    stable=all(z['metric_wins']>=4 and z['gain_percent']>0 for z in leave)
    return dict(scores=ss,comparison=c,mean_metrics=means,raw_metric_wins=int(raw),leave_one_out=leave,stable=stable,qualifies=bool(qualifies(c,6) and raw>=4 and stable))

def run():
    d=Data();aa={o:load(o) for o in ALL};ctx={o:context(d,o) for o in ALL};rows=[]
    for mode in ['plain','context','bag','frequency']:
        for cap in [.025,.05]:
            name=f'{mode}_c{cap}';folder=OUT/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'result.json').exists():
                rows.append(read(folder/'result.json'));continue
            zz={o:basis(d,o,a,mode,cap) for o,a in aa.items()};ps={};records=[];start=time.monotonic()
            for o in ALL:
                active=support(o)
                if not active.any():ps[o]=aa[o]['b'].copy();records.append(dict(origin=o,fit=False));continue
                pack=mature(d,aa,zz,o);tt=pack['t'];_,ix,count=np.unique(tt,return_inverse=True,return_counts=True)
                weights=np.broadcast_to((1/count[ix])[:,None],pack['b'].shape).copy()
                if mode=='context':
                    for s in np.unique(pack['g']):
                        distance=((ctx[s]-ctx[o])/np.array([.1,.1,.1,.2]))**2
                        weights[pack['g']==s]*=np.exp(-np.minimum(distance.mean(-1),5))[None,:]
                ztest=zz[o].copy();ztest[~active]=0
                betas=[];fits=[];rng=np.random.default_rng(42)
                blocks=(tt-tt.min())//72;unique=np.unique(blocks)
                for repeat in range(8 if mode=='bag' else 1):
                    w=weights
                    if mode=='bag':
                        mult=np.bincount(rng.integers(0,len(unique),len(unique)),minlength=len(unique))
                        w=weights*(mult[blocks]+.1)[:,None]
                    beta,info=fit(pack,w,ztest,aa[o]['b'],20 if mode=='frequency' else 0);betas.append(beta);fits.append(info)
                beta=np.mean(betas,0)
                if mode=='bag':beta*=abs(beta)/(abs(beta)+np.std(betas,axis=0)+1e-12)
                correction=ztest@beta
                # Componentwise shrinkage can disturb an aggregate constraint; enforce it again.
                ratio=abs(correction.sum()/aa[o]['b'].sum())
                if ratio>.002:beta*=.002/ratio;correction=ztest@beta
                ps[o]=np.maximum(aa[o]['b']+correction,1)
                records.append(dict(origin=o,last_label=int(tt.max()),beta=beta.tolist(),betas=[v.tolist() for v in betas],fits=fits))
                print('FIT20',name,o,[x['accepted'] for x in fits],flush=True)
            for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
            row=dict(name=name,mode=mode,cap=cap,records=records,seconds=time.monotonic()-start,source=sha(__file__),**assess(ps,aa))
            write(folder/'result.json',row);rows.append(row);write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==8))
            print('RESULT20',name,row['comparison'],'QUALIFY',row['qualifies'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);a=p.parse_args();globals()[a.command]()
