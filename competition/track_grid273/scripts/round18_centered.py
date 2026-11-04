"""Transfer conditional specialist innovations, not threshold-imposed levels."""
from round17_specialists import ALL,ORIGINS,TASKS,Data,ROOT,KEYS,load,assess,write,read,sha,csv,np
from round16_grid273 import metric_function
from scipy.optimize import minimize
from scipy.special import ndtri_exp,log_ndtr
import argparse,time

OUT=ROOT.parent/'round18_centered_20261103'

def inputs():
    aa={o:load(o) for o in ALL};ps={}
    for o in ALL:
        ps[o]={t:np.load(ROOT.parent/'round17_specialists_20261103/champions'/t/f'prediction_{o}.npy') for t in TASKS[:5]}
    return aa,ps

def conditional(q,threshold):
    mu=np.log(q[4].clip(1));sd=((np.log(q[6].clip(1))-np.log(q[2].clip(1)))/1.0488010254).clip(.05,3)
    shift=mu-sd*sd;cut=np.log(threshold)
    z=shift-sd*ndtri_exp(log_ndtr((shift-cut)/sd)-np.log(2))
    return np.maximum(np.exp(z.clip(0,23)),threshold)

def basis(a,p,o,mode,cap):
    b=a['b'];low=1/(1+(b/1e4)**2);high=1-1/(1+(b/1e5)**2)
    groups=[low,(1-low)*(1-high),(1-low)*high];parts=[]
    for task in ['rmse','mape','masked1e4','masked1e5']:
        center=b
        if task.startswith('masked'):
            threshold=1e4 if task=='masked1e4' else 1e5
            if mode=='floor':center=np.maximum(b,threshold)
            elif mode=='distribution':center=conditional(a['q'],threshold)
            elif mode=='history':center=np.load(ROOT.parent/f'round17_specialists_20261103/empirical/{task}_r36/prediction_{o}.npy')
        delta=b*np.clip(np.log1p(p[task])-np.log1p(center),-cap,cap)
        for direction in [np.maximum(delta,0),np.minimum(delta,0)]:parts.extend(direction*g for g in groups)
    return np.stack(parts,-1)

def mature(d,aa,zz,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);t=np.arange(s,s+n);keep=t>=o-1152
        rows.append((d.values[s:s+n][keep],aa[s]['b'][:n][keep],zz[s][:n][keep],t[keep],np.full(keep.sum(),s)))
    return None if not rows else dict(zip(['y','b','z','t','group'],[np.concatenate(v) for v in zip(*rows)]))

def support(o):
    previous=[s for s in ORIGINS if s<o]
    if not previous:return np.zeros(289,bool)
    clocks=np.unique(np.concatenate([np.arange(s,min(s+289,o)) for s in previous])%288)
    lead=max(min(289,o-s) for s in previous)
    return (np.arange(289)<lead)&np.isin((o+np.arange(289))%288,clocks)

def fit(pack,objective):
    y,b,z,t,g=[pack[k] for k in ['y','b','z','t','group']];n=z.shape[-1]
    _,ix,c=np.unique(t,return_inverse=True,return_counts=True);w=1/c[ix]
    sets=[np.ones(len(y),bool)]+[g==s for s in np.unique(g)]
    funcs=[metric_function(y[s],b[s],z[s],w[s]) for s in sets]
    cache={};focus=np.array([0,1,3,4] if objective=='allow_mape' else [0,2,3,4] if objective=='allow_rmse' else list(range(5)))
    bounds=np.ones(5)*1.001
    if objective=='allow_mape':bounds[2]=1.01
    if objective=='allow_rmse':bounds[1]=1.01
    limits=np.r_[bounds,np.ones(5*(len(funcs)-1))*1.02]
    def calc(beta):
        key=tuple(beta)
        if cache.get('key')!=key:
            pairs=[f(beta) for f in funcs];cache.update(key=key,v=np.concatenate([v for v,j in pairs]),j=np.concatenate([j for v,j in pairs]))
        return cache['v'],cache['j']
    def loss(beta):
        v,j=calc(beta);v=v[focus];j=j[focus]
        if objective=='minimax':
            logits=40*(v-v.max());prob=np.exp(logits);prob/=prob.sum();value=v.max()+np.log(np.exp(logits).sum()/len(v))/40;grad=prob@j
        else:value=v.mean();grad=j.mean(0)
        return value+.002*np.dot(beta,beta),grad+.004*beta
    constraints=[dict(type='ineq',fun=lambda x:1-x.sum(),jac=lambda x:-np.ones(n)),
                 dict(type='ineq',fun=lambda x:limits-calc(x)[0],jac=lambda x:-calc(x)[1])]
    r=minimize(loss,np.zeros(n),jac=True,method='SLSQP',bounds=[(0,1)]*n,constraints=constraints,options=dict(maxiter=160,ftol=1e-9))
    accepted=bool(np.isfinite(r.x).all() and r.x.min()>=-1e-7 and r.x.sum()<=1.000001 and (calc(r.x)[0]<=limits+1e-6).all() and loss(r.x)[0]<1-1e-8)
    beta=r.x.clip(0) if accepted else np.zeros(n)
    return beta,dict(beta=beta.tolist(),accepted=accepted,solver_success=bool(r.success),message=str(r.message),
                    ratios=calc(beta)[0].tolist(),last_label=int(t.max()))

def run():
    d=Data();aa,pp=inputs();rows=[]
    for mode in ['raw','floor','distribution','history']:
        for cap in [.1,.25]:
            zz={o:basis(aa[o],pp[o],o,mode,cap) for o in ALL}
            for objective in ['mean','minimax','allow_mape','allow_rmse']:
                name=f'{mode}_c{cap}_{objective}';folder=OUT/'runs'/name;folder.mkdir(parents=True,exist_ok=True);ps={};records=[];start=time.monotonic()
                for o in ALL:
                    active=support(o)
                    if not active.any():ps[o]=aa[o]['b'].copy();records.append(dict(origin=o,fit=False));continue
                    pack=mature(d,aa,zz,o);beta,info=fit(pack,objective)
                    delta=zz[o]@beta;delta[~active]=0;ps[o]=np.maximum(aa[o]['b']+delta,1)
                    records.append(dict(origin=o,supported=int(active.sum()),**info))
                for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
                row=dict(name=name,mode=mode,cap=cap,objective=objective,records=records,seconds=time.monotonic()-start,source=sha(__file__),**assess(ps))
                write(folder/'result.json',row);rows.append(row);write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==32))
                print('CENTER18',name,row['comparison'],flush=True)

if __name__=='__main__':run()
