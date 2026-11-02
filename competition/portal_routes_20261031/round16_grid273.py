"""State residuals under five-metric max-risk optimization (no MAPE priority)."""
import os
os.environ['TRACK']='grid273'
from common import *
from scipy.optimize import minimize
import argparse,time

OUT=ROOT.parent/'round16_grid273_20261102'
ORIGINS=[576,720,864,1008,1152,1439];ALL=ORIGINS+[1728]

def metric_function(y,b,z,weights):
    """Exact scoring of the same >=1 output used by prediction/export."""
    w=np.broadcast_to(weights[:,None],b.shape);den=w.sum()
    masks=[y>0,y>=1e4,y>=1e5]
    mw=[w*mask/np.maximum(y,1)*100/max((w*mask).sum(),1) for mask in masks]
    def raw(beta):
        unbounded=b+np.einsum('tck,k->tc',z,beta);p=np.maximum(unbounded,1);active=unbounded>1
        e=p-y;absolute=abs(e);sign=np.sign(e)*active;rmse=np.sqrt((w*e*e).sum()/den)
        v=np.array([(w*absolute).sum()/den,rmse,*[(v*absolute).sum() for v in mw]])
        j=np.stack([np.einsum('tc,tck->k',w*sign,z)/den,np.einsum('tc,tck->k',w*e*active,z)/den/max(rmse,1e-12),
                    *[np.einsum('tc,tck->k',v*sign,z) for v in mw]])
        return v,j
    reference=raw(np.zeros(z.shape[-1]))[0]
    def normalized(beta):
        v,j=raw(beta);return v/reference,j/reference[:,None]
    return normalized

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def prepare():
    (OUT/'prepared').mkdir(parents=True,exist_ok=True);records=[]
    for o in ALL:
        path=ROOT.parent/f'round15_grid273_20261102/prepared/{o}.npz'
        with np.load(path) as f:np.savez_compressed(OUT/'prepared'/f'{o}.npz',b=f['b'],p=f['p'])
        records.append(dict(origin=o,path=path.relative_to(ROOT.parent).as_posix(),sha256=sha(path)))
    write(OUT/'inputs.json',dict(records=records,data=Data().fingerprint,exposed_history=True))

def basis(d,o,a,mode):
    b=a['b'];v=d.values[:o];shape=b.shape
    def tile(x):return np.broadcast_to(x,shape)
    def ratio(x):return ((np.log1p(x)-np.log1p(b))/4).clip(-1,1)
    lead=tile(np.arange(289)[:,None]/288)
    means=[v[-n:].mean(0) for n in [12,72,288]]
    state=[ratio(tile(x)) for x in means]+[ratio(seasonal(v,o))]
    state += [tile(np.tanh(v[-288:].std(0)/np.maximum(means[-1],1))-0.5),tile((v[-288:]==0).mean(0)),
              tile(((v[-288:]>0)&(v[-288:]<100)).mean(0)),tile(np.tanh(np.log1p(means[0])-np.log1p(means[-1])))]
    logs=np.log1p(a['p'][...,1:]);state += [((np.median(logs,-1)-np.log1p(b))/4).clip(-1,1),np.tanh(logs.std(-1))]
    core=[np.ones(shape),tile(d.clock[o:o+289,0,None]),tile(d.clock[o:o+289,1,None]),2*lead-1]
    if mode=='state':parts=core+state
    else:
        low=1/(1+(b/1e4)**2);high=1-1/(1+(b/1e5)**2);mid=1-low-high
        parts=core+[x*g for x in state for g in [low,mid,high]]
    z=.1*b[...,None]*np.stack(parts,-1)
    assert np.isfinite(z).all() and (abs(z)<=.100001*b[...,None]).all()
    return z

def mature(d,aa,zz,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);tt=np.arange(s,s+n);take=tt>=o-1152
        if take.any():rows.append((d.values[s:s+n][take],aa[s]['b'][:n][take],zz[s][:n][take],tt[take],np.full(take.sum(),s)))
    if not rows:return None
    return dict(zip(['y','b','z','times','groups'],[np.concatenate(x) for x in zip(*rows)]))

def fit(pack,penalty,objective):
    y,b,z,tt,gg=[pack[k] for k in ['y','b','z','times','groups']];_,ix,c=np.unique(tt,return_inverse=True,return_counts=True);w=1/c[ix];m=z.shape[-1]
    selections=[np.ones(len(y),bool)]+[gg==g for g in np.unique(gg)]
    funcs=[metric_function(y[s],b[s],z[s],w[s]) for s in selections];cache={}
    def calc(beta):
        key=tuple(beta)
        if cache.get('key')!=key:
            pairs=[f(beta) for f in funcs];cache.update(key=key,v=np.concatenate([v for v,j in pairs]),j=np.concatenate([j for v,j in pairs]))
        return cache['v'],cache['j']
    def loss(x):
        return x[-1]+penalty*np.dot(x[:m],x[:m]),np.r_[2*penalty*x[:m],np.zeros(m),1.]
    size=2*m+1;lin=np.zeros((2*m+1,size));lin[:m,:m]=-np.eye(m);lin[:m,m:2*m]=np.eye(m);lin[m:2*m,:m]=np.eye(m);lin[m:2*m,m:2*m]=np.eye(m);lin[-1,m:2*m]=-1
    offset=np.zeros(2*m+1);offset[-1]=.5
    def guard(x):return 1.002-calc(x[:m])[0]
    def gj(x):return np.pad(-calc(x[:m])[1],((0,0),(0,m+1)))
    def risk(x):
        v=calc(x[:m])[0];return x[-1]-(v[:5] if objective=='pooled' else v)
    def rj(x):
        j=calc(x[:m])[1];j=j[:5] if objective=='pooled' else j
        jac=np.pad(-j,((0,0),(0,m+1)));jac[:,-1]=1;return jac
    r=minimize(loss,np.r_[np.zeros(2*m),1.],jac=True,method='SLSQP',bounds=[(-.1,.1)]*m+[(0,.1)]*m+[(0,2)],
        constraints=[dict(type='ineq',fun=lambda x:offset+lin@x,jac=lambda x:lin),dict(type='ineq',fun=guard,jac=gj),dict(type='ineq',fun=risk,jac=rj)],options=dict(maxiter=180,ftol=1e-10))
    v,j=calc(r.x[:m]);accepted=bool(r.success and abs(r.x[:m]).sum()<=.500001 and v.max()<=1.002001 and v[:5].max()<=1.000001 and risk(r.x).min()>=-1e-6 and loss(r.x)[0]<1-1e-8)
    beta=r.x[:m] if accepted else np.zeros(m)
    return beta,dict(beta=beta.tolist(),accepted=accepted,success=bool(r.success),message=str(r.message),last_label=int(tt.max()),fit_ratios=v.tolist(),objective=float(loss(r.x)[0]))

def assess(ps,aa):
    d=Data();ss=[evaluate(d,o,ps[o]) for o in ORIGINS];rr=[evaluate(d,o,aa[o]['b']) for o in ORIGINS];c=compare(ss,rr)
    raw=int(sum(np.mean([s[k] for s in ss])<np.mean([s[k] for s in rr]) for k in KEYS))
    leave=[compare([s for j,s in enumerate(ss) if i!=j],[s for j,s in enumerate(rr) if i!=j]) for i in range(len(ss))]
    return dict(comparison=c,scores=ss,reference_scores=rr,raw_metric_wins=int(raw),qualifies=qualifies(c,6) and raw>=4,
        all_five=qualifies(c,6) and raw==5 and c['metric_wins']==5,stable=all(v['gain_percent']>0 and v['metric_wins']>=4 for v in leave),leave_one_out=leave,
        mean_metrics={k:float(np.mean([s[k] for s in ss])) for k in KEYS})

def run():
    d=Data();aa={o:load(o) for o in ALL};rows=[]
    for mode in ['state','regime']:
        zz={o:basis(d,o,a,mode) for o,a in aa.items()}
        for objective in ['pooled','blocks']:
            for penalty in [.001,.01]:
                ps={};records=[];name=f'{mode}_{objective}_p{penalty}';folder=OUT/'runs'/name;folder.mkdir(parents=True,exist_ok=True);started=time.monotonic()
                for o,a in aa.items():
                    pack=mature(d,aa,zz,o)
                    if pack is None:ps[o]=a['b'].copy();records.append(dict(origin=o,fit=False));continue
                    beta,info=fit(pack,penalty,objective);delta=zz[o]@beta;support=max(min(289,o-s) for s in ORIGINS if s<o);delta[support:]=0
                    ps[o]=np.maximum(a['b']+delta,1);records.append(dict(origin=o,support=support,**info));print('FIT16',name,o,info['accepted'],flush=True)
                for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
                row=dict(name=name,mode=mode,objective=objective,penalty=penalty,records=records,seconds=time.monotonic()-started,**assess(ps,aa),source=sha(__file__))
                write(folder/'result.json',row);rows.append(row);write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==8))
                print('RESULT16',name,row['comparison'],row['all_five'],row['qualifies'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);args=p.parse_args();globals()[args.command]()
