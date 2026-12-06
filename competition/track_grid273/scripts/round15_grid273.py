"""Grid273: bounded temporal level, shape and mature-residual corrections."""
import os
os.environ['TRACK']='grid273'
from common import *
from round05_fusion import metric_function
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
import argparse,time

OUT=ROOT.parent/'round15_grid273_20261102'
ORIGINS=[576,720,864,1008,1152,1439]
ALL=ORIGINS+[1728]

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def prepare():
    d=Data();records=[];(OUT/'prepared').mkdir(parents=True,exist_ok=True)
    for o in ALL:
        src=ROOT.parent/f'round12_gate_20261102/grid273/prepared/{o}.npz'
        with np.load(src) as f:p=f['p'].astype('float64')
        np.savez_compressed(OUT/'prepared'/f'{o}.npz',p=p,b=p[...,0]);records.append(dict(origin=o,path=src.relative_to(ROOT.parent).as_posix(),sha256=sha(src)))
    write(OUT/'inputs.json',dict(records=records,data=d.fingerprint,source=sha(__file__),exposed_history=True))

def block_mean(p,size):
    q=np.empty_like(p)
    for start in range(0,len(p),size):q[start:start+size]=p[start:start+size].mean(0)
    return q

def recent_bias(d,aa,o):
    ys=[];bs=[];ts=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);tt=np.arange(s,s+n);mask=tt>=o-72
        if mask.any():ys.append(d.values[s:s+n][mask]);bs.append(aa[s]['b'][:n][mask]);ts.extend(tt[mask])
    if not ts:return np.zeros(CELLS),np.zeros(CELLS)
    y=np.concatenate(ys);b=np.concatenate(bs);_,ix,c=np.unique(ts,return_inverse=True,return_counts=True);w=1/c[ix];w=w[:,None]
    raw=((y-b)*w).sum(0)/w.sum();log=((np.log1p(y)-np.log1p(b))*w).sum(0)/w.sum()
    return raw,log

def basis(d,aa,o,mode):
    a=aa[o];b=a['b'];p=a['p'];parts=[]
    if mode=='level':
        for size in [12,48]:
            base=block_mean(b,size)
            for i in range(1,5):parts.append(b*((block_mean(p[...,i],size)-base)/np.maximum(base,1)).clip(-.25,.25))
    elif mode=='shape':
        high=b/(b+1e5)
        for sigma in [1,3,6]:
            smooth=gaussian_filter1d(b,sigma,axis=0,mode='nearest');smooth*=b.sum(0)/smooth.sum(0).clip(1)
            for mask in [1-high,high]:
                z=np.clip(smooth-b,-.1*b,.1*b)*mask
                z-=b*z.sum(0)/b.sum(0).clip(1);parts.append(z)
    else:
        raw,log=recent_bias(d,aa,o)
        for decay in [12,72,288]:
            weight=np.exp(-np.arange(289)[:,None]/decay)
            parts += [np.clip(np.broadcast_to(raw,b.shape),-.2*b,.2*b)*weight,
                      np.clip(np.expm1(log.clip(-1,1))[None]*b,-.2*b,.2*b)*weight]
    z=np.stack(parts,-1)
    assert np.isfinite(z).all() and np.max(np.abs(z)/np.maximum(b[...,None],1))<=.250001
    return z

def mature(d,aa,zz,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);tt=np.arange(s,s+n);take=(tt>=o-1152)&(tt%3==0)
        if take.any():rows.append((d.values[s:s+n][take],aa[s]['b'][:n][take],zz[s][:n][take],tt[take],np.full(take.sum(),s)))
    if not rows:return None
    return dict(zip(['y','b','z','times','groups'],[np.concatenate(x) for x in zip(*rows)]))

def fit(pack,penalty):
    y,b,z,tt,gg=[pack[k] for k in ['y','b','z','times','groups']];_,ix,c=np.unique(tt,return_inverse=True,return_counts=True);w=1/c[ix];m=z.shape[-1]
    selections=[np.ones(len(y),bool)]+[gg==g for g in np.unique(gg) if (gg==g).sum()>=24]
    funcs=[metric_function(y[s],b[s],z[s],w[s]) for s in selections];cache={}
    def calc(beta):
        key=tuple(beta)
        if cache.get('key')!=key:
            pairs=[f(beta) for f in funcs];cache.update(key=key,v=np.concatenate([v for v,j in pairs]),j=np.concatenate([j for v,j in pairs]))
        return cache['v'],cache['j']
    def objective(beta):
        v,j=calc(beta);return v[:5].mean()+penalty*np.dot(beta,beta),j[:5].mean(0)+2*penalty*beta
    cons=[dict(type='ineq',fun=lambda x:.5-x.sum(),jac=lambda x:-np.ones(m)),dict(type='ineq',fun=lambda x:1.002-calc(x)[0],jac=lambda x:-calc(x)[1])]
    r=minimize(objective,np.zeros(m),jac=True,method='SLSQP',bounds=[(0,.25)]*m,constraints=cons,options=dict(maxiter=150,ftol=1e-10))
    accepted=bool(r.success and r.x.sum()<=.500001 and calc(r.x)[0].max()<=1.002001 and objective(r.x)[0]<1)
    beta=r.x if accepted else np.zeros(m)
    return beta,dict(beta=beta.tolist(),accepted=accepted,success=bool(r.success),message=str(r.message),last_label=int(tt.max()),fit_ratios=calc(r.x)[0].tolist())

def assess(ps,aa):
    d=Data();ss=[evaluate(d,o,ps[o]) for o in ORIGINS];rr=[evaluate(d,o,aa[o]['b']) for o in ORIGINS];c=compare(ss,rr)
    raw=sum(np.mean([s[k] for s in ss])<np.mean([s[k] for s in rr]) for k in KEYS)
    leave=[compare([s for j,s in enumerate(ss) if i!=j],[s for j,s in enumerate(rr) if i!=j]) for i in range(len(ss))]
    return dict(comparison=c,scores=ss,reference_scores=rr,raw_metric_wins=int(raw),qualifies=qualifies(c,6) and raw>=4,
                stable=all(v['gain_percent']>0 and v['metric_wins']>=4 for v in leave),leave_one_out=leave,
                mean_metrics={k:float(np.mean([s[k] for s in ss])) for k in KEYS})

def run():
    d=Data();aa={o:load(o) for o in ALL};rows=[]
    for mode in ['level','shape','recent']:
        zz={o:basis(d,aa,o,mode) for o in ALL}
        for penalty in [.001,.01,.1]:
            started=time.monotonic();ps={};records=[];name=f'{mode}_p{penalty}';folder=OUT/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
            for o,a in aa.items():
                pack=mature(d,aa,zz,o)
                if pack is None:ps[o]=a['b'].copy();records.append(dict(origin=o,fit=False));continue
                beta,info=fit(pack,penalty);delta=zz[o]@beta;support=max(min(289,o-s) for s in ORIGINS if s<o);delta[support:]=0
                ps[o]=np.maximum(a['b']+delta,1);records.append(dict(origin=o,support=support,**info))
                print('FIT15',name,o,info['accepted'],flush=True)
            for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
            row=dict(name=name,mode=mode,penalty=penalty,records=records,seconds=time.monotonic()-started,**assess(ps,aa),source=sha(__file__))
            write(folder/'result.json',row);rows.append(row);write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==9))
            print('RESULT15',name,row['comparison'],row['qualifies'],row['stable'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);args=p.parse_args();globals()[args.command]()
