"""MAE/RMSE-only convex expert blending; no submission calls."""
from round17_specialists import Data,ROOT,ALL,ORIGINS,KEYS,np,pd,write,read,sha,metrics,csv
from round21_shared import parents
from scipy.optimize import minimize
import time

OUT=ROOT.parent/'round24_dual_20261103'
CONFIGS=([dict(name=f'fixed_w{w}',kind='fixed',weight=w) for w in [0.,.25,.5,.75,1.]]+
 [dict(name=f'peak_t{int(t)}_w{w}',kind='peak',threshold=t,weight=w) for t in [1e5,3e5,1e6] for w in [.25,.5,1.]]+
 [dict(name=f'adaptive_scale{int(scale)}_l2{reg}',kind='adaptive',scale=scale,reg=reg) for scale in [False,True] for reg in [.0005,.005]])

def inputs():
    aa={}
    for o in ALL:
        aa[o]={t:np.load(ROOT.parent/f'round17_specialists_20261103/champions/{t}/prediction_{o}.npy') for t in ['mae','rmse']}
        aa[o]['ref']=np.load(ROOT.parent/f'round16_grid273_20261102/support/regime_blocks_p0.001_clock_support/prediction_{o}.npy')
    return aa

def gates(b):
    low=1/(1+(b/1e4)**2);high=1-1/(1+(b/1e6)**2)
    return np.stack([low,(1-low)*(1-high),(1-low)*high],-1)

def forward(b,r,g,beta,scale):
    w=g@beta[:3];blend=b+(r-b)*w
    factor=1+.02*(g@beta[3:]) if scale else 1.
    return blend*factor

def mature(d,aa,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);rows.append((d.values[s:s+n],aa[s]['mae'][:n],aa[s]['rmse'][:n],np.arange(s,s+n)))
    return None if not rows else dict(zip(['y','b','r','times'],[np.concatenate(v) for v in zip(*rows)]))

def objective(pack,train,scale):
    y,b,r=[pack[k][:,train] for k in ['y','b','r']];g=gates(b)
    _,ix,count=np.unique(pack['times'],return_inverse=True,return_counts=True);w=np.broadcast_to(1/count[ix,None],b.shape);den=w.sum()
    ref=np.array([(w*abs(b-y)).sum()/den,np.sqrt((w*(b-y)**2).sum()/den)]);cache={}
    def f(beta):
        if 'beta' not in cache or not np.array_equal(beta,cache['beta']):
            blend=b+(r-b)*(g@beta[:3]);factor=1+.02*(g@beta[3:]) if scale else np.ones_like(b)
            p=blend*factor;e=p-y;z=(r-b)[...,None]*g*factor[...,None]
            if scale:z=np.concatenate([z,.02*blend[...,None]*g],-1)
            rm=np.sqrt((w*e*e).sum()/den)
            v=np.array([(w*abs(e)).sum()/den,rm])/ref
            j=np.stack([np.einsum('tc,tck->k',w*np.sign(e),z)/den,np.einsum('tc,tck->k',w*e,z)/den/max(rm,1e-12)])/ref[:,None]
            cache.update(beta=beta.copy(),value=v,jac=j)
        return cache['value'],cache['jac']
    return f

def fit(pack,train,scale,reg):
    f=objective(pack,train,scale);n=6 if scale else 3;limits=np.array([1.002,1.])
    def fun(beta):
        v,j=f(beta);return v.mean()+reg*np.dot(beta,beta),j.mean(0)+2*reg*beta
    result=minimize(fun,np.zeros(n),jac=True,method='SLSQP',bounds=[(0,1)]*3+([(-1,1)]*3 if scale else []),
        constraints=[dict(type='ineq',fun=lambda v:limits-f(v)[0],jac=lambda v:-f(v)[1])],options=dict(maxiter=120,ftol=1e-10))
    beta=result.x;accepted=bool(result.success and np.isfinite(beta).all() and (f(beta)[0]<=limits+1e-7).all() and fun(beta)[0]<1-1e-9)
    if not accepted:beta=np.zeros(n)
    return beta,dict(success=bool(result.success),accepted=accepted,message=str(result.message),ratios=f(beta)[0].tolist(),last_label=int(pack['times'].max()))

def infer(a,parent,coeff,scale):
    p=np.empty_like(a['mae']);g=gates(a['mae'])
    for group in range(5):
        take=parent%5==group;p[:,take]=forward(a['mae'][:,take],a['rmse'][:,take],g[:,take],coeff[group],scale)
    return p

def assess(d,aa,ps):
    scores=[metrics(d.values[o:o+289],ps[o]) for o in ORIGINS]
    refs=[metrics(d.values[o:o+289],aa[o]['ref']) for o in ORIGINS]
    old=[metrics(d.values[o:o+289],aa[o]['mae']) for o in ORIGINS]
    def compare_two(rr):
        ratios=np.array([[s[k]/r[k] for k in KEYS] for s,r in zip(scores,rr)])
        two=ratios[:,:2];leave=[100*(1-np.delete(two,i,0).mean(0)) for i in range(6)]
        raw=[np.mean([s[k] for s in scores])<np.mean([r[k] for r in rr]) for k in KEYS[:2]]
        qualified=bool((two.mean(0)<1).all() and (two.mean(1)<1).sum()>3 and all((v>0).all() for v in leave) and two.max()<=1.02 and all(raw))
        return dict(gain_percent=float(100*(1-two.mean())),metric_gains=dict(zip(KEYS,(100*(1-ratios.mean(0))).tolist())),
            fold_gains=(100*(1-two.mean(1))).tolist(),fold_wins=int((two.mean(1)<1).sum()),
            leave_one_out_gains=[v.tolist() for v in leave],qualifies=qualified)
    return dict(scores=scores,mean_metrics={k:float(np.mean([s[k] for s in scores])) for k in KEYS},
        vs_round16=compare_two(refs),vs_previous_mae=compare_two(old))

def run():
    d=Data();aa=inputs();parent=parents(d);OUT.mkdir(exist_ok=True)
    write(OUT/'protocol.json',dict(configs=CONFIGS,source=sha(__file__),data=d.fingerprint,selection='equal relative MAE/RMSE vs Round16',
        seed=42,other_metrics_not_used=True,exposed_history=True,automatic_submission=False))
    rows=[]
    for cfg in CONFIGS:
        folder=OUT/'runs'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():rows.append(read(folder/'result.json'));continue
        start=time.monotonic();ps={};records=[]
        for o,a in aa.items():
            b=a['mae'];r=a['rmse'];rec=dict(origin=o)
            if cfg['kind']=='fixed':ps[o]=(1-cfg['weight'])*b+cfg['weight']*r
            elif cfg['kind']=='peak':
                w=cfg['weight']/(1+(cfg['threshold']/np.maximum(b,1))**2);ps[o]=(1-w)*b+w*r
            else:
                pack=mature(d,aa,o)
                if pack is None or len(np.unique(pack['times']))<288:ps[o]=b.copy();rec['fallback']=True
                else:
                    coeff=[];fits=[]
                    for group in range(5):
                        beta,info=fit(pack,parent%5!=group,cfg['scale'],cfg['reg']);coeff.append(beta);fits.append(info)
                    ps[o]=infer(a,parent,np.array(coeff),cfg['scale']);rec.update(coefficients=np.array(coeff).tolist(),fits=fits)
            assert np.isfinite(ps[o]).all() and ps[o].min()>=0
            np.save(folder/f'prediction_{o}.npy',ps[o]);records.append(rec)
        row=dict(**cfg,records=records,seconds=time.monotonic()-start,**assess(d,aa,ps));rows.append(row)
        write(folder/'result.json',row);write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==len(CONFIGS)))
        print('ROUND24',cfg['name'],'gain',row['vs_round16']['gain_percent'],'metrics',row['vs_round16']['metric_gains'],
              'folds',row['vs_round16']['fold_wins'],'eligible',row['vs_round16']['qualifies'],flush=True)

if __name__=='__main__':run()
