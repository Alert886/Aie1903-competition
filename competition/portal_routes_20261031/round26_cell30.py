"""Causal, cross-cell early-expert fusion with explicit middle-flow risk bounds."""
import os
os.environ['TRACK']='cell30'
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from common import *
from scipy.optimize import minimize
from scipy.special import expit
import time,itertools

OUT=ROOT.parent/'round26_cell30_20261103'
ORIGINS=[576,720,864,1008,1152,1439];ALL=ORIGINS+[1728]
NAMES=['first','anti','round06']
CONFIGS=[dict(name=f'{gate}_{loss}_{guard}',gate=gate,loss=loss,guard=guard)
    for gate,loss,guard in itertools.product(['soft','cdf'],['equal','recover'],['global','middle','blocks'])]

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def prepare():
    (OUT/'prepared').mkdir(parents=True,exist_ok=True);records=[]
    for o in ALL:
        src=ROOT.parent/f'round25_cell30_20261103/prepared/{o}.npz'
        old=RUN/f'reference_recovery_20261101/first_{o}.npy'
        with np.load(src) as f:b=f['b'];anti=f['anti'];r06=f['r06']
        first=np.load(old);p=np.stack([first,anti,r06],-1)
        z=np.clip(p-b[...,None],-.1*b[...,None],.1*b[...,None])
        np.savez_compressed(OUT/'prepared'/f'{o}.npz',b=b,p=p,z=z,first=first,anti=anti,r06=r06)
        records.append(dict(origin=o,sources=[dict(path=x.relative_to(ROOT.parent).as_posix(),sha256=sha(x)) for x in [src,old]]))
    write(OUT/'inputs.json',dict(records=records,experts=NAMES,data=Data().fingerprint))

def mature(d,aa,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);a=aa[s]
        rows.append((d.values[s:s+n],a['b'][:n],a['z'][:n],np.arange(s,s+n)))
    return None if not rows else dict(zip(['y','b','z','times'],[np.concatenate(v) for v in zip(*rows)]))

def support(o):
    previous=[s for s in ORIGINS if s<o]
    if not previous:return np.zeros(289,bool)
    clocks=np.unique(np.concatenate([np.arange(s,min(s+289,o)) for s in previous])%288)
    lead=max(min(289,o-s) for s in previous)
    return (np.arange(289)<lead)&np.isin((o+np.arange(289))%288,clocks)

def weights(times,ncells):
    _,ix,count=np.unique(times,return_inverse=True,return_counts=True)
    return np.broadcast_to(1/count[ix,None],(len(times),ncells)).copy()

def calibration(y,b,w):
    r=(np.log1p(y)-np.log1p(b)).ravel();ww=w.ravel();ix=np.argsort(r,kind='stable')
    r=r[ix];ww=ww[ix];cdf=(np.cumsum(ww)-.5*ww)/ww.sum()
    return np.interp(np.linspace(.005,.995,101),cdf,r).tolist()

def gates(b,mode,cal):
    if mode=='soft':
        lower=expit((np.log(3e5+1)-np.log1p(b))/.2)
        upper=expit((np.log(1e6+1)-np.log1p(b))/.2)
    else:
        # Quantile knots from mature training residuals; never future outcomes.
        knots=np.asarray(cal);unique,index,counts=np.unique(knots,return_index=True,return_counts=True)
        prob=np.linspace(.005,.995,101);cdf=np.array([prob[i:i+n].mean() for i,n in zip(index,counts)])
        lower=np.interp(np.log(3e5+1)-np.log1p(b),unique,cdf,left=0,right=1)
        upper=np.interp(np.log(1e6+1)-np.log1p(b),unique,cdf,left=0,right=1)
    return np.stack([lower,upper-lower,1-upper],-1)

def design(b,z,mode,cal):
    return (gates(b,mode,cal)[..., :,None]*z[...,None,:]).reshape(*b.shape,9)

class Risk:
    """Weighted exact relative MAE, RMSE, MAPE, two masked, middle three."""
    def __init__(self,y,b,x,w):
        self.y=y.ravel();self.b=b.ravel();self.x=x.reshape(-1,9)
        y=self.y;w=w.ravel();middle=(y>=3e5)&(y<1e6)
        ms=[np.ones_like(y),np.ones_like(y),y>0,y>=3e5,y>=1e6,middle,middle,middle]
        self.a=np.array([w*m/max((w*m).sum(),1e-30) for m in ms])
        self.kind=['abs','square','rel','rel','rel','abs','square','rel']
        self.base=self.raw(np.zeros(9))[0]
        assert (self.base>0).all()
    def raw(self,c):
        e=self.b+self.x@c-self.y;ae=abs(e);sg=np.sign(e);vs=[];gs=[]
        for a,kind in zip(self.a,self.kind):
            if kind=='square':
                val=np.sqrt(a@(e*e));grad=(a*e)@self.x/max(val,1e-30)
            else:
                q=a/np.maximum(self.y,1) if kind=='rel' else a
                val=q@ae;grad=(q*sg)@self.x
            vs.append(val);gs.append(grad)
        return np.array(vs),np.array(gs)
    def calculate(self,c):
        v,g=self.raw(c);return v/self.base,g/self.base[:,None]

def train(pack,cells,cfg):
    y=pack['y'][:,cells];b=pack['b'][:,cells];z=pack['z'][:,cells]
    w=weights(pack['times'],int(cells.sum()));cal=calibration(y,b,w)
    x=design(b,z,cfg['gate'],cal);risk=Risk(y,b,x,w)
    objective=np.array([.2]*5 if cfg['loss']=='equal' else [.25,.25,.25,.125,.125])
    guards=[(risk,np.arange(5 if cfg['guard']=='global' else 8))]
    if cfg['guard']=='blocks':
        for half in [0,1]:
            take=(pack['times']//144)%2==half
            guards.append((Risk(y[take],b[take],x[take],w[take]),np.array([5,6,7])))
    sums=np.zeros((3,9))
    for j in range(3):sums[j,j*3:(j+1)*3]=1
    def fun(c):
        v,g=risk.calculate(c)
        return objective@v[:5]+.01*(c*c).sum(),objective@g[:5]+.02*c
    def con(c):return np.concatenate([.5-sums@c]+[1-r.calculate(c)[0][ix] for r,ix in guards])
    def jac(c):return np.concatenate([-sums]+[-r.calculate(c)[1][ix] for r,ix in guards])
    result=minimize(fun,np.zeros(9),jac=True,method='SLSQP',bounds=[(0,.5)]*9,
        constraints=[dict(type='ineq',fun=con,jac=jac)],options=dict(maxiter=150,ftol=1e-10))
    c=result.x;violation=float(max(0,-con(c).min()))
    accepted=bool(result.success and violation<=1e-7 and fun(c)[0]<=1+1e-10)
    if not accepted:c=np.zeros(9)
    return dict(coefficients=c.tolist(),calibration=cal,success=bool(result.success),accepted=accepted,
        message=str(result.message),iterations=int(result.nit),violation=violation,
        training_ratios=risk.calculate(c)[0].tolist(),objective=float(fun(c)[0]))

def apply(a,model,cfg,cells):
    x=design(a['b'][:,cells],a['z'][:,cells],cfg['gate'],model['calibration'])
    return x@np.asarray(model['coefficients'])

def assess(d,aa,ps,reference='b'):
    ss=[metrics(d.values[o:o+289],ps[o]) for o in ORIGINS];rr=[metrics(d.values[o:o+289],aa[o][reference]) for o in ORIGINS]
    c=compare(ss,rr);means={k:float(np.mean([s[k] for s in ss])) for k in KEYS}
    raw=sum(means[k]<np.mean([r[k] for r in rr]) for k in KEYS)
    leave=[compare([s for j,s in enumerate(ss) if j!=i],[r for j,r in enumerate(rr) if j!=i]) for i in range(6)]
    stable=all(q['metric_wins']>=4 and q['gain_percent']>0 for q in leave)
    bands=[]
    for name,lo,hi in [('low',0,3e5),('middle',3e5,1e6),('high',1e6,np.inf)]:
        ratios=[]
        for o in ORIGINS:
            y=d.values[o:o+289];m=(y>=lo)&(y<hi);s=metrics(y[m],ps[o][m]);r=metrics(y[m],aa[o][reference][m])
            ratios.append([s[k]/r[k] for k in KEYS[:3]])
        bands.append(dict(name=name,gains=dict(zip(KEYS[:3],(100*(1-np.mean(ratios,0))).tolist()))))
    protects=all(c['metric_gains'][k]>=0 for k in KEYS[3:]) and all(g>=0 for g in bands[1]['gains'].values())
    return dict(scores=ss,mean_metrics=means,comparison=c,raw_metric_wins=int(raw),leave_one_out=leave,stable=stable,bands=bands,
        protects=protects,qualifies=bool(qualifies(c,6) and raw>=4 and stable and protects))

def run():
    d=Data();aa={o:load(o) for o in ALL};rows=[]
    write(OUT/'protocol.json',dict(configs=CONFIGS,seed=42,source=sha(__file__),reference='Round11',track=TRACK,
        thresholds=THRESHOLDS,exposed_history=True,automatic_submission=False))
    for cfg in CONFIGS:
        folder=OUT/'runs'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():rows.append(read(folder/'result.json'));continue
        start=time.monotonic();ps={};records=[]
        for o,a in aa.items():
            pack=mature(d,aa,o);rec=dict(origin=o);delta=np.zeros_like(a['b'])
            if pack is None or len(np.unique(pack['times']))<288:rec['fallback']=True
            else:
                models=[]
                for g in range(5):
                    traincells=np.arange(30)%5!=g;target=~traincells
                    model=train(pack,traincells,cfg);models.append(model);delta[:,target]=apply(a,model,cfg,target)
                delta[~support(o)]=0
                write(folder/f'models_{o}.json',models)
                rec.update(last_label=int(pack['times'].max()),accepted=sum(m['accepted'] for m in models),
                    nonzero=int(sum(np.max(m['coefficients'])>1e-10 for m in models)))
            p=a['b']+delta;ps[o]=p
            assert p.shape==(289,30) and np.isfinite(p).all() and p.min()>=0
            assert np.max(abs(delta)/np.maximum(a['b'],1))<=.050001
            np.save(folder/f'prediction_{o}.npy',p);records.append(rec)
        row=dict(**cfg,records=records,seconds=time.monotonic()-start,vs_round11=assess(d,aa,ps))
        row['promoted']=row['vs_round11']['qualifies'];write(folder/'result.json',row);rows.append(row)
        write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==len(CONFIGS)))
        print('ROUND26',cfg['name'],row['vs_round11']['comparison'],'middle',row['vs_round11']['bands'][1], 'promoted',row['promoted'],flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);a=p.parse_args();globals()[a.command]()
