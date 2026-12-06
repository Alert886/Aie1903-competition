"""Small, signed, bounded residual correction of frozen Cell30 Round11 forecasts."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['TRACK']='cell30'
from common import *
from round26_cell30 import assess, support
from round27_data import weights
from round27_gate import Risk
from scipy.optimize import minimize
import itertools,time,platform,scipy

OUT=ROOT.parent/'round28_cell30_20261103'
ORIGINS=[576,720,864,1008,1152,1439];ALL=ORIGINS+[1728]
CONFIGS=[dict(name=f'{kind}_cap{cap}_l2{reg}',kind=kind,cap=cap,l2=reg)
         for kind,cap,reg in itertools.product(['level','history','curve'],[.02,.05],[.01,.1])]
DIM={'level':2,'history':4,'curve':8}

def envelope(b):
    z=np.log(np.maximum(b,1));low=np.clip((z-np.log(1.5e5))/np.log(2),0,1)
    high=np.clip((np.log(2e6)-z)/np.log(2),0,1)
    smooth=lambda a:a*a*(3-2*a)
    return smooth(low)*smooth(high)

def features(d,o,b):
    v=d.values[:o];tile=lambda x:np.broadcast_to(x,b.shape)
    seasonal_log=np.log1p(seasonal(v,o))
    level=np.tanh((np.log1p(b)-np.log(np.sqrt(3e5*1e6)))/np.log(2))
    recent=tile(np.tanh(np.log((v[-24:].mean(0)+1)/(v[-288:].mean(0)+1))))
    # Gradient is of the already known forecast curve, never of future observations.
    smoothed=(np.pad(b,((3,3),(0,0)),mode='edge'))
    smoothed=sum(smoothed[i:i+289] for i in range(7))/7
    slope=np.tanh(12*np.gradient(smoothed,axis=0)/np.maximum(b,1))
    return np.stack([np.ones_like(b),level,np.tanh(seasonal_log-np.log1p(b)),recent,
        tile(d.clock[o:o+289,0,None]),tile(d.clock[o:o+289,1,None]),slope,tile(np.arange(289)[:,None]/144-1)],-1)

def prepare(d):
    aa={};records=[]
    for o in ALL:
        source=ROOT.parent/f'round27_cell30_20261103/prepared/{o}.npz'
        with np.load(source) as f:b=f['b'].copy()
        a=dict(b=b,x=features(d,o,b));aa[o]=a
        (OUT/'prepared').mkdir(parents=True,exist_ok=True)
        np.savez_compressed(OUT/f'prepared/{o}.npz',**a)
        records.append(dict(origin=o,source=source.relative_to(ROOT.parent).as_posix(),sha256=sha(source)))
    write(OUT/'inputs.json',dict(records=records,data=d.fingerprint,reference='Round11'))
    return aa

def load_all():
    aa={}
    for o in ALL:
        with np.load(OUT/f'prepared/{o}.npz') as f:aa[o]={k:f[k] for k in f.files}
    return aa

def mature(d,aa,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);a=aa[s]
        rows.append((d.values[s:s+n],a['b'][:n],a['x'][:n],np.arange(s,s+n)))
    return None if not rows else dict(zip(['y','b','x','t'],[np.concatenate(v) for v in zip(*rows)]))

def design(b,x,cfg):
    return cfg['cap']*b[...,None]*envelope(b)[...,None]*x[...,:DIM[cfg['kind']]]

def fit(pack,cells,take,cfg):
    y=pack['y'][take][:,cells];b=pack['b'][take][:,cells]
    x=design(b,pack['x'][take][:,cells],cfg);risk=Risk(y,b,x,weights(pack['t'][take],int(cells.sum())))
    n=x.shape[-1];objective=np.array([.2]*5+[.1]*3);limits=np.array([1.005]*3+[1.]*5)
    signed=lambda q:q[:n]-q[n:]
    def fun(q):
        theta=signed(q);v,g=risk.calc(theta)
        val=objective@v+cfg['l2']*(theta@theta);grad=objective@g+2*cfg['l2']*theta
        return val,np.r_[grad,-grad]
    def con(q):return np.r_[1-q.sum(),limits-risk.calc(signed(q))[0]]
    def jac(q):
        g=risk.calc(signed(q))[1]
        return np.concatenate([-np.ones((1,2*n)),np.column_stack([-g,g])])
    res=minimize(fun,np.zeros(2*n),jac=True,method='SLSQP',bounds=[(0,1)]*(2*n),
        constraints=[dict(type='ineq',fun=con,jac=jac)],options=dict(maxiter=100,ftol=1e-9))
    violation=float(max(0,-con(res.x).min()))
    accepted=bool(res.success and violation<=1e-7 and fun(res.x)[0]<=objective.sum()+1e-10)
    theta=signed(res.x) if accepted else np.zeros(n)
    return dict(theta=theta.tolist(),accepted=accepted,success=bool(res.success),message=str(res.message),
        violation=violation,iterations=int(res.nit),training_ratios=risk.calc(theta)[0].tolist())

def validation_good(r):
    r=np.asarray(r)
    return bool((r[:5]<1).sum()>=4 and r[:5].mean()<1 and r[:5].max()<=1.005 and r[3:].max()<=1)

def delta(a,targets,model,cfg):
    return design(a['b'][:,targets],a['x'][:,targets],cfg)@np.asarray(model['theta'])

def run():
    d=Data();aa=prepare(d)
    write(OUT/'protocol.json',dict(configs=CONFIGS,source=sha(__file__),plan=sha(ROOT/'ROUND28_CELL30_PLAN.md'),
        seed=42,deterministic_optimizer=True,reference='Round11',exposed_history=True,automatic_submission=False,
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
    rows=[]
    for cfg in CONFIGS:
        folder=OUT/'runs'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():rows.append(read(folder/'result.json'));continue
        tick=time.monotonic();preds={m:{} for m in ['direct','guarded']};records=[]
        for o,a in aa.items():
            pack=mature(d,aa,o);dd=np.zeros_like(a['b']);gg=dd.copy();rec=dict(origin=o)
            if pack is None or len(np.unique(pack['t']))<288:rec['fallback']=True
            else:
                unique=np.unique(pack['t']);cut=unique[-len(unique)//3]
                train=pack['t']<cut;valid=~train;full=np.ones(len(pack['t']),bool);models=[]
                for group in range(5):
                    cells=np.arange(30)%5!=group;targets=~cells
                    inner=fit(pack,cells,train,cfg)
                    bv=pack['b'][valid][:,cells];xv=design(bv,pack['x'][valid][:,cells],cfg)
                    r=Risk(pack['y'][valid][:,cells],bv,xv,weights(pack['t'][valid],int(cells.sum()))).calc(np.array(inner['theta']))[0]
                    good=validation_good(r)
                    model=fit(pack,cells,full,cfg)
                    model.update(group=group,inner_fit=inner,validation_ratios=r.tolist(),guard_accepted=good,inner_cut=int(cut))
                    dd[:,targets]=delta(a,targets,model,cfg)
                    if good:gg[:,targets]=dd[:,targets]
                    models.append(model)
                dd[~support(o)]=0;gg[~support(o)]=0
                write(folder/f'models_{o}.json',models)
                rec.update(last_label=int(pack['t'].max()),inner_cut=int(cut),groups_accepted=sum(m['guard_accepted'] for m in models))
            for mode,correction in [('direct',dd),('guarded',gg)]:
                p=a['b']+correction
                assert np.isfinite(p).all() and p.min()>=0
                assert np.max(abs(p-a['b'])/np.maximum(a['b'],1))<=cfg['cap']+1e-7
                dest=folder/mode;dest.mkdir(exist_ok=True);np.save(dest/f'prediction_{o}.npy',p);preds[mode][o]=p
            records.append(rec)
        row=dict(**cfg,seconds=time.monotonic()-tick,records=records,**{m:assess(d,aa,p) for m,p in preds.items()})
        row['promoted']=row['guarded']['qualifies'];write(folder/'result.json',row);rows.append(row)
        write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==len(CONFIGS)))
        print('ROUND28',cfg['name'],json.dumps({m:row[m]['comparison'] for m in preds}),flush=True)
    write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==len(CONFIGS)))

if __name__=='__main__':run()
