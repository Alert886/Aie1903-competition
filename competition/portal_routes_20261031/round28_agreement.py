"""Follow-up to observed flow misrouting: historical agreement and tail guards."""
from round28_residual import *
import round28_residual as core
OUT=core.OUT/'agreement'
CONFIGS=[dict(name=f'{gate}_cap{cap}_{loss}',kind='curve',cap=cap,l2=.01,gate=gate,loss=loss)
         for gate,cap,loss in itertools.product(['agreement','core'],[.02,.05],['equal','middle'])]

def historical_agreement(d,o):
    result=[]
    for h in range(289):
        times=np.arange(o+h-288,-1,-288)
        indices=(times[:,None]+np.arange(-6,7)[None,:]).ravel()
        indices=indices[(indices>=0)&(indices<o)]
        assert len(indices)
        result.append(envelope(d.values[indices]).mean(0)**2)
    return np.array(result)

def prepare(d):
    aa=core.load_all();records=[]
    for o,a in aa.items():
        a['x']=np.concatenate([a['x'],historical_agreement(d,o)[...,None]],-1)
        (OUT/'prepared').mkdir(parents=True,exist_ok=True)
        np.savez_compressed(OUT/f'prepared/{o}.npz',**a)
    return aa

def design(b,x,cfg):
    gate=envelope(b)
    if cfg['gate']=='core':
        z=np.clip((np.log(np.maximum(b,1))-np.log(3e5))/np.log(1e6/3e5),0,1)
        gate=16*z*z*(1-z)*(1-z)
    gate=gate*x[...,8]
    return cfg['cap']*b[...,None]*gate[...,None]*x[...,:8]

class TailRisk:
    def __init__(self,y,b,x,w):
        self.main=Risk(y,b,x,w);self.tails=[]
        for mask in [y<3e5,y>=1e6]:
            # Compute the first three errors directly, avoiding irrelevant empty masked denominators.
            self.tails.append((y[mask],b[mask],x[mask],w[mask]/w[mask].sum()))
        self.base=self.raw(np.zeros(x.shape[-1]))[0]
        assert (self.base>0).all()
    def raw(self,c):
        vs=[];gs=[]
        for y,b,x,w in self.tails:
            e=b+x@c-y;ae=abs(e);sg=np.sign(e);rms=np.sqrt(w@(e*e))
            q=w*(y>0)/np.maximum(y,1);q=q/max((w*(y>0)).sum(),1e-30)
            vs.extend([w@ae,rms,q@ae]);gs.extend([(w*sg)@x,(w*e)@x/rms,(q*sg)@x])
        return np.array(vs),np.array(gs)
    def calc(self,c):
        main,mg=self.main.calc(c);v,g=self.raw(c)
        return np.r_[main,v/self.base],np.concatenate([mg,g/self.base[:,None]])

def fit(pack,cells,take,cfg):
    y=pack['y'][take][:,cells];b=pack['b'][take][:,cells]
    x=design(b,pack['x'][take][:,cells],cfg);risk=TailRisk(y,b,x,weights(pack['t'][take],int(cells.sum())))
    n=x.shape[-1];objective=np.array([.2]*5+([0]*3 if cfg['loss']=='equal' else [1/30]*3)+[0]*6)
    limits=np.array([1.005]*3+[1.]*11);signed=lambda q:q[:n]-q[n:]
    def fun(q):
        theta=signed(q);v,g=risk.calc(theta);gradient=objective@g+2*cfg['l2']*theta
        return objective@v+cfg['l2']*(theta@theta),np.r_[gradient,-gradient]
    def con(q):return np.r_[1-q.sum(),limits-risk.calc(signed(q))[0]]
    def jac(q):
        g=risk.calc(signed(q))[1]
        return np.concatenate([-np.ones((1,2*n)),np.column_stack([-g,g])])
    res=minimize(fun,np.zeros(2*n),jac=True,method='SLSQP',bounds=[(0,1)]*(2*n),
        constraints=[dict(type='ineq',fun=con,jac=jac)],options=dict(maxiter=100,ftol=1e-9))
    violation=float(max(0,-con(res.x).min()));accepted=bool(res.success and violation<=1e-7 and fun(res.x)[0]<=objective.sum()+1e-10)
    theta=signed(res.x) if accepted else np.zeros(n)
    return dict(theta=theta.tolist(),accepted=accepted,success=bool(res.success),message=str(res.message),
        violation=violation,iterations=int(res.nit),training_ratios=risk.calc(theta)[0].tolist())

def run():
    d=Data();aa=prepare(d);rows=[]
    write(OUT/'protocol.json',dict(configs=CONFIGS,source=sha(__file__),plan=sha(ROOT/'ROUND28_CELL30_PLAN.md'),
        reference='Round11',followup_to='12 initial configurations and flow misrouting diagnosis',
        automatic_submission=False,exposed_history=True,seed=42))
    for cfg in CONFIGS:
        folder=OUT/'runs'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():rows.append(read(folder/'result.json'));continue
        tick=time.monotonic();preds={m:{} for m in ['direct','guarded']};records=[]
        for o,a in aa.items():
            pack=mature(d,aa,o);dd=np.zeros_like(a['b']);gg=dd.copy();rec=dict(origin=o)
            if pack is None or len(np.unique(pack['t']))<288:rec['fallback']=True
            else:
                unique=np.unique(pack['t']);cut=unique[-len(unique)//3];train=pack['t']<cut;valid=~train;full=np.ones(len(pack['t']),bool);models=[]
                for group in range(5):
                    cells=np.arange(30)%5!=group;targets=~cells;inner=fit(pack,cells,train,cfg)
                    bv=pack['b'][valid][:,cells];xv=design(bv,pack['x'][valid][:,cells],cfg)
                    r=TailRisk(pack['y'][valid][:,cells],bv,xv,weights(pack['t'][valid],int(cells.sum()))).calc(np.array(inner['theta']))[0]
                    good=validation_good(r)
                    model=fit(pack,cells,full,cfg);model.update(group=group,inner_fit=inner,validation_ratios=r.tolist(),guard_accepted=good,inner_cut=int(cut))
                    dd[:,targets]=design(a['b'][:,targets],a['x'][:,targets],cfg)@np.array(model['theta'])
                    if good:gg[:,targets]=dd[:,targets]
                    models.append(model)
                dd[~support(o)]=0;gg[~support(o)]=0;write(folder/f'models_{o}.json',models)
                rec.update(last_label=int(pack['t'].max()),inner_cut=int(cut),groups_accepted=sum(m['guard_accepted'] for m in models))
            for mode,correction in [('direct',dd),('guarded',gg)]:
                p=a['b']+correction;assert np.isfinite(p).all() and p.min()>=0
                assert np.max(abs(p-a['b'])/np.maximum(a['b'],1))<=cfg['cap']+1e-7
                dest=folder/mode;dest.mkdir(exist_ok=True);np.save(dest/f'prediction_{o}.npy',p);preds[mode][o]=p
            records.append(rec)
        row=dict(**cfg,seconds=time.monotonic()-tick,records=records,**{m:assess(d,aa,p) for m,p in preds.items()})
        row['promoted']=row['guarded']['qualifies'];write(folder/'result.json',row);rows.append(row)
        write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==len(CONFIGS)))
        print('AGREEMENT28',cfg['name'],json.dumps({m:row[m]['comparison'] for m in preds}),flush=True)
    write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==len(CONFIGS)))

if __name__=='__main__':run()
