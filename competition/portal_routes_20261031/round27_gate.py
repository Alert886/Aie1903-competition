"""Causal specialist gates: fixed, predicted-band, residual CDF, learned band probabilities."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
from round27_data import *
from scipy.optimize import minimize
from scipy.special import expit,softmax
import itertools,time

CONFIGS=[dict(name=f'{mode}_b{budget}_{guard}',mode=mode,budget=budget,guard=guard)
    for mode,budget,guard in itertools.product(['fixed','soft','cdf','classifier'],[.1,.3],['global','middle'])]

def anchored_objective(theta,xx,logb,target,w):
    h=np.tanh(xx@theta);location=logb+.25*h
    z0=(location-np.log(3e5+1))/.2;z1=(location-np.log(1e6+1))/.2
    a=expit(z0);c=expit(z1)
    # Stable log probabilities, including very unlikely tail classes.
    logp=np.stack([-np.logaddexp(0,z0),-np.logaddexp(0,-z0)-np.logaddexp(0,z1)+np.log1p(-np.exp(z1-z0)),
        -np.logaddexp(0,-z1)],-1)
    dlog=np.stack([-a,1-a-c,1-c],-1)/.2;ix=np.arange(len(target))
    value=-(w*logp[ix,target]).sum()+.05*(theta*theta).sum()
    grad=xx.T@(-w*dlog[ix,target]*.25*(1-h*h))+.1*theta
    return value,grad

def calibrate(pack,cells,take,mode):
    if mode in ['fixed','soft']:return dict(mode=mode)
    y=pack['y'][take][:,cells];b=pack['b'][take][:,cells];w=weights(pack['t'][take],int(cells.sum()));w=w.ravel()/w.sum()
    if mode=='cdf':
        residual=(np.log1p(y)-np.log1p(b)).ravel();ix=np.argsort(residual,kind='stable')
        cdf=np.cumsum(w[ix])-.5*w[ix];knots=np.interp(np.linspace(.005,.995,101),cdf,residual[ix])
        return dict(mode=mode,knots=knots.tolist())
    x=pack['x'][take][:,cells];mu=x.mean((0,1));sd=x.std((0,1)).clip(.1)
    xx=np.column_stack([np.ones(y.size),np.clip((x-mu)/sd,-5,5).reshape(y.size,-1)])
    target=np.digitize(y.ravel(),[3e5,1e6]);onehot=np.eye(3)[target]
    if mode=='anchored':
        # Preserve the forecast-anchored ordered thresholds; fit only a bounded
        # log-level correction, avoiding an unconstrained majority-class intercept.
        logb=np.log1p(b).ravel()
        def fun(theta):return anchored_objective(theta,xx,logb,target,w)
        result=minimize(fun,np.zeros(xx.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=80,ftol=1e-10))
        assert np.isfinite(result.x).all()
        return dict(mode=mode,mu=mu.tolist(),sd=sd.tolist(),theta=result.x.tolist(),success=bool(result.success),log_shift_bound=.25)
    initial=np.zeros((xx.shape[1],3));initial[0]=np.log((w[:,None]*onehot).sum(0)+.001)
    def fun(theta):
        theta=theta.reshape(-1,3);p=softmax(xx@theta,axis=1)
        value=-(w*np.log(np.maximum(p[np.arange(len(p)),target],1e-30))).sum()+.05*(theta[1:]**2).sum()
        grad=xx.T@(w[:,None]*(p-onehot));grad[1:]+=.1*theta[1:]
        return value,grad.ravel()
    result=minimize(fun,initial.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=80,ftol=1e-10))
    # A finite optimized classifier is recorded with its convergence status; no score-based retry.
    assert np.isfinite(result.x).all()
    return dict(mode=mode,mu=mu.tolist(),sd=sd.tolist(),theta=result.x.reshape(-1,3).tolist(),success=bool(result.success))

def probability(b,x,cal):
    mode=cal['mode']
    if mode=='fixed':return np.ones((*b.shape,1))
    if mode=='classifier':
        xx=np.column_stack([np.ones(b.size),np.clip((x-np.array(cal['mu']))/np.array(cal['sd']),-5,5).reshape(b.size,-1)])
        return softmax(xx@np.array(cal['theta']),axis=1).reshape(*b.shape,3)
    if mode=='anchored':
        xx=np.column_stack([np.ones(b.size),np.clip((x-np.array(cal['mu']))/np.array(cal['sd']),-5,5).reshape(b.size,-1)])
        location=np.log1p(b)+.25*np.tanh(xx@np.array(cal['theta'])).reshape(b.shape)
        a=expit((location-np.log(3e5+1))/.2);c=expit((location-np.log(1e6+1))/.2)
        return np.stack([1-a,a-c,c],-1)
    if mode=='soft':
        lo=expit((np.log(3e5+1)-np.log1p(b))/.2);hi=expit((np.log(1e6+1)-np.log1p(b))/.2)
    else:
        knots=np.array(cal['knots']);u,ix,n=np.unique(knots,return_index=True,return_counts=True)
        prob=np.linspace(.005,.995,101);f=np.array([prob[i:i+c].mean() for i,c in zip(ix,n)])
        lo=np.interp(np.log(3e5+1)-np.log1p(b),u,f,left=0,right=1)
        hi=np.interp(np.log(1e6+1)-np.log1p(b),u,f,left=0,right=1)
    return np.stack([lo,hi-lo,1-hi],-1)

def design(b,p,x,cal):
    z=np.clip(p[...,1:]-b[...,None],-.5*b[...,None],.5*b[...,None])
    g=probability(b,x,cal)
    return (g[..., :,None]*z[...,None,:]).reshape(*b.shape,-1)

class Risk:
    def __init__(self,y,b,x,w):
        self.y=y.ravel();self.b=b.ravel();self.x=x.reshape(-1,x.shape[-1]);y=self.y;w=w.ravel();mid=(y>=3e5)&(y<1e6)
        masks=[np.ones_like(y),np.ones_like(y),y>0,y>=3e5,y>=1e6,mid,mid,mid]
        self.w=np.array([w*m/max((w*m).sum(),1e-30) for m in masks]);self.kind=['abs','rms','rel','rel','rel','abs','rms','rel']
        self.base=self.raw(np.zeros(self.x.shape[-1]))[0];assert (self.base>0).all()
    def raw(self,c):
        e=self.b+self.x@c-self.y;v=[];g=[]
        for w,kind in zip(self.w,self.kind):
            if kind=='rms':value=np.sqrt(w@(e*e));gradient=(w*e)@self.x/max(value,1e-30)
            else:
                q=w/np.maximum(self.y,1) if kind=='rel' else w;value=q@abs(e);gradient=(q*np.sign(e))@self.x
            v.append(value);g.append(gradient)
        return np.array(v),np.array(g)
    def calc(self,c):
        v,g=self.raw(c);return v/self.base,g/self.base[:,None]

def fit(pack,cells,take,cfg,cal):
    y=pack['y'][take][:,cells];b=pack['b'][take][:,cells]
    x=design(b,pack['p'][take][:,cells],pack['x'][take][:,cells],cal)
    risk=Risk(y,b,x,weights(pack['t'][take],int(cells.sum())));n=x.shape[-1];groups=n//5
    sums=np.zeros((groups,n))
    for j in range(groups):sums[j,j*5:(j+1)*5]=1
    def fun(c):
        v,g=risk.calc(c);return v[:5].mean()+.01*(c*c).sum(),g[:5].mean(0)+.02*c
    def con(c):
        v,g=risk.calc(c);return np.r_[cfg['budget']-sums@c,1.02-v[:5],1-v[5:] if cfg['guard']=='middle' else []]
    def jac(c):
        v,g=risk.calc(c);return np.concatenate([-sums,-g[:5]]+([-g[5:]] if cfg['guard']=='middle' else []))
    result=minimize(fun,np.zeros(n),jac=True,method='SLSQP',bounds=[(0,cfg['budget'])]*n,
        constraints=[dict(type='ineq',fun=con,jac=jac)],options=dict(maxiter=120,ftol=1e-10))
    c=result.x;violation=float(max(0,-con(c).min()));accepted=bool(result.success and violation<=1e-7 and fun(c)[0]<=1+1e-10)
    if not accepted:c=np.zeros(n)
    return dict(coefficients=c.tolist(),success=bool(result.success),accepted=accepted,message=str(result.message),
        violation=violation,training_ratios=risk.calc(c)[0].tolist(),iterations=int(result.nit))

def predict_delta(a,cells,model):
    return design(a['b'][:,cells],a['p'][:,cells],a['x'][:,cells],model['calibration'])@np.array(model['coefficients'])

def run():
    d=Data();aa={o:load(o) for o in ALL};rows=[];calcache={}
    write(OUT/'gate_protocol.json',dict(configs=CONFIGS,new_layer_cells_held_out=True,inner_validation='last one third unique mature times',
        max_optimizer_iterations=120,l2=.01,expert_delta_clip=.5,classifier_l2=.05,automatic_submission=False))
    for cfg in CONFIGS:
        folder=OUT/'gates'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():rows.append(read(folder/'result.json'));continue
        tick=time.monotonic();direct={};guarded={};records=[]
        for o,a in aa.items():
            pack=mature(d,aa,o);dd=np.zeros_like(a['b']);gg=dd.copy();rec=dict(origin=o)
            if pack is None or len(np.unique(pack['t']))<288:rec['fallback']=True
            else:
                unique=np.unique(pack['t']);cut=unique[-len(unique)//3];train=pack['t']<cut;valid=~train;full=np.ones(len(pack['t']),bool);models=[]
                for group in range(5):
                    cells=np.arange(30)%5!=group;targets=~cells
                    calibrations=[]
                    for split,take in [('inner',train),('full',full)]:
                        key=(o,group,split,cfg['mode'])
                        if key not in calcache:calcache[key]=calibrate(pack,cells,take,cfg['mode'])
                        calibrations.append(calcache[key])
                    inner=fit(pack,cells,train,cfg,calibrations[0])
                    bv=pack['b'][valid][:,cells];xv=design(bv,pack['p'][valid][:,cells],pack['x'][valid][:,cells],calibrations[0])
                    rv=Risk(pack['y'][valid][:,cells],bv,xv,weights(pack['t'][valid],24)).calc(np.array(inner['coefficients']))[0]
                    good=bool(rv[:5].mean()<1 and (rv[:5]<1).sum()>=4 and rv[:5].max()<=1.02 and (cfg['guard']!='middle' or rv[5:].max()<=1))
                    model=fit(pack,cells,full,cfg,calibrations[1]);model.update(calibration=calibrations[1],inner_calibration=calibrations[0],
                        inner_fit=inner,validation_ratios=rv.tolist(),guard_accepted=good,inner_cut=int(cut),group=group)
                    dd[:,targets]=predict_delta(a,targets,model)
                    if good:gg[:,targets]=dd[:,targets]
                    models.append(model)
                dd[~support(o)]=0;gg[~support(o)]=0;write(folder/f'models_{o}.json',models)
                rec.update(last_label=int(pack['t'].max()),groups_accepted=sum(m['guard_accepted'] for m in models),inner_cut=int(cut))
            direct[o]=a['b']+dd;guarded[o]=a['b']+gg
            for mode,ps in [('direct',direct),('guarded',guarded)]:
                p=ps[o];assert np.isfinite(p).all() and p.min()>=0
                assert np.max(abs(p-a['b'])/np.maximum(a['b'],1))<=cfg['budget']*.5+1e-7
                dest=folder/mode;dest.mkdir(exist_ok=True);np.save(dest/f'prediction_{o}.npy',p)
            records.append(rec)
        row=dict(**cfg,seconds=time.monotonic()-tick,records=records,direct=assess(d,aa,direct),guarded=assess(d,aa,guarded))
        # Only the temporally guarded version can be promoted; direct is an explicit diagnostic ablation.
        row['promoted']=row['guarded']['qualifies'];write(folder/'result.json',row);rows.append(row)
        write(OUT/'gate_screen.json',dict(rows=rows,complete=len(rows)==len(CONFIGS)))
        print('GATE27',cfg['name'],'direct',row['direct']['comparison'],'guarded',row['guarded']['comparison'],'promoted',row['promoted'],flush=True)

if __name__=='__main__':run()
