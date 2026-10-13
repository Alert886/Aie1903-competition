"""Low-dimensional, bounded calibration; fit exclusively on the registered development folds."""
import argparse
from scipy.optimize import minimize
from scipy.ndimage import uniform_filter1d
from support import *
from gated import score_gradient


def design(base,origin,kind):
    bins=np.digitize(base,[3e5,1e6])
    groups=np.eye(3)[bins]
    phase=((origin+np.arange(289)-12)%288)/288*2*np.pi
    b=lambda x:np.broadcast_to(x,base.shape)
    if kind=='scale3': factors=groups
    elif kind=='scale6':
        day=b(((np.arange(origin,origin+289)-12)%288>=84)[:,None]) & b(((np.arange(origin,origin+289)-12)%288<228)[:,None])
        factors=np.concatenate([groups*day[...,None],groups*(~day)[...,None]],-1)
    elif kind=='harmonic':
        factors=np.concatenate([groups,groups*np.sin(phase)[:,None,None],groups*np.cos(phase)[:,None,None]],-1)
    elif kind=='horizon':
        factors=np.concatenate([groups,groups*(np.arange(289)[:,None,None]/288-.5)],-1)
    elif kind=='smooth_load':
        knots=np.log([5e4,1.5e5,3e5,1e6,3e6]);v=np.clip(np.log(np.maximum(base,1)),knots[0],knots[-1])
        factors=np.zeros((*base.shape,len(knots)))
        for k in range(len(knots)):
            left=(v-knots[k-1])/(knots[k]-knots[k-1]) if k else np.ones_like(v)
            right=(knots[k+1]-v)/(knots[k+1]-knots[k]) if k<len(knots)-1 else np.ones_like(v)
            factors[...,k]=np.maximum(0,np.minimum(left,right))
    elif kind=='smooth_time':
        return np.stack([uniform_filter1d(base,size=k,axis=0,mode='nearest')-base for k in [3,7,13]],-1)
    else: raise ValueError(kind)
    return factors*base[...,None]


def apply(recipe,base,origin):
    d=design(base,origin,recipe['kind'])
    return np.maximum(base+d@np.asarray(recipe['coefficients']),0)


def main():
    out=ROOT/'runs/calibration';out.mkdir(parents=True,exist_ok=True)
    data=Data();base=np.stack([current(o) for o in DEV]);y=np.stack([data.values[o:o+289] for o in DEV])
    ref=np.array([[metrics(y[i],base[i])[k] for k in METRICS] for i in range(3)])
    records=[]
    for kind in ['scale3','scale6','harmonic','horizon','smooth_load','smooth_time']:
        d=np.stack([design(base[i],o,kind) for i,o in enumerate(DEV)]);n=d.shape[-1]
        for penalty in [0.1,1.,10.]:
            x0=np.zeros(n)
            def fun(x):
                r,g=score_gradient(y,base+d@x,d,ref)
                return r.mean()+penalty*np.mean(x*x),g.mean((0,1))+2*penalty*x/n
            def con(x):
                r,g=score_gradient(y,base+d@x,d,ref)
                return np.r_[1.01-r.ravel(),.9999-r.mean(1)]
            def jac(x):
                r,g=score_gradient(y,base+d@x,d,ref)
                return np.concatenate([-g.reshape(-1,n),-g.mean(1)])
            opt=minimize(fun,x0,jac=True,method='SLSQP',bounds=[(0,.5) if kind=='smooth_time' else (-.08,.08)]*n,
                constraints=[{'type':'ineq','fun':con,'jac':jac}],options={'maxiter':100,'ftol':1e-9})
            recipe={'kind':kind,'penalty':penalty,'coefficients':opt.x.tolist(),'optimizer_success':bool(opt.success)}
            predictions={o:apply(recipe,current(o),o) for o in DEV};r=evaluate(predictions)
            name=f'{kind}_p{penalty}';r.update(name=name,recipe=recipe);records.append(r)
            save_predictions(out/name,predictions)
            print(name,'gain',round(100*(1-r['mean_ratio']),5),'pass',r['strict_pass'],flush=True)
    records.sort(key=rank);write_json(out/'screen.json',records)


if __name__=='__main__': main()
