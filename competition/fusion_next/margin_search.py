"""Registered follow-up: maximize the weakest of four metric improvements on development only.

The previous frozen candidates failed confirmation. This is explicitly another
exploratory round on previously exposed data, not a new independent holdout.
Confirmation values are never accessed by the optimization routine.
"""
from scipy.optimize import minimize
from support import *
from screen_next import candidates,bounded
from calibration import design
from gated import score_gradient


def main():
    registration=ROOT/'runs/margin_protocol.json';assert registration.exists()
    pool={n:(f,p) for f,n,p in candidates()};plan=read_json(registration)
    data=Data();base=np.stack([current(o) for o in DEV]);y=np.stack([data.values[o:o+289] for o in DEV])
    ref=np.array([[metrics(y[i],base[i])[k] for k in METRICS] for i in range(3)])
    groups=np.eye(3)[np.digitize(base,[3e5,1e6])];dc=np.stack([design(base[i],o,'smooth_load') for i,o in enumerate(DEV)])
    rows=[];out=ROOT/'runs/margin';out.mkdir(exist_ok=True)
    for name in plan['members']:
        family,ps=pool[name];dm=np.stack([bounded(current(o),ps[o])-current(o) for o in DEV])[...,None]*groups
        d=np.concatenate([dm,dc],-1);n=d.shape[-1]
        for spare in range(5):
            required=[k for k in range(5) if k!=spare];memo={}
            def calc(z):
                x=z[:-1];key=tuple(x)
                if key not in memo:memo.clear();memo[key]=score_gradient(y,base+d@x,d,ref)
                return memo[key]
            def fun(z):
                r,g=calc(z);x=z[:-1]
                return -z[-1]+.002*np.mean(x*x)+.02*r.mean(),np.r_[.004*x/n+.02*g.mean((0,1)),-1.]
            def con(z):
                r,g=calc(z);return np.r_[1-r[:,required].ravel()-z[-1],1.02-r.ravel(),.99999-r.mean(1)]
            def jac(z):
                r,g=calc(z);return np.r_[np.c_[-g[:,required].reshape(-1,n),-np.ones(12)],np.c_[-g.reshape(-1,n),np.zeros(15)],np.c_[-g.mean(1),np.zeros(3)]]
            opt=minimize(fun,np.zeros(n+1),jac=True,method='SLSQP',bounds=[(0,.5)]*3+[(-.08,.08)]*5+[(0,.02)],
                constraints=[{'type':'ineq','fun':con,'jac':jac}],options={'ftol':1e-9,'maxiter':100})
            x=opt.x[:-1];pred={o:np.maximum(base[i]+d[i]@x,0) for i,o in enumerate(DEV)};r=evaluate(pred)
            margin=float(np.min(1-np.array([[f['metrics'][k]/f['reference'][k] for k in METRICS if METRICS.index(k)!=spare] for f in r['folds']])))
            recipe={'family':family,'member':name,'coefficients':x.tolist(),'calibration':'smooth_load','spared_metric':METRICS[spare]}
            key=name+'_margin_'+METRICS[spare];r.update(name=key,recipe=recipe,margin=margin,optimizer_success=bool(opt.success))
            rows.append(r);save_predictions(out/key,pred)
            print('MARGIN',key,'gain',round(100*(1-r['mean_ratio']),5),'weakest4',round(100*margin,5),'pass',r['strict_pass'],flush=True)
    rows.sort(key=lambda r:(not r['strict_pass'],-r['margin'],r['mean_ratio']));write_json(out/'screen.json',rows)


if __name__=='__main__':main()
