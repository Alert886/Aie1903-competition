import json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from common import P,EVAL,H,G,score,load,summarize
ARMS=['causal_pooled','causal_day_guarded']
SOURCES=['relative_four_loss','relative_five_loss','native_pareto_interval','confident_mask100k','confident_mask10k']


class Risk:
    def __init__(self,y,b,d):
        self.y=y.ravel();self.b=b.ravel();self.d=d.reshape(-1,d.shape[-1]);self.ref=score(y,b);n=self.y.size
        self.a=np.zeros((4,n));self.a[0]=1/n
        for j,m in enumerate([self.y>0,self.y>=1e4,self.y>=1e5],1):self.a[j,m]=100/(m.sum()*self.y[m])
    def value(self,w):
        e=self.b+self.d@w-self.y;rm=np.sqrt(np.mean(e*e));ab=self.a@abs(e);m=np.r_[ab[0],rm,ab[1:]]
        ja=(self.a*np.sign(e))@self.d;jr=e@self.d/(len(e)*rm);jac=np.vstack([ja[0],jr,ja[1:]])
        return 1-m/self.ref,-jac/self.ref[:,None]


def main():
    _,y,team,native,balanced=load();j=np.load(P/'relative_joint_predictions.npz');a=np.load(P/'native_actions_predictions.npz');ds={};preds={};fits={}
    for o in EVAL+[1728]:
        b=balanced[f'p_{o}'];d=np.stack([(j if name.startswith('relative') else a)[f'{name}_{o}']-b for name in SOURCES],-1)
        sig=expit((np.log10(b+1)[...,None]-np.array([4,5,6]))/.18);g=np.stack([1-sig[...,0],sig[...,0]-sig[...,1],sig[...,1]-sig[...,2],sig[...,2]],-1)
        ds[o]=(g[...,None]*d[...,None,:]).reshape(H,G,20)
    rows=np.zeros((4,20))
    for k in range(4):rows[k,k*5:(k+1)*5]=1
    for o in EVAL+[1728]:
        past=[s for s in EVAL if s+H<=o]
        if not past:
            for arm in ARMS:preds[f'{arm}_{o}']=balanced[f'p_{o}'].copy();fits[f'{arm}_{o}']={'fallback':'no compatible resolved prior predictions','weights':[0.]*20}
            continue
        rr=[Risk(y[s-290:s-290+H],balanced[f'p_{s}'],ds[s]) for s in past]
        pool=Risk(np.concatenate([y[s-290:s-290+H] for s in past]),np.concatenate([balanced[f'p_{s}'] for s in past]),np.concatenate([ds[s] for s in past]))
        for arm in ARMS:
            def con(x):
                gain,jac=pool.value(x[:-1]);vv=[gain-x[-1],1-rows@x[:-1]];jj=[np.column_stack([jac,-np.ones(5)]),np.column_stack([-rows,np.zeros(4)])]
                if arm=='causal_day_guarded':
                    for risk in rr:
                        g0,j0=risk.value(x[:-1]);vv.append(g0);jj.append(np.column_stack([j0,np.zeros(5)]))
                return np.r_[tuple(vv)],np.vstack(jj)
            def fun(x):return -x[-1]+.0001*np.sum(x[:-1]**2),np.r_[.0002*x[:-1],-1]
            res=minimize(fun,np.zeros(21),jac=True,method='SLSQP',bounds=[(0,1)]*20+[(0,1)],constraints=[{'type':'ineq','fun':lambda x:con(x)[0],'jac':lambda x:con(x)[1]}],options={'maxiter':300,'ftol':1e-11})
            ok=bool(res.success and np.isfinite(res.x).all() and con(res.x)[0].min()>=-1e-8);w=res.x[:-1] if ok else np.zeros(20)
            preds[f'{arm}_{o}']=balanced[f'p_{o}']+ds[o]@w
            fits[f'{arm}_{o}']={'success':ok,'solver_message':str(res.message),'min_constraint':float(con(res.x)[0].min()),'weights':w.tolist(),'training_origins':past,'training_max_target':max(past)+H-1,'training_gain_pct':(100*pool.value(w)[0]).tolist()};assert max(past)+H-1<o
            print(arm,o,ok,'largest weight',float(w.max()),flush=True)
    result={'plan':json.loads((P/'chronological_blend_plan.json').read_text()),'fits':fits,'candidates':summarize(preds,y,team,balanced,ARMS)}
    np.savez_compressed(P/'chronological_blend_predictions.npz',**preds);(P/'chronological_blend_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
