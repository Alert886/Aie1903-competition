"""Compare state LSTMs and causal constrained fusion against frozen Round06."""
import argparse
from scipy.optimize import minimize
from round05_fusion import metric_function
from round07_state_lstm import OUT,ORIGINS,STEPS
from common import *

REFERENCE=ROOT.parent/'reference'/TRACK

def load(kind,o):return np.load(REFERENCE/kind/f'prediction_{o}.npy')
def summary(ps,reference='fusion'):
    d=Data();return compare([evaluate(d,o,ps[o]) for o in ORIGINS],[evaluate(d,o,load(reference,o)) for o in ORIGINS])

def fit(y,b,delta,times):
    _,ix,count=np.unique(times,return_inverse=True,return_counts=True)
    measure=metric_function(y,b,delta,1/count[ix]);dim=delta.shape[-1];protected=[0,1,3,4]
    def objective(w):
        v,g=measure(w);return v.mean()+.01*np.dot(w,w),g.mean(0)+.02*w
    sol=minimize(objective,np.zeros(dim),jac=True,method='SLSQP',bounds=[(0,1)]*dim,
        constraints=[dict(type='ineq',fun=lambda w:1-w.sum(),jac=lambda w:-np.ones(dim)),
                     dict(type='ineq',fun=lambda w:1-measure(w)[0][protected],jac=lambda w:-measure(w)[1][protected])],
        options=dict(maxiter=200,ftol=1e-10))
    accepted=bool(sol.success and sol.x.sum()<=1.000001 and measure(sol.x)[0][protected].max()<=1.000001 and sol.fun<=1+1e-9)
    return sol.x if accepted else np.zeros(dim),dict(success=bool(sol.success),accepted=accepted,message=str(sol.message),training_ratios=measure(sol.x)[0].tolist())

def evaluate_recipe(arm,step,seeds,include_final=False):
    origins=ORIGINS+([1728] if include_final else []);preds={};states={};d=Data()
    for o in origins:
        paths=[OUT/'pure'/arm/f's{s}'/str(o) for s in seeds]
        preds[o]=np.mean([np.load(p/f'prediction{step}.npy') for p in paths],axis=0)
        states[o]=np.mean([np.load(p/f'prob{step}.npy') for p in paths],axis=0)
    tag=f'{arm}_{step}_'+('_'.join(map(str,seeds)));rows=[]
    def record(name,ps,**extra):
        directory=OUT/'fusion'/tag/name;directory.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():
            assert p.shape==(289,CELLS) and np.isfinite(p).all() and (p>=0).all()
            np.save(directory/f'prediction_{o}.npy',p)
        c=summary(ps);row=dict(name=name,recipe=tag,comparison=c,qualifies=qualifies(c,6),**extra)
        write(directory/'result.json',row);rows.append(row)
    record('standalone',preds,vs_current_pure=summary(preds,'pure'))
    for a in [.1,.25]:
        record(f'fixed_{a}',{o:load('fusion',o)+a*(preds[o]-load('fusion',o)) for o in origins})
    for a in [.25,.5]:
        ps={}
        for o in origins:
            b=load('fusion',o);low=states[o][...,:2].sum(-1)
            ps[o]=b+a*low*(load('pure',o)-b)+.1*(1-low)*(preds[o]-b)
        record(f'state_switch_{a}',ps)
    ds={}
    for o in origins:
        b=load('fusion',o);low=states[o][...,:2].sum(-1);old=load('pure',o)
        ds[o]=np.stack([np.clip(preds[o]-b,-.5*b,.5*b),low*np.clip(old-b,-b,b),
                       (1-low)*np.clip(old-b,-.5*b,.5*b)],-1)
    for guard in [False,True]:
        ps={};history=[]
        for o in origins:
            previous=[s for s in ORIGINS if s<o];b=load('fusion',o)
            if not previous:
                ps[o]=b;history.append(dict(origin=o,weights=[0,0,0],last_label=None));continue
            yy=[];bb=[];dd=[];tt=[];leads=[]
            for s in previous:
                n=min(289,o-s);yy.append(d.values[s:s+n]);bb.append(load('fusion',s)[:n]);dd.append(ds[s][:n]);tt.extend(range(s,s+n));leads.extend(range(n))
            y=np.concatenate(yy);base=np.concatenate(bb);delta=np.concatenate(dd);times=np.array(tt)
            weights,info=fit(y,base,delta,times);inner_accept=True
            if guard:
                unique=np.unique(times);cut=unique[-max(24,len(unique)//3)];train=times<cut;valid=~train
                iw,_=fit(y[train],base[train],delta[train],times[train]);_,ix,count=np.unique(times[valid],return_inverse=True,return_counts=True)
                ratios=metric_function(y[valid],base[valid],delta[valid],1/count[ix])(iw)[0]
                inner_accept=bool((ratios<1-1e-7).sum()>=4 and ratios.mean()<1 and ratios.max()<=1.01)
                if not inner_accept:weights=np.zeros(3)
            change=ds[o]@weights;change[~np.isin(np.arange(289),leads)]=0
            ps[o]=b+change;assert times.max()<o
            history.append(dict(origin=o,weights=weights.tolist(),last_label=int(times.max()),inner_accepted=inner_accept,solver=info))
        record(f'causal_guard{guard}',ps,records=history)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',default='state_aux,state_dual');p.add_argument('--seeds',default='42');p.add_argument('--steps',default='250,500');p.add_argument('--final',action='store_true');args=p.parse_args()
    rows=[]
    for arm in args.arms.split(','):
        for step in map(int,args.steps.split(',')):
            rows.extend(evaluate_recipe(arm,step,list(map(int,args.seeds.split(','))),args.final))
    result=dict(rows=sorted(rows,key=lambda r:r['comparison']['gain_percent'],reverse=True),baseline='Frozen Round06 primary',
        exposed_history=True,official_score=None,seeds=args.seeds,final=args.final)
    write(OUT/f'evaluation_{args.seeds}_{args.arms.replace(",","_")}_{args.steps.replace(",","_")}.json',result)
    for row in result['rows']:
        print('RESULT07',TRACK,row['recipe'],row['name'],row['qualifies'],row['comparison'],flush=True)
