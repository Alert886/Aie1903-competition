"""Cell30 causal specialist selection and evaluation; no hidden-test outcomes."""
import os
os.environ['TRACK']='cell30'
from common import *
from round26_cell30 import assess as base_assess,support
OUT=ROOT.parent/'round27_cell30_20261103';ORIGINS=[576,720,864,1008,1152,1439];ALL=ORIGINS+[1728]
TASKS=['mae','rmse','mape','masked300k','masked1m'];FLOORS=[0,0,0,3e5,1e6]

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def assess(d,aa,ps,reference='b'):
    r=base_assess(d,aa,ps,reference);c=r['comparison']
    # User's main acceptance: >=4 metrics and >half windows; protection is explicit, not hidden.
    r['qualifies']=bool(qualifies(c,6) and r['raw_metric_wins']>=4 and r['stable'])
    return r

def features(d,o,p):
    b=p[...,0];v=d.values[:o];tile=lambda x:np.broadcast_to(x,b.shape)
    x=[np.log1p(b)/14]+[np.clip(np.log1p(p[...,i])-np.log1p(b),-3,3) for i in range(1,p.shape[-1])]
    x += [np.log1p(p).std(-1),tile(d.clock[o:o+289,0,None]),tile(d.clock[o:o+289,1,None]),tile(np.arange(289)[:,None]/288),
        tile(np.log((v[-24:].mean(0)+1)/(v[-288:].mean(0)+1))),tile(np.log1p(v[-288:].std(0))/14)]
    return np.stack(x,-1)

def mature(d,aa,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);a=aa[s]
        rows.append((d.values[s:s+n],a['b'][:n],a['p'][:n],a['x'][:n],np.arange(s,s+n)))
    return None if not rows else dict(zip(['y','b','p','x','t'],[np.concatenate(v) for v in zip(*rows)]))

def weights(t,cells):
    _,ix,n=np.unique(t,return_inverse=True,return_counts=True)
    return np.broadcast_to(1/n[ix,None],(len(t),cells)).copy()

def weighted_metric(y,p,w,k):
    e=abs(p-y)
    if k==0:return float((w*e).sum()/w.sum())
    if k==1:return float(np.sqrt((w*e*e).sum()/w.sum()))
    m=y>0 if k==2 else y>=FLOORS[k];ww=w*m
    return float(100*(ww*e/np.maximum(y,1)).sum()/max(ww.sum(),1))

def prepare():
    # This import is local: preparing empirical candidates needs the server's torch environment,
    # while loading and evaluating frozen prepared inputs remains CPU-only.
    from round27_specialists import empirical
    d=Data();pool={};names=['round11','early_rebuilt','anti','existing_pure','timesfm_raw','timesfm_log','chronos_log','toto','lstm300','lstm600','empirical36','empirical144']
    (OUT/'prepared').mkdir(exist_ok=True);(OUT/'candidate_pool').mkdir(exist_ok=True)
    base={}
    for o in ALL:
        with np.load(OUT/'base_inputs'/f'{o}.npz') as f:a={k:f[k] for k in f.files}
        b=a['b'];base[o]=b;early=np.load(OUT/f'recovery/prediction_{o}.npy')
        common=[b,early,a['anti'],a['p'][...,4],a['p'][...,0],a['p'][...,1],a['p'][...,2],a['p'][...,3]]
        empiricals=[empirical(d.values,o,r) for r in [36,144]];pool[o]={}
        for task,floor in zip(TASKS,FLOORS):
            preds=common.copy()
            for step in [300,600]:preds.append(np.mean([np.load(OUT/f'lstm/{task}/s{s}/{o}/prediction{step}.npy') for s in [42,1903]],axis=0))
            preds += [e[task] for e in empiricals]
            pool[o][task]=np.maximum(np.stack(preds,-1),floor)
        np.savez_compressed(OUT/f'candidate_pool/{o}.npz',**pool[o])
    selections=[];champions={task:{} for task in TASKS}
    for o in ALL:
        pp=[base[o]]
        for k,task in enumerate(TASKS):
            records=[]
            for s in ORIGINS:
                if s>=o:continue
                n=min(289,o-s);records.append((d.values[s:s+n],pool[s][task][:n],np.arange(s,s+n)))
            costs=None;chosen=9 # cold start uses the preregistered 600-step two-seed model
            if records:
                y,p,t=[np.concatenate(v) for v in zip(*records)]
                if len(np.unique(t))>=288:
                    w=weights(t,30);costs=[weighted_metric(y,p[...,j],w,k) for j in range(len(names))];chosen=int(np.argmin(costs))
            pred=pool[o][task][...,chosen];pp.append(pred);champions[task][o]=pred
            selections.append(dict(origin=o,task=task,chosen=names[chosen],costs=costs,last_label=None if costs is None else int(t.max())))
        p=np.stack(pp,-1);np.savez_compressed(OUT/f'prepared/{o}.npz',b=base[o],p=p,x=features(d,o,p),early=np.load(OUT/f'recovery/prediction_{o}.npy'))
    aa={o:load(o) for o in ALL};reports=[];(OUT/'submissions').mkdir(exist_ok=True)
    for k,task in enumerate(TASKS):
        result=assess(d,aa,champions[task]);scores=[]
        # These rankings describe the already exposed folds, not a causal source selector.
        for j,name in enumerate(names):
            r=assess(d,aa,{o:pool[o][task][...,j] for o in ALL})
            scores.append(dict(name=name,target_mean=r['mean_metrics'][KEYS[k]],comparison=r['comparison']))
        report=dict(task=task,causal_selector=result,descriptive_source_ranking=sorted(scores,key=lambda r:r['target_mean']))
        reports.append(report);csv(d,champions[task][1728],OUT/f'submissions/cell30_R27_SPECIALIST_{task}.csv')
        print('CHAMPION27',task,result['mean_metrics'],result['comparison']['metric_gains'][KEYS[k]],flush=True)
    write(OUT/'specialists.json',dict(names=names,selections=selections,tasks=reports,selection_rule='past mature target error; fixed600 cold-start',automatic_submission=False))

if __name__=='__main__':prepare()
