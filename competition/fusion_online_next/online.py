"""Bounded, prefix-only residual innovations on the frozen current candidate."""
from pathlib import Path
import argparse,sys,time,json
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
sys.path.insert(0,str(PARENT/'fusion_next'))
from support import Data,DEV,CONFIRM,METRICS,current,metrics,read_json,write_json,sha,raw
from common import matured
sys.path.insert(0,str(PARENT/'fusion_balanced'))
from balanced import Scores
ALL=sorted(DEV+CONFIRM)
Q=PARENT/'fusion_balanced/followup_diverse'
NAME='log_quantile40_l15_n150_joint5'

def current_path(origin):
    if origin==1728:return Q/f'runs/final_predictions/{NAME}.npy'
    return Q/f'runs/{"development" if origin in DEV else "confirmation"}/{NAME}/{origin}.npy'

def baseline(origin):
    path=current_path(origin);reg=read_json(ROOT/'protocol.json')
    assert sha(path)==reg['current_sha256'][str(origin)]
    return np.load(path,allow_pickle=False)

def configs():
    out=[]
    for family in ['global','cell','dual']:
        for window in [36,144]:
            for decay in [36,144,0]:out.append({'family':family,'window':window,'decay':decay})
    for width in [13,37]:
        for decay in [36,144,0]:out.append({'family':'season','window':width,'decay':decay})
    return out

def innovation(history,origin,cfg):
    assert len(history)==origin
    history=np.ascontiguousarray(history,dtype=np.float64)
    times,pairs=matured(history,origin)
    assert max(times)<origin and np.array_equal(times[-288:],np.arange(origin-288,origin))
    caches={o:raw(o) for o in {v[0] for v in pairs.values()}}
    pred=np.stack([caches[pairs[t][0]][pairs[t][1]] for t in times])
    errors=np.clip(np.log1p(history[times])-np.log1p(pred),-1,1)
    long=np.mean(errors[-288:],axis=0)
    decay=np.exp(-np.arange(289)/cfg['decay']) if cfg['decay'] else np.ones(289)
    if cfg['family']=='season':
        seasonal=uniform_filter1d(errors[-288:],size=cfg['window'],axis=0,mode='wrap')
        # Last forecast step repeats the first known seasonal phase, never origin.
        signals=[seasonal[np.arange(289)%288]-long]
    else:
        n=min(len(errors),cfg['window']);w=np.exp(-np.arange(n-1,-1,-1)/max(1,n/3));w/=w.sum()
        cell=w@errors[-n:]-long
        common=np.full(217,np.median(cell))
        signals=[common] if cfg['family']=='global' else ([cell] if cfg['family']=='cell' else [common,cell-common])
    return np.stack([np.clip(s,-.35,.35)*decay[:,None] for s in signals],axis=-1)

def design(origin,cfg,values=None):
    values=Data().values if values is None else values
    p=baseline(origin);signal=innovation(values[:origin],origin,cfg)
    return p,(p[...,None]+1)*np.expm1(signal)

def report(pp,origins):
    data=Data();rows=[]
    for o in origins:
        y=data.values[o:o+289];m=metrics(y,pp[o]);row={'origin':o,'metrics':m}
        for name,refp in [('current',baseline(o)),('original',current(o))]:
            ref=metrics(y,refp);r=np.array([m[k]/ref[k] for k in METRICS])
            row[name]={'ratios':r.tolist(),'wins':int((r<1).sum()),'mean_gain_percent':float(100*(1-r.mean()))}
        rows.append(row)
    result={'folds':rows}
    for name in ['current','original']:
        r=np.array([x[name]['ratios'] for x in rows]);result[name]={
            'mean_gain_percent':float(100*(1-r.mean())),
            'metric_gain_percent':dict(zip(METRICS,(100*(1-r.mean(0))).tolist())),
            'average_metric_wins':int((r.mean(0)<1-1e-6).sum()),
            'mean_improved_origins':int((r.mean(1)<1-1e-6).sum()),
            'worst_deterioration_percent':float(max(0,100*(r.max()-1))),
            'passes':bool((r.mean(0)<1-1e-6).all() and (r.mean(1)<1-1e-6).sum()>len(origins)/2 and r.max()<=1.02)}
    return result

def register():
    out=ROOT/'protocol.json';assert not out.exists()
    write_json(out,{'created_unix':time.time(),'source_sha256':sha(__file__),
        'score_source_sha256':sha(PARENT/'fusion_balanced/balanced.py'),
        'development':DEV,'confirmation':CONFIRM,'configurations':configs(),'maximum_frozen':2,
        'reference':'Current quantile15 ensemble, plus immutable original strong model for context.',
        'current_sha256':{str(o):sha(current_path(o)) for o in ALL+[1728]},
        'objective':'Minimize mean five relative errors plus 0.001 mean squared coefficients; DEV mean of each metric may not increase; no fold metric worse by >2%.',
        'bounds':[0,.5],'selection':'Rank majority-DEV-mean improvements and <=2% guard first, then five average metrics with 1e-6 margin, mean gain. Freeze at most two, then one confirmation. No confirmation refitting.',
        'hypothesis':'Recent residual innovations or a smooth previous-day residual pattern may contain short-lived signal beyond the existing static correction.',
        'data':Data().fingerprint,'historical_windows_repeatedly_exposed':True,'independent_blind_test':False,
        'sources':['https://arxiv.org/abs/2602.21757','https://github.com/xiannanhuang/FORESEE','https://arxiv.org/abs/2601.09999'],
        'source_scope':'Independent residual-smoothing adaptation motivated by papers; not a full reproduction, no geography graph or future actuals.'})
    write_json(ROOT/'environment.json',{'python':sys.version,'numpy':np.__version__,'scipy':__import__('scipy').__version__})

def verify():
    reg=read_json(ROOT/'protocol.json');assert reg['source_sha256']==sha(__file__)
    values=Data().values;checks=[]
    for o in ALL+[1728]:
        changed=values.copy();changed[o:]=123456789
        for cfg in configs():
            p,a=design(o,cfg,values);q,b=design(o,cfg,changed)
            np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(p,q)
            assert a.shape[:2]==(289,217) and np.isfinite(a).all()
            if cfg['family']=='season' and not cfg['decay']:
                s=innovation(values[:o],o,cfg);np.testing.assert_array_equal(s[0],s[288])
        checks.append(o)
    write_json(ROOT/'runs/verification.json',{'prefix_mutation_origins':checks,'seasonal_step289_pass':True,'source_sha256':sha(__file__)})
    print('ONLINE_VERIFY',checks,flush=True)

def fit(cfg):
    data=Data();fs=[design(o,cfg,data.values) for o in DEV];base=np.stack([x[0] for x in fs]);d=np.stack([x[1] for x in fs]);n=d.shape[-1]
    y=np.stack([data.values[o:o+289] for o in DEV]);ref=np.array([[metrics(y[i],base[i])[k] for k in METRICS] for i in range(3)])
    score=Scores(y,base,d,ref)
    def fun(x):
        r,g=score(x);return r.mean()+.001*np.mean(x*x),g.mean((0,1))+.002*x/n
    def cons(x):
        r,_=score(x);return np.r_[1-r.mean(0),(1.02-r).ravel()]
    def jac(x):
        _,g=score(x);return np.vstack([-g.mean(0),-g.reshape(-1,n)])
    opt=minimize(fun,np.zeros(n),jac=True,method='SLSQP',bounds=[(0,.5)]*n,
        constraints=[{'type':'ineq','fun':cons,'jac':jac}],options={'maxiter':150,'ftol':1e-11})
    pp={o:np.maximum(base[i]+d[i]@opt.x,0) for i,o in enumerate(DEV)}
    name=f"{cfg['family']}_w{cfg['window']}_d{cfg['decay']}";folder=ROOT/'runs/development'/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in pp.items():np.save(folder/f'{o}.npy',p)
    result=report(pp,DEV);result.update(name=name,config=cfg,coefficients=opt.x.tolist(),optimizer_success=bool(opt.success),optimizer_message=str(opt.message))
    write_json(folder/'result.json',result);return result

def search():
    reg=read_json(ROOT/'protocol.json');assert reg['source_sha256']==sha(__file__) and reg['score_source_sha256']==sha(PARENT/'fusion_balanced/balanced.py')
    assert not (ROOT/'runs/frozen.json').exists();assert read_json(ROOT/'runs/verification.json')['seasonal_step289_pass']
    start=time.perf_counter();rows=[]
    for cfg in reg['configurations']:
        row=fit(cfg);rows.append(row)
        print('ONLINE_DEV',row['name'],row['current']['mean_gain_percent'],row['current']['average_metric_wins'],row['coefficients'],flush=True)
    write_json(ROOT/'runs/screen.json',rows)
    def rank(r):
        a=r['current'];return (a['mean_improved_origins']<2 or a['worst_deterioration_percent']>2,-a['average_metric_wins'],-a['mean_gain_percent'])
    ranked=sorted(rows,key=rank);selected=[]
    for row in ranked:
        if row['current']['mean_gain_percent']<=1e-4:continue
        if not selected or row['config']['family']!=selected[0]['config']['family']:selected.append(row)
        if len(selected)==2:break
    write_json(ROOT/'runs/frozen.json',{'selected':selected,'created_unix':time.time(),'source_sha256':sha(__file__),'protocol_sha256':sha(ROOT/'protocol.json'),'cpu_fit_seconds':time.perf_counter()-start})
    print('ONLINE_FROZEN',[r['name'] for r in selected],flush=True)

def predict(recipe,origin):
    p,d=design(origin,recipe['config']);return np.maximum(p+d@np.array(recipe['coefficients']),0)

def confirm():
    target=ROOT/'runs/confirmation.json';assert not target.exists()
    f=read_json(ROOT/'runs/frozen.json');assert f['source_sha256']==sha(__file__) and f['protocol_sha256']==sha(ROOT/'protocol.json')
    result=[]
    for r in f['selected']:
        folder=ROOT/'runs/confirmation'/r['name'];folder.mkdir(parents=True,exist_ok=True)
        pp={o:predict(r,o) for o in CONFIRM}
        for o,p in pp.items():np.save(folder/f'{o}.npy',p)
        pp.update({o:np.load(ROOT/f'runs/development/{r["name"]}/{o}.npy') for o in DEV})
        row=report(pp,ALL);row.update(name=r['name'],recipe=r);result.append(row)
        final=ROOT/'runs/final'/r['name'];final.mkdir(parents=True,exist_ok=True);np.save(final/'prediction.npy',predict(r,1728))
        print('ONLINE_CONFIRM',r['name'],row['current'],flush=True)
    write_json(target,{'results':result,'source_sha256':sha(__file__),'frozen_sha256':sha(ROOT/'runs/frozen.json')})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','verify','search','confirm']);a=p.parse_args();globals()[a.mode]()
