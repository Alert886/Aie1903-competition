"""Finite DEV-only integration of pinned Moirai experts; retain every expert."""
from pathlib import Path
import sys, argparse, time
import numpy as np
from scipy.optimize import minimize
from moirai_run import ROOT,PROJECT,DEV,QUANTILES,configs,expert_name,read,write,sha,Data
sys.path.insert(0,str(PROJECT/'fusion_innovation_20261018'))
from coarse_run import Scores, summarize, current
CURRENT=PROJECT/'accuracy_seed_next/runs/objective_blend/equal_average'

def register():
    assert not (ROOT/'protocol.json').exists()
    old=read(PROJECT/'accuracy_seed_next/delivery_selection.json')
    chosen=next(x for x in old['candidates'] if x['name']=='objective_equal_average')
    write(ROOT/'protocol.json',dict(created_unix=time.time(),development=DEV,confirmation=[576,1152,1439],final_origin=1728,
        data=Data().fingerprint,baseline=CURRENT.relative_to(PROJECT).as_posix(),
        baseline_hashes={o:v['sha256'] for o,v in chosen['predictions'].items()},
        inference_sha256=sha(ROOT/'moirai_run.py'),meta_sha256=sha(__file__),
        score_dependency_sha256=sha(PROJECT/'fusion_innovation_20261018/coarse_run.py'),
        metrics_dependency_sha256=sha(PROJECT/'lstm_scratch/lstm_lab/core.py'),source_lock_sha256=sha(ROOT/'source_lock.json'),
        configs=configs(),registered_quantiles=QUANTILES,maximum_experts=18,maximum_meta_fits=38,
        model='Pinned official Moirai2R-small, 11387208 parameters. No finetuning. Native quantiles, official recursive extension from64 direct steps to289.',
        input='217 independent univariate series. For each origin use values[:origin] only. Context288/576/fullvisibleprefix; asinh scale is arithmetic per-cell mean over FULL visible prefix even with cropped modelcontext. No calendar features; model intrinsic scaling remains on.',
        inverse='Monotone sinh times per-cell prefixscale; clip negative forecasts tozero. Raw transform uses scale1. No quantile sorting, interpolation or future mask.',
        output='First prediction maps toorigin, last maps toorigin+288. Native patch padding/cropping is official. All9native quantiles saved for audit, onlyregistered.3/.4/.5 eligible thisround.',
        numerics='FP32 without autocast or TF32; fixedseed42; eval/inference_mode. CPU smoke futuremutation and weightreload exact. GPU smoke comparison recorded. No pretrained historical trainingcost claim.',
        integration='p=current*(1+cal)+weight*(expert-current); weight[0,1],cal[-.01,.01],1+cal-weight>=0. Calibration-only matchedcontrol. OnlyDEV targets used forfit.',
        objectives=['meanfive relativeerrors plus0.001mean-square coefficients','maximize minimum fiveDEVmean gains plus0.001mean-square coefficients'],
        constraints='FiveDEVmean ratios<=1; each of15foldmetric ratios<=1.02. Weakestobjective additionally epigraph. Actualretention recomputed with1e-8ratio tolerance.',
        selection='Preferactual5meanimprovements then4, positiveoverall>1e-6percent, majorityDEVimproved,maxsingle<=2percent. Freezeatmost2:largestmeanthenlargestweakestdistinct. Emptysetallowed. All18expertsretainedforparent separatelyregistered jointblend.',
        historical_repeatedly_exposed=True,independent_blind_validation=False,accuracy_target_percent=1.,
        confirmation_requires_root_authorization=True,no_automatic_submission=True))
    print('REGISTERED18_EXPERTS38_FITS')
def guard():
    p=read(ROOT/'protocol.json')
    assert p['meta_sha256']==sha(__file__)
    assert p['inference_sha256']==sha(ROOT/'moirai_run.py')
    assert p['score_dependency_sha256']==sha(PROJECT/'fusion_innovation_20261018/coarse_run.py')
    assert p['metrics_dependency_sha256']==sha(PROJECT/'lstm_scratch/lstm_lab/core.py')
    assert p['data']==Data().fingerprint
    for o in DEV: assert sha(CURRENT/f'{o}.npy')==p['baseline_hashes'][str(o)]
    return p
def design(name,o):
    base=current(o)
    if name is None:return base,base[...,None]
    path=ROOT/'runs/experts'/name/f'{o}.npy'; q=np.load(path,allow_pickle=False)
    assert q.shape==(289,217) and np.isfinite(q).all() and (q>=0).all()
    return base,np.stack([q-base,base],axis=-1)
def fit(name,obj):
    des=[design(name,o) for o in DEV];base=np.stack([a for a,d in des]);d=np.stack([d for a,d in des])
    y=np.stack([Data().values[o:o+289] for o in DEV]);score=Scores(y,base,d);n=d.shape[-1]
    bounds=[(-.01,.01)] if name is None else [(0,1),(-.01,.01)]
    def fun(x):
        v,g=score(x[:n]);pen=.001*np.mean(x[:n]**2);pg=.002*x[:n]/n
        return (v.mean()+pen,g.mean((0,1))+pg) if obj=='mean' else (-x[-1]+pen,np.r_[pg,-1.])
    def con(x):
        v,g=score(x[:n]);val=np.r_[(1.02-v).ravel(),1-v.mean(0)]
        jac=np.vstack([-g.reshape(-1,n),-g.mean(0)])
        if name is not None:val=np.r_[val,1+x[1]-x[0]];jac=np.vstack([jac,[-1,1]])
        if obj=='weakest':
            jac=np.column_stack([jac,np.zeros(len(val))]);val=np.r_[val,1-v.mean(0)-x[-1]]
            jac=np.vstack([jac,np.column_stack([-g.mean(0),-np.ones(5)])])
        return val,jac
    x0=np.zeros(n+(obj=='weakest'))
    if obj=='weakest':bounds += [(-.1,.1)]
    result=minimize(lambda x:fun(x)[0],x0,jac=lambda x:fun(x)[1],bounds=bounds,
        constraints=[dict(type='ineq',fun=lambda x:con(x)[0],jac=lambda x:con(x)[1])],
        method='SLSQP',options=dict(maxiter=250,ftol=1e-11))
    co=result.x[:n]; ps={o:np.maximum(a+dd@co,0) for o,(a,dd) in zip(DEV,des)}
    info=summarize(ps,DEV);label=(name or 'calibration_control')+'_'+obj
    dest=ROOT/'runs/development'/label;dest.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():np.save(dest/f'{o}.npy',p)
    info.update(name=label,expert=name,objective=obj,coefficients=co.tolist(),
        optimization_success=bool(result.success),optimization_message=str(result.message),
        minimum_constraint=float(con(result.x)[0].min()),
        predictions={str(o):dict(path=(dest/f'{o}.npy').relative_to(PROJECT).as_posix(),sha256=sha(dest/f'{o}.npy')) for o in DEV})
    write(dest/'result.json',info);return info
def search():
    p=guard();assert not (ROOT/'runs/frozen.json').exists()
    names=[expert_name(c,q) for c in configs() for q in QUANTILES]
    expertrows=[]
    for name in names:
        ps={o:np.load(ROOT/'runs/experts'/name/f'{o}.npy',allow_pickle=False) for o in DEV}
        info=summarize(ps,DEV);info['name']=name
        info['predictions']={str(o):dict(path=(ROOT/'runs/experts'/name/f'{o}.npy').relative_to(PROJECT).as_posix(),sha256=sha(ROOT/'runs/experts'/name/f'{o}.npy')) for o in DEV}
        expertrows.append(info)
    write(ROOT/'runs/experts_development.json',expertrows)
    rows=[]
    for name in [None]+names:
        for obj in ['mean','weakest']:
            row=fit(name,obj);rows.append(row);write(ROOT/'runs/screen.json',rows)
            print('FIT',row['name'],round(row['mean_gain_percent'],6),row['metric_wins'],row['coefficients'],flush=True)
def freeze():
    p=guard();assert not (ROOT/'runs/frozen.json').exists();rows=read(ROOT/'runs/screen.json');assert len(rows)==38
    pool=[r for r in rows if r['five'] and r['minimum_constraint']>=-1e-7];tier='five'
    if not pool:pool=[r for r in rows if r['four'] and r['minimum_constraint']>=-1e-7];tier='four_fallback'
    chosen=[]
    if pool:
        chosen=[max(pool,key=lambda r:(round(r['mean_gain_percent'],7),r['weakest_gain_percent']))]
        other=sorted([r for r in pool if r['name']!=chosen[0]['name']],key=lambda r:(round(r['weakest_gain_percent'],7),r['mean_gain_percent']),reverse=True)
        for row in other:
            if any(not np.allclose(np.load(PROJECT/row['predictions'][str(o)]['path']),np.load(PROJECT/chosen[0]['predictions'][str(o)]['path']),rtol=1e-9,atol=1e-4) for o in DEV):chosen.append(row);break
    write(ROOT/'runs/frozen.json',dict(created_unix=time.time(),protocol_sha256=sha(ROOT/'protocol.json'),
        screen_sha256=sha(ROOT/'runs/screen.json'),expert_manifest_sha256=sha(ROOT/'runs/experts_development.json'),
        selected=chosen,tier=tier if chosen else 'none',CONF_not_read=True,historical_not_blind=True,
        all18_experts_preserved=True,current_retained_until_confirmation=True))
    print('FROZEN',[(r['name'],r['mean_gain_percent']) for r in chosen],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','search','freeze']);a=ap.parse_args();globals()[a.command]()
