"""Seed-aware and leave-one-development-origin-out coefficient averaging."""
from pathlib import Path
import argparse,time,platform,functools
import core as c
import numpy as np
import pandas as pd
from scipy.optimize import minimize
ROOT=c.ROOT;PARENT=c.PARENT
MEMBERS={'seed_only':['previous_mean','previous_weak','mid_pure','old_pure'],
         'diverse':['previous_mean','previous_weak','mid_pure','old_pure','dynamic','lowrank','old_margin'],
         'control':[]}

def paths(o):
    out={}
    for seed in c.SEEDS:
        tag='equal_average' if seed=='mean' else seed
        for kind in ['mean','weak']:
            name='all_g5_'+('weakest' if kind=='weak' else 'mean')
            folder=f'accuracy_shape_next/runs/joint_final/{name}' if seed=='42' else f'accuracy_shape_next/runs/exploratory_seed_variants/{name}/{tag}'
            out[f'previous_{kind}_{seed}']=PARENT/f'{folder}/{o}.npy'
        for key,folder in [('mid_pure','lstm_midband_next'),('old_pure','lstm_accuracy_next')]:
            out[f'{key}_{seed}']=PARENT/f'{folder}/runs/final/ensemble/{tag}/{o}.npy'
        if seed!='mean':
            for key,name,step in [('dynamic','dynamic_scale_l1_medium',400),('lowrank','lowrank_scale_l1_large',120)]:
                out[f'{key}_{seed}']=PARENT/f'fusion_accuracy_next/runs/experts/{name}/seed{seed}/{o}/prediction{step:04}.npy'
    out['old_margin']=PARENT/f'fusion_margin_next/runs/final/diverse_joint9_minimum_gain_p0.1/{o}.npy'
    return out

def register():
    assert not (ROOT/'protocol.json').exists()
    c.write(ROOT/'protocol.json',{'source_sha256':{p.name:c.sha(p) for p in [Path(__file__),ROOT/'core.py']},
        'created_unix':time.time(),'reference':c.BASE,'current_hashes':{str(o):c.sha(PARENT/f'{c.BASE}/{o}.npy') for o in c.ALL+[1728]},
        'data':c.Data().fingerprint,'development':c.DEV,'confirmation':c.CONF,
        'families':['seed_only','diverse'],'groups':[1,5],'objectives':['mean','weakest'],
        'policies':['pooled','seed_robust','fold_bagged'],'max_configurations':28,
        'controls':'Four calibration-only recipes, both objectives and pooled/fold_bagged policies. No seed selection.',
        'seed_robust':'Shared weights constrained on equal-mean experts AND each of seeds42/1903/2026. All four scenarios have each mean metric improve >=.002% and every fold metric <=1% worse.',
        'fold_bagged':'Fit the identical constrained objective to each pair of DEV origins; average the three coefficient vectors without inspecting omitted CONF. Subfit feasibility and optimizer success required.',
        'bounds':'Per-expert gate coefficients [0,.4], sum<=.75/gate; five load calibrations [-.01,.01]; expert logdelta clipped to +/-log1.5.',
        'penalty':.03,'selection':'Freeze at most highest weakest metric and highest mean among feasible five-mean majority-improving recipes; four-mean only when no five. No successful optimizer means ineligible. No failure forced into promotion.',
        'prior_exposure':'All existing seeds/experts and six historical intervals already exposed. New fitted weights use DEV only; not a blind validation.',
        'new_joint':'After two agents independently freeze DEV recipes, root combines at most first2 of pure, fusion and seed routes with bounded weights, then freezes before reading new branch CONF scores.',
        'sources':[{'url':'https://www.janmagnus.nl/papers/JRM113a.pdf','use':'Finite-sample error in fitted combination weights motivates explicit averaging/control; not an implementation of the paper.'}],
        'automatic_submission':False})
    c.write(ROOT/'inputs.json',{str(o):{k:{'path':p.relative_to(PARENT).as_posix(),'sha256':c.sha(p)} for k,p in paths(o).items()} for o in c.ALL+[1728]})
    c.write(ROOT/'environment.json',{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':__import__('scipy').__version__})

def guard():
    reg=c.read(ROOT/'protocol.json')
    for name,h in reg['source_sha256'].items():assert c.sha(ROOT/name)==h
    assert c.Data().fingerprint==reg['data']
    for o in c.ALL+[1728]:assert c.sha(PARENT/f'{c.BASE}/{o}.npy')==reg['current_hashes'][str(o)]
    return reg

@functools.lru_cache(maxsize=7)
def arrays(o):
    assert o in c.DEV or (ROOT/'runs/frozen.json').exists()
    result={}
    for key,info in c.read(ROOT/'inputs.json')[str(o)].items():
        p=PARENT/info['path'];assert c.sha(p)==info['sha256'];a=np.load(p,allow_pickle=False)
        assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all();result[key]=a
    for key in ['dynamic','lowrank']:result[key+'_mean']=np.mean([result[key+'_'+s] for s in c.SEEDS[1:]],axis=0)
    return result

def design(o,family,groups,seed='mean',history=None):
    if history is not None:assert len(history)==o
    base=c.current(o);hat=c.b.hats(base);gate=hat if groups==5 else np.ones((*base.shape,1));a=arrays(o);columns=[];names=[]
    for key in MEMBERS[family]:
        p=a[key] if key=='old_margin' else a[key+'_'+seed]
        delta=np.expm1(np.log1p(base)+np.clip(np.log1p(p)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
        for g in range(groups):columns.append(delta*gate[...,g]);names.append(f'{key}_g{g}')
    for g in range(5):columns.append(base*hat[...,g]);names.append(f'calibration{g}')
    return base,np.stack(columns,-1),names,len(MEMBERS[family])*groups

def fit_once(family,groups,objective,origins,seeds):
    indexes=[(seed,o) for seed in seeds for o in origins];fs=[design(o,family,groups,seed) for seed,o in indexes]
    base=np.stack([f[0] for f in fs]);d=np.stack([f[1] for f in fs]);n=d.shape[-1];mix=fs[0][3]
    y=np.stack([c.Data().values[o:o+289] for _,o in indexes]);ref=np.array([[c.metrics(y[i],base[i])[k] for k in c.METRICS] for i in range(len(y))])
    scores=c.Scores(y,base,d,ref);weak=objective=='weakest';sums=np.zeros((groups,n))
    for g in range(groups):sums[g,g:mix:groups]=1
    def fun(x):
        r,j=scores(x[:n]);penalty=.03*np.mean(x[:n]**2);gradient=.06*x[:n]/n
        return (-x[n]+penalty,np.r_[gradient,-1.]) if weak else (r.mean()+penalty,j.mean((0,1))+gradient)
    def cons(x):
        r,j=scores(x[:n]);margin=x[n] if weak else .00002
        return np.r_[(1-margin-r.reshape(len(seeds),len(origins),5).mean(1)).ravel(),(1.01-r).ravel(),.75-sums@x[:n]]
    def jac(x):
        r,j=scores(x[:n]);head=-j.reshape(len(seeds),len(origins),5,n).mean(1).reshape(-1,n)
        result=np.concatenate([head,-j.reshape(-1,n),-sums])
        return np.column_stack([result,np.r_[-np.ones(len(seeds)*5),np.zeros(result.shape[0]-len(seeds)*5)]]) if weak else result
    opt=minimize(fun,np.r_[np.zeros(n),.00002] if weak else np.zeros(n),jac=True,method='SLSQP',
        bounds=[(0,.4)]*mix+[(-.01,.01)]*5+([(.00002,.03)] if weak else []),
        constraints=[dict(type='ineq',fun=cons,jac=jac)],options=dict(maxiter=120,ftol=1e-10))
    return {'coefficients':opt.x[:n].tolist(),'feature_names':fs[0][2],'feasible':bool(cons(opt.x).min()>=-1e-7),
            'optimizer_success':bool(opt.success),'message':str(opt.message),'origins':origins,'seeds':seeds}

def fit(family,groups,objective,policy):
    start=time.perf_counter();sub=[]
    if policy=='fold_bagged':
        for omit in c.DEV:sub.append(fit_once(family,groups,objective,[o for o in c.DEV if o!=omit],['mean']))
    else:sub=[fit_once(family,groups,objective,c.DEV,c.SEEDS if policy=='seed_robust' else ['mean'])]
    coefficients=np.mean([r['coefficients'] for r in sub],axis=0);predictions={}
    for o in c.DEV:
        base,d,names,_=design(o,family,groups);assert names==sub[0]['feature_names'];predictions[o]=np.maximum(base+d@coefficients,0)
    name=f'{family}_g{groups}_{objective}_{policy}';out=ROOT/f'runs/development/{name}';out.mkdir(parents=True,exist_ok=True)
    for o,p in predictions.items():np.save(out/f'{o}.npy',p)
    row=c.report(predictions,c.DEV);row.update(name=name,family=family,groups=groups,objective=objective,policy=policy,
        coefficients=coefficients.tolist(),feature_names=sub[0]['feature_names'],subfits=sub,
        feasible=all(r['feasible'] and r['optimizer_success'] for r in sub),seconds=time.perf_counter()-start)
    c.write(out/'result.json',row);print('SEED_DEV',name,row['mean_gain_percent'],row['mean_metric_wins'],row['feasible'],flush=True);return row

def search():
    guard();assert not (ROOT/'runs/frozen.json').exists();rows=[]
    configs=[(f,g,o,p) for f in ['seed_only','diverse'] for g in [1,5] for o in ['mean','weakest'] for p in ['pooled','seed_robust','fold_bagged']]
    configs+=[('control',1,o,p) for o in ['mean','weakest'] for p in ['pooled','fold_bagged']]
    for args in configs:rows.append(fit(*args));c.write(ROOT/'runs/screen.json',rows)
    pool=[r for r in rows if r['feasible'] and r['preferred_five'] and r['family']!='control']
    if not pool:pool=[r for r in rows if r['feasible'] and r['fallback_four'] and r['family']!='control']
    selected=[]
    if pool:
        a=max(pool,key=lambda r:(round(r['weakest_mean_gain_percent'],5),r['mean_gain_percent']));z=max(pool,key=lambda r:r['mean_gain_percent'])
        selected=[a]+([z] if a['name']!=z['name'] else [])
    c.write(ROOT/'runs/frozen.json',{'selected':selected,'source_sha256':c.sha(__file__),'protocol_sha256':c.sha(ROOT/'protocol.json'),
                                   'inputs_sha256':c.sha(ROOT/'inputs.json'),'created_unix':time.time(),'new_confirmation_scores_read':False})
    print('SEED_FROZEN',[r['name'] for r in selected],flush=True)

def confirm():
    guard();f=c.read(ROOT/'runs/frozen.json');assert not (ROOT/'runs/confirmation.json').exists()
    assert f['source_sha256']==c.sha(__file__) and f['protocol_sha256']==c.sha(ROOT/'protocol.json') and f['inputs_sha256']==c.sha(ROOT/'inputs.json')
    rows=[];data=c.Data()
    for recipe in f['selected']:
        sensitivity=[]
        for seed in c.SEEDS:
            out=ROOT/f"runs/final/{recipe['name']}/{seed}";out.mkdir(parents=True,exist_ok=True);predictions={}
            for o in c.ALL+[1728]:
                base,d,names,_=design(o,recipe['family'],recipe['groups'],seed);assert names==recipe['feature_names']
                p=np.maximum(base+d@np.array(recipe['coefficients']),0);predictions[o]=p;np.save(out/f'{o}.npy',p)
                if seed=='mean' and o in c.DEV:np.testing.assert_array_equal(p,np.load(ROOT/f"runs/development/{recipe['name']}/{o}.npy"))
            frame=pd.DataFrame(predictions[1728],columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:]);frame.to_csv(out/'candidate.csv',index=False)
            sensitivity.append({'seed':seed,'all_six':c.report(predictions,c.ALL),'confirmation_only':c.report(predictions,c.CONF)})
        rows.append({'name':recipe['name'],'results':sensitivity});print('SEED_CONFIRM',recipe['name'],sensitivity[0]['all_six']['mean_gain_percent'],flush=True)
    c.write(ROOT/'runs/confirmation.json',{'results':rows,'frozen_sha256':c.sha(ROOT/'runs/frozen.json')})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','search','confirm']);a=p.parse_args();globals()[a.command]()
