"""Fixed-cache, development-only margin/mean forecast combinations.

Only this directory is writable. Current means the fixed asinh baseline.
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'
import argparse, functools, hashlib, json, platform, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / 'fusion_balanced'))
import balanced as b
Data, metrics, METRICS, sha = b.Data, b.metrics, b.METRICS, b.sha
DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
ALL = sorted(DEV + CONF)
SEEDS = [42, 1903, 2026]
FAMILIES = ['calibration', 'pure', 'diverse']
GATES = ['load5', 'horizon3', 'joint9']
OBJECTIVES = ['mean', 'minimum_gain']
PENALTIES = [.01, .1]
BASE = 'foundation_scale_next/runs/final/asinh_c288_q35_mean'
MEMBERS = {
    'calibration': [],
    'pure': ['pure0', 'pure1', 'pure2'],
    'diverse': ['pure_equal', 'tree_equal', 'dynamic', 'lowrank', 'chronos', 'timesfm', 'asinh'],
}

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def source_files():
    return [Path(__file__), PROJECT/'fusion_balanced/balanced.py',
            PROJECT/'fusion_frontier/common.py', PROJECT/'lstm_scratch/lstm_lab/core.py']

def paths(o):
    p = {'current': PROJECT/BASE/f'{o}.npy'}
    for i in range(3):
        for s in SEEDS:
            p[f'pure{i}_seed{s}'] = PROJECT/f'lstm_accuracy_next/runs/final/member{i}/{s}/{o}.npy'
    for name, steps in [('dynamic_scale_l1_medium',400), ('lowrank_scale_l1_large',120)]:
        for s in SEEDS:
            key = name.split('_')[0]
            p[f'{key}_seed{s}'] = PROJECT/f'fusion_accuracy_next/runs/experts/{name}/seed{s}/{o}/prediction{steps:04}.npy'
    p['tree_log'] = PROJECT/f'fusion_next/runs/selected_tree/{o}/log_l1_l7_n300.npy'
    for short, branch in [('quantile','log_quantile40_l15_n150'),('linear','linear_l1_l7_n150')]:
        p[f'tree_{short}'] = PROJECT/f'fusion_balanced/followup_diverse/runs/trees/{branch}/{o}/prediction.npy'
    for name in ['chronos','timesfm']:
        p[name] = PROJECT/f'lstm_scratch/runs/main/reference/{name}_{o}.npy'
    p['asinh'] = PROJECT/f'foundation_scale_next/runs/raw/asinh_c288_q35/{o}.npy'
    return p

def manifest(o):
    return {k:{'path':str(p.relative_to(PROJECT)).replace('\\','/'),'sha256':sha(p)} for k,p in paths(o).items()}

def assert_source():
    p=read(ROOT/'protocol.json')
    for name,h in p['source_sha256'].items(): assert sha(PROJECT/name)==h, name
    assert Data().fingerprint==p['data_fingerprint']

@functools.lru_cache(maxsize=14)
def arrays(o):
    # This guard also prevents accidental future-cache reads during development.
    assert o in DEV or (ROOT/'runs/frozen.json').exists(), 'Freeze DEV before reading CONF/final.'
    binding=read(ROOT/'inputs_development.json') if o in DEV else read(ROOT/'inputs_confirmation.json')
    out={}
    for name,p in paths(o).items():
        assert sha(p)==binding[str(o)][name]['sha256'], (o,name)
        a=np.asarray(np.load(p,allow_pickle=False),dtype=np.float64)
        assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all(), (o,name)
        out[name]=a
    return out

def members(a,seed='mean'):
    out={}
    seeds=SEEDS if seed=='mean' else [int(seed)]
    for name in ['pure0','pure1','pure2','dynamic','lowrank']:
        out[name]=np.mean([a[f'{name}_seed{s}'] for s in seeds],axis=0)
    out['pure_equal']=np.mean([out[f'pure{i}'] for i in range(3)],axis=0)
    out['tree_equal']=np.mean([a[f'tree_{n}'] for n in ['log','quantile','linear']],axis=0)
    for name in ['chronos','timesfm','asinh']:out[name]=a[name]
    return out

def gates(base,kind):
    if kind=='load5':return b.hats(base)
    horizon=np.broadcast_to(np.eye(3)[np.minimum(np.arange(289)//96,2)][:,None,:],(289,217,3))
    if kind=='horizon3':return horizon
    # Smooth observable-load partition; middle region is 300k, not future truth.
    knots=np.log([1e5,3e5,1.5e6]);v=np.clip(np.log(np.maximum(base,1)),*knots[[0,-1]])
    hats=[]
    for k in range(3):
        l=(v-knots[k-1])/(knots[k]-knots[k-1]) if k else np.ones_like(v)
        r=(knots[k+1]-v)/(knots[k+1]-knots[k]) if k<2 else np.ones_like(v)
        hats.append(np.maximum(0,np.minimum(l,r)))
    return (np.stack(hats,-1)[..., :,None]*horizon[...,None,:]).reshape(289,217,9)

def design(o,family,gate,seed='mean',available_history=None):
    # History is deliberately not used: all gates depend only on frozen forecasts
    # and a known lead index. The optional prefix argument supports leak auditing.
    if available_history is not None:assert len(available_history)==o
    a=arrays(o);base=a['current'];g=gates(base,gate);m=members(a,seed)
    columns=[];names=[]
    for name in MEMBERS[family]:
        clipped=np.expm1(np.log1p(base)+np.clip(np.log1p(m[name])-np.log1p(base),-np.log(1.5),np.log(1.5)))
        d=clipped-base
        for j in range(g.shape[-1]):columns.append(d*g[...,j]);names.append(f'{name}:gate{j}')
    mix=len(columns)
    for j in range(g.shape[-1]):columns.append(base*g[...,j]);names.append(f'calibration:gate{j}')
    return base,np.stack(columns,-1),names,mix,g.shape[-1]

def report(ps,origins):
    data=Data();folds=[]
    for o in origins:
        y=data.values[o:o+289];score=metrics(y,ps[o]);ref=metrics(y,arrays(o)['current'])
        r=np.array([score[k]/ref[k] for k in METRICS])
        folds.append({'origin':o,'metrics':score,'current_metrics':ref,'ratios':r.tolist(),
                      'gain_percent':float(100*(1-r.mean())),'metric_gain_percent':dict(zip(METRICS,(100*(1-r)).tolist())),
                      'improved_metrics':int((r<1).sum())})
    ratios=np.array([row['ratios'] for row in folds]);mean=ratios.mean(0)
    return {'folds':folds,'mean_gain_percent':float(100*(1-ratios.mean())),
            'metric_gain_percent':dict(zip(METRICS,(100*(1-mean)).tolist())),
            'minimum_metric_mean_gain_percent':float(100*(1-mean.max())),
            'mean_metric_wins':int((mean<1).sum()),'mean_metric_wins_margin':int((mean<1-1e-7).sum()),
            'improved_folds':int((ratios.mean(1)<1).sum()),
            'worst_single_deterioration_percent':float(100*max(0,ratios.max()-1)),
            'worst_fold_gain_percent':float(100*(1-ratios.mean(1).max()))}

def config_name(family,gate,objective,penalty):return f'{family}_{gate}_{objective}_p{penalty}'

def register():
    assert not (ROOT/'protocol.json').exists()
    p={'created_epoch':time.time(),'current_reference':BASE,'development_origins':DEV,'confirmation_origins':CONF,
       'families':MEMBERS,'gates':GATES,'objectives':OBJECTIVES,'penalties':PENALTIES,
       'maximum_configurations':36,'maximum_frozen_candidates':2,
       'member_policy':'Pure 3 architecture families each mean seeds 42/1903/2026. Diverse uses equally weighted nine pure networks, equally weighted fixed old log/quantile/linear trees, mean three seeds of dynamic and lowrank, fixed Chronos/TimesFM/asinh experts. No member training or checkpoint selection.',
       'gate_policy':'load5 uses 50k/150k/300k/1M/3M log-load smooth hats. horizon3 uses lead 0:96,96:192,192:289. joint9 crosses 100k/300k/1.5M smooth log-load hats with horizon3. All depend on CURRENT predictions or known lead only.',
       'bounds':'Branch coefficients nonnegative, sum per gate <=0.45; calibrations +/-0.025. Each member relative to current clipped to factor1.5 first. All families have exactly matched calibration design.',
       'objectives_policy':'mean minimizes mean of 15 relative errors; minimum_gain maximizes minimum of five DEV-mean metric improvements through epigraph tau. Both constrain five DEV metric means <=1 and every fold/metric <=1.02. Quadratic penalty is mean of branch squared weights plus 25 times mean calibration squared weights; no artificial target margin.',
       'search':'SLSQP analytic gradients, start zero weights/tau0, maxiter180 ftol1e-10. Fixed numeric feasibility tolerance 2e-7. Any nonconverged/infeasible result retained in failure records, never eligible.',
       'selection':'Eligible requires optimizer success, constraints within2e-7, DEV overall positive, majority folds mean improve. Prefer 5 mean metrics improving by >0.00001 percentage points; then4; then failures are explicitly retained. Freeze one highest mean gain and one highest minimum metric mean gain with distinct DEV predictions. Ranking is rounded to0.00001 percentage points then prefers fewer active parameters. Calibration control participates, and candidate gains over its matched control are reported; no required win over control imposed after seeing outcomes.',
       'sensitivity':'Fixed coefficients, current reference unchanged. Replace all stochastic members by corresponding seed42/1903/2026, and arithmetic average the three resulting predictions. Main recipe uses averaged members before clipping. No seed selection.',
       'confirmation_policy':'No CONF array reads before frozen.json. Then one confirm command, plus fixed sensitivity; do not refit or disclose CONF to parent before joint freeze.',
       'history_previously_exposed':True,'independent_holdout':False,
       'source_sha256':{str(p.relative_to(PROJECT)).replace('\\','/'):sha(p) for p in source_files()},
       'data_fingerprint':Data().fingerprint,
       'provenance_files':{str(p.relative_to(PROJECT)).replace('\\','/'):sha(p) for p in [PROJECT/'lstm_accuracy_next/runs/frozen.json',PROJECT/'fusion_accuracy_next/runs/frozen.json',PROJECT/'foundation_scale_next/runs/frozen.json']}}
    write(ROOT/'protocol.json',p)
    write(ROOT/'inputs_development.json',{str(o):manifest(o) for o in DEV})
    write(ROOT/'environment.json',{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':__import__('scipy').__version__,'threads':4,'gpu_used':False})
    print('Registered36 configurations; bound only DEV inputs.',flush=True)

def fit(family,gate,objective,penalty):
    start=time.perf_counter();data=Data();features=[design(o,family,gate) for o in DEV]
    base=np.stack([f[0] for f in features]);delta=np.stack([f[1] for f in features]);n=delta.shape[-1]
    y=np.stack([data.values[o:o+289] for o in DEV]);ref=np.array([[metrics(y[i],base[i])[k] for k in METRICS] for i in range(3)])
    scores=b.Scores(y,base,delta,ref);mix=features[0][3];ng=features[0][4];branches=len(MEMBERS[family])
    regw=np.r_[np.full(mix,1/max(mix,1)),np.full(ng,25/ng)]
    def fun(z):
        x=z[:n];r,g=scores(x);reg=penalty*np.sum(regw*x*x);grad=2*penalty*regw*x
        return (float(r.mean()+reg),g.mean((0,1))+grad) if objective=='mean' else (float(-z[-1]+.01*r.mean()+reg),np.r_[.01*g.mean((0,1))+grad,-1.])
    def cons(z):
        x=z[:n];r,g=scores(x)
        vals=[1-r.mean(0),1.02-r.ravel()]
        if mix:vals.append(.45-x[:mix].reshape(branches,ng).sum(0))
        if objective=='minimum_gain':vals.append(1-r.mean(0)-z[-1])
        return np.concatenate(vals)
    def jac(z):
        r,g=scores(z[:n]);grads=[-g.mean(0),-g.reshape(15,n)]
        if mix:grads.append(np.c_[-np.tile(np.eye(ng),(1,branches)),np.zeros((ng,ng))])
        j=np.concatenate(grads)
        if objective=='minimum_gain':j=np.r_[np.c_[j,np.zeros(len(j))],np.c_[-g.mean(0),-np.ones(5)]]
        return j
    bounds=[(0,.45)]*mix+[(-.025,.025)]*ng
    z=np.zeros(n)
    if objective=='minimum_gain':bounds.append((-.1,.1));z=np.r_[z,0.]
    opt=minimize(fun,z,jac=True,bounds=bounds,constraints=[{'type':'ineq','fun':cons,'jac':jac}],method='SLSQP',options={'maxiter':180,'ftol':1e-10})
    x=opt.x[:n];ps={o:base[i]+delta[i]@x for i,o in enumerate(DEV)}
    assert all((p>=0).all() for p in ps.values())
    name=config_name(family,gate,objective,penalty);out=ROOT/'runs/development'/name;out.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():np.save(out/f'{o}.npy',p)
    result={'name':name,'family':family,'gate':gate,'objective':objective,'penalty':penalty,
            'coefficients':x.tolist(),'feature_names':features[0][2],'mix_count':mix,'groups':ng,
            'optimizer_success':bool(opt.success),'optimizer_message':str(opt.message),'iterations':int(opt.nit),
            'min_constraint':float(cons(opt.x).min()),'active_coefficients':int((np.abs(x)>1e-5).sum()),
            'tau':float(opt.x[-1]) if objective=='minimum_gain' else None,
            'development':report(ps,DEV),'seconds':time.perf_counter()-start,'prediction_sha256':{str(o):sha(out/f'{o}.npy') for o in DEV}}
    write(out/'result.json',result)
    print(name,'gain',round(result['development']['mean_gain_percent'],6),'min',round(result['development']['minimum_metric_mean_gain_percent'],6),'ok',opt.success,'sec',round(result['seconds'],2),flush=True)
    return result

def search():
    assert_source();assert not (ROOT/'runs/frozen.json').exists();rows=[]
    for family in FAMILIES:
        for gate in GATES:
            for objective in OBJECTIVES:
                for penalty in PENALTIES:
                    path=ROOT/'runs/development'/config_name(family,gate,objective,penalty)/'result.json'
                    row=read(path) if path.exists() else fit(family,gate,objective,penalty);rows.append(row)
                    write(ROOT/'runs/screen.json',rows)

def freeze():
    assert_source();target=ROOT/'runs/frozen.json';assert not target.exists()
    rows=read(ROOT/'runs/screen.json');assert len(rows)==36
    for r in rows:
        control=next(c for c in rows if c['family']=='calibration' and all(c[k]==r[k] for k in ['gate','objective','penalty']))
        r['matched_calibration']={'name':control['name'],'development_mean_gain_percent':control['development']['mean_gain_percent'],
            'increment_mean_gain_percentage_points':r['development']['mean_gain_percent']-control['development']['mean_gain_percent']}
    eligible=[r for r in rows if r['optimizer_success'] and r['min_constraint']>=-2e-7 and r['development']['mean_gain_percent']>0 and r['development']['improved_folds']>=2]
    assert eligible,'All results failed; inspect failures without CONF.'
    quality=max(r['development']['mean_metric_wins_margin'] for r in eligible)
    pool=[r for r in eligible if r['development']['mean_metric_wins_margin']==quality]
    selected=[]
    for key in ['mean_gain_percent','minimum_metric_mean_gain_percent']:
        ranked=sorted(pool,key=lambda r:(-round(r['development'][key],5),r['active_coefficients'],-round(r['development']['mean_gain_percent'],5)))
        for r in ranked:
            if not any(np.allclose(np.load(ROOT/f'runs/development/{r["name"]}/720.npy'),np.load(ROOT/f'runs/development/{s["name"]}/720.npy'),rtol=1e-8,atol=.01) for s in selected):
                selected.append(r);break
    write(ROOT/'runs/screen_with_controls.json',rows)
    write(target,{'selected':selected,'created_epoch':time.time(),'source_sha256':sha(__file__),'protocol_sha256':sha(ROOT/'protocol.json'),
                  'development_binding_sha256':sha(ROOT/'inputs_development.json'),'development_metric_wins_tier':quality,
                  'confirmation_read':False,'historical_exploratory':True})
    write(ROOT/'runs/handoff_development.json',{'frozen_sha256':sha(target),'candidates':[
        {'name':r['name'],'recipe_sha256':hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest(),
         'development_predictions':{str(o):{'path':str((ROOT/f'runs/development/{r["name"]}/{o}.npy').relative_to(PROJECT)).replace('\\','/'),'sha256':r['prediction_sha256'][str(o)]} for o in DEV}} for r in selected]})
    print('FROZEN',[r['name'] for r in selected],flush=True)

def predict(recipe,o,seed='mean',history=None):
    base,d,names,_,_=design(o,recipe['family'],recipe['gate'],seed,history)
    assert names==recipe['feature_names'];p=base+d@np.asarray(recipe['coefficients']);assert (p>=0).all()
    return p

def csv(p,path):
    data=Data();frame=pd.DataFrame(p,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:]);frame.to_csv(path,index=False)
    check=pd.read_csv(path);assert len(check)==289 and check.columns.tolist()==['timestamp',*data.columns]
    assert np.isfinite(check[data.columns]).all().all() and (check[data.columns]>=0).all().all()
    return sha(path)

def confirm():
    assert_source();f=read(ROOT/'runs/frozen.json');assert f['source_sha256']==sha(__file__)
    assert f['protocol_sha256']==sha(ROOT/'protocol.json') and f['development_binding_sha256']==sha(ROOT/'inputs_development.json')
    target=ROOT/'runs/confirmation.json';assert not target.exists()
    write(ROOT/'inputs_confirmation.json',{str(o):manifest(o) for o in [*CONF,1728]})
    results=[]
    for recipe in f['selected']:
        ps={o:predict(recipe,o) for o in [*ALL,1728]};out=ROOT/'runs/final'/recipe['name'];out.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(out/f'{o}.npy',p)
        row={'name':recipe['name'],'development':report(ps,DEV),'confirmation':report(ps,CONF),'all_six':report(ps,ALL),
             'csv_sha256':csv(ps[1728],out/'candidate.csv'),'prediction_sha256':{str(o):sha(out/f'{o}.npy') for o in [*ALL,1728]}}
        sensitivity={};seedpreds={}
        for seed in SEEDS:
            sp={o:predict(recipe,o,str(seed)) for o in [*ALL,1728]};seedpreds[seed]=sp
            sd=ROOT/'runs/sensitivity'/recipe['name']/str(seed);sd.mkdir(parents=True,exist_ok=True)
            for o,p in sp.items():np.save(sd/f'{o}.npy',p)
            sensitivity[str(seed)]={'all_six':report(sp,ALL),'csv_sha256':csv(sp[1728],sd/'candidate.csv')}
        avg={o:np.mean([seedpreds[s][o] for s in SEEDS],axis=0) for o in [*ALL,1728]}
        sd=ROOT/'runs/sensitivity'/recipe['name']/'equal_average';sd.mkdir(parents=True,exist_ok=True)
        for o,p in avg.items():np.save(sd/f'{o}.npy',p)
        sensitivity['equal_average']={'all_six':report(avg,ALL),'csv_sha256':csv(avg[1728],sd/'candidate.csv')}
        row['sensitivity']=sensitivity;results.append(row)
    write(target,{'frozen_sha256':sha(ROOT/'runs/frozen.json'),'source_sha256':sha(__file__),'time_epoch':time.time(),'results':results})
    print('Confirmation and fixed seed sensitivity saved. No refitting.',flush=True)

def audit():
    assert_source();f=read(ROOT/'runs/frozen.json');data=Data();checks=[]
    for r in f['selected']:
        for o in ALL+[1728]:
            p=predict(r,o);saved=np.load(ROOT/f'runs/final/{r["name"]}/{o}.npy')
            diff=float(np.max(np.abs(p-saved)));assert diff==0
            prefix=data.values[:o].copy();p2=predict(r,o,history=prefix)
            modified=data.values.copy();modified[o:]*=1e4;p3=predict(r,o,history=modified[:o])
            assert np.array_equal(p,p2) and np.array_equal(p,p3)
            checks.append({'name':r['name'],'origin':o,'reload_max_abs':diff,'prefix_invariance':True,'step289_known_lead_only':True,
                           'prediction_sha256':sha(ROOT/f'runs/final/{r["name"]}/{o}.npy')})
    write(ROOT/'runs/audit.json',{'checks':checks,'note':'Audits combination from hash-bound fixed predictions, not a new base network weight reload. Base-model prefix/weight provenance remains in prior packages. No labels enter gates.','source_sha256':sha(__file__)})
    print('Combination reload and prefix invariance checks passed.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','search','freeze','confirm','audit']);args=parser.parse_args()
    globals()[args.command]()
