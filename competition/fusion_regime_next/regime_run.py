"""Prefix-only observable-regime mixtures above the latest frozen joint baseline."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_NUM_THREADS']='4'
import argparse,functools,hashlib,json,platform,sys,time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'fusion_margin_next'))
import margin_run as previous
b=previous.b;Data=b.Data;metrics=b.metrics;METRICS=b.METRICS;sha=b.sha
DEV=[720,864,1008];CONF=[576,1152,1439];ALL=sorted(DEV+CONF);SEEDS=[42,1903,2026]
CURRENT='accuracy_shape_next/runs/joint_final/all_g5_weakest'
FAMILIES={'calibration':[],'pure':['midband0','midband1','midband2'],
          'diverse':['midband_equal','pure_equal','tree_equal','dynamic','lowrank','chronos','timesfm','asinh']}
REGIMES=['level','volatility','periodicity','disagreement'];OBJECTIVES=['mean','minimum_gain'];PENALTIES=[.03,.3]
MARGIN=.00002

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def source_paths():return [Path(__file__),PROJECT/'fusion_margin_next/margin_run.py',PROJECT/'fusion_balanced/balanced.py',PROJECT/'fusion_frontier/common.py',PROJECT/'lstm_scratch/lstm_lab/core.py']

def paths(o):
    out=previous.paths(o);out['current']=PROJECT/CURRENT/f'{o}.npy'
    for i in range(3):
        for seed in SEEDS:out[f'midband{i}_seed{seed}']=PROJECT/f'lstm_midband_next/runs/final/member{i}/{seed}/{o}.npy'
    return out

def manifest(o):return {name:{'path':p.relative_to(PROJECT).as_posix(),'sha256':sha(p)} for name,p in paths(o).items()}

def assert_registered():
    reg=read(ROOT/'protocol.json');assert reg['data']==Data().fingerprint
    for name,h in reg['source_sha256'].items():assert sha(PROJECT/name)==h,name
    for name,h in reg['upstream_frozen_sha256'].items():assert sha(PROJECT/name)==h,name

@functools.lru_cache(maxsize=7)
def arrays(o):
    assert o in DEV or (ROOT/'runs/frozen.json').exists(),'Freeze before reading confirmation.'
    binding=read(ROOT/('inputs_development.json' if o in DEV else 'inputs_confirmation.json'))[str(o)]
    out={}
    for name,p in paths(o).items():
        assert sha(p)==binding[name]['sha256'],(o,name)
        a=np.asarray(np.load(p,allow_pickle=False),dtype=np.float64)
        assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all(),(o,name)
        out[name]=a
    return out

def members(a,seed='mean'):
    out=previous.members(a,seed);seeds=SEEDS if seed=='mean' else [int(seed)]
    for i in range(3):out[f'midband{i}']=np.mean([a[f'midband{i}_seed{s}'] for s in seeds],axis=0)
    out['midband_equal']=np.mean([out[f'midband{i}'] for i in range(3)],axis=0)
    return out

def hats3(values,knots):
    v=np.clip(values,knots[0],knots[-1])
    return np.stack([np.interp(v,knots,np.eye(3)[i]) for i in range(3)],axis=-1)

def regime_features(history,visible_members):
    """History is already cut at origin. No statistic is fit outside this prefix."""
    history=np.ascontiguousarray(history,dtype=np.float64);assert history.shape[0]>=432 and history.shape[1]==217
    z=np.log1p(history)
    level=np.mean(z[-36:]-z[-324:-288],axis=0)
    # Compare equally spaced increments, not raw level variability across clocks.
    recent=np.std(np.diff(z[-72:],axis=0),axis=0)
    older=np.std(np.diff(z[-360:-72],axis=0),axis=0)
    volatility=np.log((recent+.05)/(older+.05))
    left=z[-144:]-z[-144:].mean(0);right=z[-432:-288]-z[-432:-288].mean(0)
    periodicity=np.sum(left*right,axis=0)/np.maximum(np.sqrt(np.sum(left*left,axis=0)*np.sum(right*right,axis=0)),1e-8)
    # Same fixed expert panel for every family and matching calibration control.
    panel=['midband_equal','pure_equal','tree_equal','dynamic','lowrank','chronos','timesfm','asinh']
    disagreement=np.std(np.stack([np.log1p(visible_members[k]) for k in panel]),axis=0)
    return {'level':np.broadcast_to(level,(289,217)),'volatility':np.broadcast_to(volatility,(289,217)),
            'periodicity':np.broadcast_to(np.clip(periodicity,-1,1),(289,217)),'disagreement':disagreement}

def design(o,family,regime,seed='mean',history=None):
    history=Data().values[:o].copy() if history is None else np.asarray(history)
    assert len(history)==o,'Caller must supply visible prefix only.'
    a=arrays(o);base=a['current'];member=members(a,seed)
    # Freeze gate computation to the seed-mean panel so sensitivity replaces
    # experts only and does not inadvertently refit routing thresholds.
    observable=regime_features(history,members(a,'mean'))
    knots={'level':[-.35,0,.35],'volatility':[-np.log(2),0,np.log(2)],'periodicity':[-.25,.5,.95],'disagreement':[0,.15,.4]}[regime]
    gate=hats3(observable[regime],knots);load=b.hats(base);columns=[];names=[]
    for name in FAMILIES[family]:
        clipped=np.expm1(np.log1p(base)+np.clip(np.log1p(member[name])-np.log1p(base),-np.log(1.5),np.log(1.5)))
        delta=clipped-base
        for j in range(3):columns.append(delta*gate[...,j]);names.append(f'{name}:regime{j}')
    mix=len(columns)
    for j in range(5):columns.append(base*load[...,j]);names.append(f'calibration_load{j}')
    for j in range(3):columns.append(base*gate[...,j]);names.append(f'calibration_regime{j}')
    return base,np.stack(columns,axis=-1),names,mix,observable,gate

def report(preds,origins):
    data=Data();rows=[]
    for o in origins:
        y=data.values[o:o+289];m=metrics(y,preds[o]);ref=metrics(y,arrays(o)['current']);r=np.array([m[k]/ref[k] for k in METRICS])
        rows.append({'origin':o,'metrics':m,'current_metrics':ref,'ratios':r.tolist(),'mean_gain_percent':float(100*(1-r.mean())),
                     'metric_gain_percent':dict(zip(METRICS,(100*(1-r)).tolist())),'metric_wins':int((r<1).sum())})
    r=np.array([x['ratios'] for x in rows]);mean=r.mean(0)
    return {'folds':rows,'mean_gain_percent':float(100*(1-r.mean())),'metric_gain_percent':dict(zip(METRICS,(100*(1-mean)).tolist())),
            'minimum_metric_mean_gain_percent':float(100*(1-mean.max())),'mean_metric_wins':int((mean<1-1e-8).sum()),
            'majority_folds':bool((r.mean(1)<1).sum()>len(origins)/2),'improved_folds':int((r.mean(1)<1).sum()),
            'worst_single_deterioration_percent':float(100*max(0,r.max()-1)),'worst_fold_mean_gain_percent':float(100*(1-r.mean(1).max()))}

def cname(family,regime,objective,penalty):return f'{family}_{regime}_{objective}_p{penalty}'

def register():
    assert not (ROOT/'protocol.json').exists()
    freeze_paths=[PROJECT/'accuracy_shape_next/runs/joint_frozen.json',PROJECT/'lstm_midband_next/runs/frozen.json',
                  PROJECT/'lstm_accuracy_next/runs/frozen.json',PROJECT/'fusion_accuracy_next/runs/frozen.json']
    protocol={'created_epoch':time.time(),'current':CURRENT,'development_origins':DEV,'confirmation_origins':CONF,
       'families':FAMILIES,'regimes':REGIMES,'objectives':OBJECTIVES,'penalties':PENALTIES,'maximum_configurations':48,'maximum_frozen':2,
       'feature_boundary':'Strictly history[:origin], member forecasts, and known horizon. Level=mean log1p recent36 minus same36 one day earlier; volatility=log ratio std log increments recent72 vs preceding288 plus .05 floor; periodicity=correlation last144 vs same144 yesterday; disagreement=std log1p fixed eight-member panel. Three smooth gates with fixed knots. Seed-sensitivity gates stay at seed-mean panel.',
       'knots':{'level':[-.35,0,.35],'volatility':[-float(np.log(2)),0,float(np.log(2))],'periodicity':[-.25,.5,.95],'disagreement':[0,.15,.4]},
       'calibration_control':'Every expert family has exactly matching five-load plus three-regime calibration columns and bounds. Regime gates also use the identical seed-mean eight-member panel for calibration-only controls.',
       'bounds':'Each member/regime weight [0,.35], sum all members <=.35 per regime; five load calibration coefficients and three regime coefficients each[-.015,.015], combined calibration amplitude<=.03; expert deltas clipped tofactor1.5.',
       'optimization':'Mean of 15 current-relative errors or epigraph max-min of five mean gains, plus quadratic .03/.3 times (mean branch weights squared +25 mean calibration squared). Constraint fiveDEVmeans<=.99998 (gain>=.002%), all single fold metrics<=1.02; minimum_gain tau>=.00002. SLSQP maxiter180 ftol1e-10 from zero weights/tau.00002. Feasibility tolerance2e-7; no refit after confirmation.',
       'selection':'Eligible needs optimizer success, constraint violation<=2e-7, actual mean gain>0, majority DEVfolds improving, all5 mean gains>=.00198percent. Freeze best mean and best minimum metric mean with distinct DEV forecasts. Ties round1e-5percentage points then fewer active coefficients; freeze none if no eligible result. All 48 results retained. No runtime selection.',
       'sensitivity':'Fixed coefficients and current baseline. Replace stochastic expert member predictions with seed42/1903/2026; gate panel remains seed-mean. Also arithmetic average final three-seed combination predictions; diagnostic only and no candidate promotion.',
       'confirmation':'Read no CONF/final prediction arrays until DEV freeze. One fixed CONF invocation and matched controls/seed sensitivity. Keep CONF scores sealed from root until its joint freeze.',
       'historical_exploratory':True,'independent_holdout':False,'data':Data().fingerprint,
       'source_sha256':{p.relative_to(PROJECT).as_posix():sha(p) for p in source_paths()},
       'upstream_frozen_sha256':{p.relative_to(PROJECT).as_posix():sha(p) for p in freeze_paths},
       'sources':[{'url':'https://github.com/ts-kim/RevIN','use':'Mean/variance shift motivates visible-level and volatility regimes; no claim to reproduce RevIN normalization.'},
                  {'url':'https://github.com/kimanki/TAFAS','use':'Gated calibration motivates bounded adaptation; do not use partially revealed labels inside this competition prediction interval.'},
                  {'url':'https://arxiv.org/abs/2605.17250','use':'Protocol-clean adaptation requires matured truth; all statistics here stop strictly before the forecast origin. Frequency correction not reproduced.'}],
       'previous_experiments':'fusion_accuracy_next dynamic/lowrank tree experts already use prefix residual statistics. fusion_margin_next static load/horizon gates; accuracy_shape_next trajectory smoothing and latestjoint. This experiment learns small state-dependent mixtures on latestjoint, not new base models.'}
    write(ROOT/'protocol.json',protocol);write(ROOT/'inputs_development.json',{str(o):manifest(o) for o in DEV})
    write(ROOT/'environment.json',{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':__import__('scipy').__version__,'threads':4,'gpu':False})
    print('Registered48: current=all_g5_weakest; bound DEV only.',flush=True)

def verify():
    assert_registered();data=Data();checks=[]
    for o in DEV:
        prefix=data.values[:o].copy();modified=data.values.copy();modified[o:]=1e12
        for regime in REGIMES:
            base,d,names,mix,features,gate=design(o,'diverse',regime,history=prefix)
            _,changed,_,_,other,_=design(o,'diverse',regime,history=modified[:o])
            assert np.array_equal(d,changed) and np.isfinite(d).all() and np.max(abs(gate.sum(-1)-1))<1e-12
            # Exact step289 uses only the same prefix and an already-generated expert forecast.
            assert all(np.array_equal(features[k],other[k]) for k in features)
            checks.append({'origin':o,'regime':regime,'prefix_exact':True,'feature_shape':list(d.shape),'step289_prefix_only':True,
                           'feature_quantiles':np.quantile(features[regime],[0,.1,.5,.9,1]).tolist()})
    write(ROOT/'runs/verification_development.json',checks)
    print('DEV prefix and step289 checks passed.',flush=True)

def fit(family,regime,objective,penalty):
    start=time.perf_counter();data=Data();fs=[design(o,family,regime) for o in DEV]
    base=np.stack([x[0] for x in fs]);d=np.stack([x[1] for x in fs]);n=d.shape[-1];mix=fs[0][3]
    y=np.stack([data.values[o:o+289] for o in DEV]);ref=np.array([[metrics(y[i],base[i])[k] for k in METRICS] for i in range(3)])
    scores=b.Scores(y,base,d,ref);regw=np.r_[np.full(mix,1/max(mix,1)),np.full(8,25/8)]
    def fun(z):
        x=z[:n];r,g=scores(x);p=penalty*np.sum(regw*x*x);pg=2*penalty*regw*x
        return (r.mean()+p,g.mean((0,1))+pg) if objective=='mean' else (-z[-1]+.01*r.mean()+p,np.r_[.01*g.mean((0,1))+pg,-1.])
    def con(z):
        x=z[:n];r,g=scores(x);v=[1-MARGIN-r.mean(0),(1.02-r).ravel()]
        if mix:v.append(.35-x[:mix].reshape(-1,3).sum(0))
        if objective=='minimum_gain':v.append(1-z[-1]-r.mean(0))
        return np.concatenate(v)
    def jac(z):
        r,g=scores(z[:n]);v=[-g.mean(0),-g.reshape(15,n)]
        if mix:v.append(np.c_[-np.tile(np.eye(3),(1,len(FAMILIES[family]))),np.zeros((3,8))])
        j=np.concatenate(v)
        return np.r_[np.c_[j,np.zeros(len(j))],np.c_[-g.mean(0),-np.ones(5)]] if objective=='minimum_gain' else j
    z=np.zeros(n);bounds=[(0,.35)]*mix+[(-.015,.015)]*8
    if objective=='minimum_gain':z=np.r_[z,MARGIN];bounds.append((MARGIN,.05))
    opt=minimize(fun,z,jac=True,method='SLSQP',bounds=bounds,constraints=[dict(type='ineq',fun=con,jac=jac)],options={'maxiter':180,'ftol':1e-10})
    x=opt.x[:n];ps={o:base[i]+d[i]@x for i,o in enumerate(DEV)};name=cname(family,regime,objective,penalty)
    out=ROOT/'runs/development'/name;out.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():assert (p>=0).all();np.save(out/f'{o}.npy',p)
    row={'name':name,'family':family,'regime':regime,'objective':objective,'penalty':penalty,'coefficients':x.tolist(),'feature_names':fs[0][2],
         'optimizer_success':bool(opt.success),'message':str(opt.message),'iterations':int(opt.nit),'min_constraint':float(con(opt.x).min()),
         'active_coefficients':int((np.abs(x)>1e-5).sum()),'development':report(ps,DEV),'seconds':time.perf_counter()-start,
         'prediction_sha256':{str(o):sha(out/f'{o}.npy') for o in DEV}}
    write(out/'result.json',row);print(name,'mean',round(row['development']['mean_gain_percent'],6),'min',round(row['development']['minimum_metric_mean_gain_percent'],6),'ok',opt.success,'feasible',row['min_constraint']>=-2e-7,flush=True)
    return row

def search():
    assert_registered();assert not (ROOT/'runs/frozen.json').exists();rows=[]
    for family in FAMILIES:
        for regime in REGIMES:
            for objective in OBJECTIVES:
                for penalty in PENALTIES:
                    path=ROOT/'runs/development'/cname(family,regime,objective,penalty)/'result.json'
                    rows.append(read(path) if path.exists() else fit(family,regime,objective,penalty));write(ROOT/'runs/screen.json',rows)

def freeze():
    assert_registered();assert not (ROOT/'runs/frozen.json').exists();rows=read(ROOT/'runs/screen.json');assert len(rows)==48
    for r in rows:
        c=next(x for x in rows if x['family']=='calibration' and all(x[k]==r[k] for k in ['regime','objective','penalty']))
        r['matched_control']={'name':c['name'],'development_mean_gain_percent':c['development']['mean_gain_percent'],
                              'additional_gain_percentage_points':r['development']['mean_gain_percent']-c['development']['mean_gain_percent']}
    eligible=[r for r in rows if r['optimizer_success'] and r['min_constraint']>=-2e-7 and r['development']['mean_gain_percent']>0 and r['development']['majority_folds'] and r['development']['minimum_metric_mean_gain_percent']>=.00198]
    selected=[]
    for key in ['mean_gain_percent','minimum_metric_mean_gain_percent']:
        for r in sorted(eligible,key=lambda x:(-round(x['development'][key],5),x['active_coefficients'],-round(x['development']['mean_gain_percent'],5))):
            if not any(np.allclose(np.load(ROOT/f'runs/development/{r["name"]}/720.npy'),np.load(ROOT/f'runs/development/{x["name"]}/720.npy'),rtol=1e-8,atol=.01) for x in selected):selected.append(r);break
    write(ROOT/'runs/screen_with_controls.json',rows)
    write(ROOT/'runs/frozen.json',{'selected':selected,'source_sha256':sha(__file__),'protocol_sha256':sha(ROOT/'protocol.json'),
          'inputs_development_sha256':sha(ROOT/'inputs_development.json'),'created_epoch':time.time(),'confirmation_read':False})
    write(ROOT/'runs/handoff_development.json',{'frozen_sha256':sha(ROOT/'runs/frozen.json'),'candidates':[
        {'name':r['name'],'recipe_sha256':hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest(),
         'development_predictions':{str(o):{'path':(ROOT/f'runs/development/{r["name"]}/{o}.npy').relative_to(PROJECT).as_posix(),'sha256':r['prediction_sha256'][str(o)]} for o in DEV}} for r in selected]})
    print('FROZEN',[x['name'] for x in selected],flush=True)

def predict(recipe,o,seed='mean',history=None):
    base,d,names,_,_,_=design(o,recipe['family'],recipe['regime'],seed,history);assert names==recipe['feature_names']
    p=base+d@np.array(recipe['coefficients']);assert np.isfinite(p).all() and (p>=0).all();return p

def export_csv(p,path):
    data=Data();df=pd.DataFrame(p,columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:]);df.to_csv(path,index=False)
    return sha(path)

def confirm():
    assert_registered();target=ROOT/'runs/confirmation.json';assert not target.exists();f=read(ROOT/'runs/frozen.json')
    assert f['source_sha256']==sha(__file__) and f['protocol_sha256']==sha(ROOT/'protocol.json') and f['inputs_development_sha256']==sha(ROOT/'inputs_development.json')
    write(ROOT/'inputs_confirmation.json',{str(o):manifest(o) for o in CONF+[1728]});results=[]
    screen=read(ROOT/'runs/screen_with_controls.json')
    for recipe in f['selected']:
        ps={o:predict(recipe,o) for o in ALL+[1728]};out=ROOT/'runs/final'/recipe['name'];out.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():
            if o in DEV:assert np.array_equal(p,np.load(ROOT/f'runs/development/{recipe["name"]}/{o}.npy'))
            np.save(out/f'{o}.npy',p)
        control=next(r for r in screen if r['name']==recipe['matched_control']['name']);cp={o:predict(control,o) for o in ALL}
        row={'name':recipe['name'],'development':report(ps,DEV),'confirmation':report(ps,CONF),'all_six':report(ps,ALL),
             'matched_control_all_six':report(cp,ALL),'csv_sha256':export_csv(ps[1728],out/'candidate.csv'),'sensitivity':{}}
        stochastic={}
        for seed in SEEDS:
            p={o:predict(recipe,o,str(seed)) for o in ALL+[1728]};stochastic[seed]=p
            sd=ROOT/'runs/sensitivity'/recipe['name']/str(seed);sd.mkdir(parents=True,exist_ok=True)
            for o,a in p.items():np.save(sd/f'{o}.npy',a)
            row['sensitivity'][str(seed)]={'all_six':report(p,ALL),'csv_sha256':export_csv(p[1728],sd/'candidate.csv')}
        mean={o:np.mean([stochastic[seed][o] for seed in SEEDS],axis=0) for o in ALL+[1728]}
        sd=ROOT/'runs/sensitivity'/recipe['name']/'equal_average';sd.mkdir(parents=True,exist_ok=True)
        for o,p in mean.items():np.save(sd/f'{o}.npy',p)
        row['sensitivity']['equal_average']={'all_six':report(mean,ALL),'csv_sha256':export_csv(mean[1728],sd/'candidate.csv')};results.append(row)
    write(target,{'results':results,'frozen_sha256':sha(ROOT/'runs/frozen.json'),'source_sha256':sha(__file__),'created_epoch':time.time()})
    print('Fixed confirmation sealed; no scores printed, no retuning.',flush=True)

def audit():
    assert_registered();data=Data();f=read(ROOT/'runs/frozen.json');checks=[]
    for recipe in f['selected']:
        for o in ALL+[1728]:
            p=predict(recipe,o);expected=np.load(ROOT/f'runs/final/{recipe["name"]}/{o}.npy');assert np.array_equal(p,expected)
            changed=data.values.copy();changed[o:]=1e12;q=predict(recipe,o,history=changed[:o]);assert np.array_equal(q,p)
            checks.append({'name':recipe['name'],'origin':o,'rebuild_max_abs':float(np.max(abs(p-expected))),'prefix_invariance':True,'step289_prefix_only':True})
    write(ROOT/'runs/rebuild_audit.json',{'checks':checks,'source_sha256':sha(__file__),'note':'This audits the regime combination from hash-bound existing expert forecasts, not a new base-network weight reload.'})
    print('Frozen reconstruction and prefix invariance passed.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','verify','search','freeze','confirm','audit']);args=p.parse_args();globals()[args.command]()
