"""Registered CPU residual experts: visible-history dynamics and low-rank features."""
from pathlib import Path
import os, sys, json, time, argparse, importlib.util
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
import lightgbm as lgb
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parent
HOME=ROOT.parent
sys.path.insert(0,str(HOME/'fusion_mean_next'))
import mean_run as mean
b=mean.b
sys.path.insert(0,str(HOME/'fusion_next'))
spec=importlib.util.spec_from_file_location('accuracy_old_trees',HOME/'fusion_next/trees.py')
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
from common import raw, cache
from cpu_models import absolute_weights

ORIGINS=[288,576,720,864,1008,1152,1439,1728]
FAMILIES=['control','dynamic','lowrank']
OBJECTIVES=['log_q35','scale_l1','scale_five']
CAPACITY={'medium':{'num_leaves':15,'min_data_in_leaf':1200,'lambda_l2':200.},
          'large':{'num_leaves':63,'min_data_in_leaf':400,'lambda_l2':400.}}
STEPS=[120,400]

def configs():
    return [dict(family=f,objective=o,capacity=c,step=s,name=f'{f}_{o}_{c}_n{s}')
            for f in FAMILIES for o in OBJECTIVES for c in CAPACITY for s in STEPS]

def source_hashes():
    paths=[Path(__file__),HOME/'fusion_next/trees.py',HOME/'fusion_frontier/cpu_models.py',
           HOME/'fusion_frontier/common.py',HOME/'fusion_balanced/balanced.py',HOME/'fusion_mean_next/mean_run.py']
    return {str(p.relative_to(HOME)):b.sha(p) for p in paths}

def register():
    assert not (ROOT/'protocol.json').exists()
    b.write(ROOT/'protocol.json',{
        'created_unix':time.time(),'development_origins':b.DEV,'confirmation_origins':b.CONFIRM,
        'current_reference':mean.CURRENT,'strong_reference':'fusion_frontier/final_models',
        'configs':configs(),'maximum_configurations':36,'maximum_frozen_candidates':2,
        'features':{'control':'Previously tested 35 prefix features, retained as matched capacity/sampling control.',
                    'dynamic':'Control + latest matured errors at 12/36/144/288 samples, cell/network bias/spread, fixed 36/144-step exponential decay, visible same-clock residual mean with circular 13-step smoothing, availability count.',
                    'lowrank':'Dynamic + prefix-fitted covariance projectors at ranks 2 and 8; project raw forecast standardized levels and matured errors. Reconstructed per-cell quantities, never unstable PCA component coordinates.'},
        'training_bank':'All existing raw forecast origins strictly before cutoff; include each visible forecast-label pair (including overlapping horizons), inverse multiplicity weight per absolute target time. Each row feature rebuilt using history strictly before its own forecast origin. No new external weights/data.',
        'target':'log_q35: log residual q=.35; scale_l1/scale_five: residual divided by sqrt((raw+1)*(historical per-cell geometric mean+1)). Five loss smooth absolute+relative metrics and RMSE, based solely on training targets.',
        'fit':{'rounds':400,'learning_rate':.02,'max_bin':127,'feature_fraction':.9,'bagging_fraction':.9,'bagging_freq':1,'threads':4,'seed':42,'deterministic':True},
        'meta':'One fixed 10-parameter gate per expert: 5 smooth predicted-load branch weights [0,.6] plus 5 calibration [-.03,.03]. Clip expert/base ratio to [2/3,1.5], penalty .01. Fit mean of five current-relative metrics on DEV, require each metric mean <= .99999 and each fold/metric <=1.02 vs current and strong.',
        'selection':'Freeze 2: largest weakest mean-metric gain among eligible five-mean models, then largest overall gain with different feature/objective family. Fallback to eligible four-mean, then eligible overall, then failed DEV diagnostics explicitly marked. Never tune against CONF.',
        'seed_audit':'Only frozen experts independently train seeds 1903 and 2026 on all seven origins using fixed settings/gates; current anchor fixed seed42. Equal prediction average diagnostic, not a new DEV-selected model.',
        'historical_windows_repeatedly_exposed':True,'independent_holdout':False,'gpu_required':False,
        'source_sha256':source_hashes(),'data_fingerprint':b.Data().fingerprint,
        'reference_manifest_sha256':b.sha(HOME/'lstm_scratch/runs/main/reference/manifest.json'),
        'old_frozen_sha256':b.sha(HOME/'fusion_balanced/followup_diverse/runs/frozen.json'),
        'sources':[{'url':'https://arxiv.org/abs/2301.06650','use':'Traffic errors may have temporal/cross-series structure; our separate feature adapter is not a reproduction of joint dynamic-regression likelihood.'},
                   {'url':'https://stanford.edu/~boyd/papers/low_rank_forecasting.html','use':'Low-dimensional common latent structure motivates prefix-only reconstructed features; not claiming its convex forecaster implementation.'},
                   {'url':'https://github.com/cvxgrp/low_rank_forecasting_code','use':'Official low-rank forecasting code reviewed as methodological reference; no pretrained weights.'},
                   {'url':'https://lightgbm.readthedocs.io/en/latest/Parameters.html','use':'Official loss, sample-weight, regularization and deterministic CPU settings.'}]})
    b.write(ROOT/'environment.json',{'python':sys.version,'numpy':np.__version__,'lightgbm':lgb.__version__,'scipy':__import__('scipy').__version__})

def verify_registration():
    reg=b.read(ROOT/'protocol.json')
    assert reg['source_sha256']==source_hashes(),'Source changed after registration'
    assert reg['data_fingerprint']==b.Data().fingerprint

def matured_errors(history,origin):
    assert len(history)==origin
    pairs={}
    for past in ORIGINS:
        if past>=origin:break
        for h in range(min(289,origin-past)):pairs[past+h]=(past,h)
    times=np.array(sorted(pairs),dtype=int)
    if len(times)==0:return times,np.zeros((0,217))
    preds={p:raw(p) for p in {v[0] for v in pairs.values()}}
    p=np.stack([preds[pairs[t][0]][pairs[t][1]] for t in times])
    assert times.max()<origin
    return times,np.clip(np.log1p(history[times])-np.log1p(p),-3,3)

def _project(train,values,rank):
    center=train.mean(0);z=train-center
    cov=z.T@z/max(len(z),1)
    _,v=np.linalg.eigh(cov)
    basis=v[:,-min(rank,v.shape[1]):]
    return (values-center)@basis@basis.T+center

def features(history,origin,family):
    assert len(history)==origin and family in FAMILIES
    history=np.ascontiguousarray(history,dtype=np.float64)
    x=old.extra(history,origin)
    if family=='control':return x
    now=raw(origin);shape=now.shape;lp=np.log1p(now);log=np.log1p(history)
    broadcast=lambda a:np.broadcast_to(a,shape)
    cols=[x];times,err=matured_errors(history,origin)
    h=np.arange(1,290)[:,None]
    def add(a):cols.append(broadcast(a)[...,None])
    for count in [12,36,144,288]:
        e=err[-count:]
        bias=e.mean(0) if len(e) else np.zeros(217)
        spread=e.std(0) if len(e) else np.zeros(217)
        add(bias);add(spread);add(float(bias.mean()));add(float(np.sqrt(np.mean(spread**2))))
        add(bias*np.exp(-h/36));add(bias*np.exp(-h/144))
    phase=np.zeros((288,217));counts=np.zeros(288)
    for t,e in zip(times,err):phase[t%288]+=e;counts[t%288]+=1
    phase/=np.maximum(counts[:,None],1)
    # Circular smoothing only over error observations before this origin.
    phase=uniform_filter1d(phase,size=13,axis=0,mode='wrap')
    future_phase=phase[(origin+np.arange(289))%288]
    add(future_phase);add(future_phase.mean(1)[:,None]);add(min(len(err)/288,4))
    # Prefix network load and dispersion, and forecast network context.
    mu=log.mean(0);sd=np.maximum(log.std(0),.15)
    z=(log-mu)/sd;fz=(lp-mu)/sd
    add(fz.mean(1)[:,None]);add(fz.std(1)[:,None]);add(np.mean(z[-36:]));add(np.std(z[-36:]))
    if family=='lowrank':
        for rank in [2,8]:
            reconstructed=_project(z[-min(len(z),864):],fz,rank)
            add(reconstructed);add(fz-reconstructed)
            recent=err[-min(len(err),864):]
            if len(recent)>=24:
                projected_phase=_project(recent,future_phase,rank)
                last=_project(recent,err[-12:].mean(0)[None,:],rank)
            else:projected_phase=np.zeros(shape);last=np.zeros((1,217))
            add(projected_phase);add(last*np.exp(-h/72))
    result=np.concatenate(cols,axis=-1).astype(np.float32)
    assert result.shape[:2]==(289,217) and np.isfinite(result).all()
    return result

def bank(history,origin,family):
    assert len(history)==origin
    history=np.ascontiguousarray(history,dtype=np.float64)
    xs=[];ys=[];ps=[];ss=[];times=[];source=[]
    for past in ORIGINS:
        if past>=origin:break
        n=min(289,origin-past);p=raw(past)[:n]
        x=features(history[:past],past,family)[:n]
        scale=np.sqrt((p+1)*np.exp(np.log1p(history[:past]).mean(0)))
        ts=np.arange(past,past+n)
        xs.append(x);ys.append(history[ts]);ps.append(p);ss.append(scale);times.extend(ts);source.extend([past]*n)
    times=np.array(times);assert times.max()<origin
    count=np.bincount(times,minlength=origin)
    sample=np.broadcast_to((1/count[times])[:,None],(len(times),217)).copy()
    return {'x':np.concatenate(xs),'y':np.concatenate(ys),'p':np.concatenate(ps),'scale':np.concatenate(ss),
            'weight':sample,'times':times,'feature_origins':np.array(source)}

def expert_dir(config,origin,seed):
    stem=f"{config['family']}_{config['objective']}_{config['capacity']}"
    return ROOT/f'runs/experts/{stem}/seed{seed}/{origin}'

def expert_path(config,origin,seed=42):
    return expert_dir(config,origin,seed)/f"prediction{config['step']:04d}.npy"

def decode(d,now,history,objective):
    history=np.ascontiguousarray(history,dtype=np.float64)
    if objective=='log_q35':return np.maximum(np.expm1(np.log1p(now)+np.clip(d,-1,1)),0)
    scale=np.sqrt((now+1)*np.exp(np.log1p(history).mean(0)))
    delta=np.clip(d*scale,-.6*(now+1),now+1)
    return np.maximum(now+delta,0)

def train(config,origin,seed=42):
    verify_registration();out=expert_dir(config,origin,seed)
    if (out/'complete.json').exists():return
    start=time.perf_counter();data=b.Data();history=data.values[:origin].copy();family=config['family'];obj=config['objective']
    z=bank(history,origin,family);future=features(history,origin,family);now=raw(origin)
    x=z['x'].reshape(-1,z['x'].shape[-1]);y=z['y'].ravel();p=z['p'].ravel();scale=z['scale'].ravel();sw=z['weight'].ravel()
    w,r2=absolute_weights(y,p)
    if obj=='log_q35':target=np.clip(np.log1p(y)-np.log1p(p),-3,3);weight=np.clip(w*(p+1),.05,50)*sw
    else:target=np.clip((y-p)/scale,-6,6);weight=np.clip(w*scale,.05,50)*sw
    def five(pred,dataset):
        estimate=p+pred*scale;e=estimate-y;eps=.025*y+1000;norm=np.sqrt(e*e+eps*eps)
        rr=max(float(np.sqrt(np.sum(sw*e*e)/sw.sum())),1)*np.sqrt(r2)
        grad=sw*(w*e/norm+e/rr)*scale
        hess=sw*(w*eps*eps/norm**3+1/rr)*scale*scale
        return grad,np.maximum(hess,1e-4)
    params=dict(objective=five if obj=='scale_five' else ('quantile' if obj=='log_q35' else 'regression_l1'),
                alpha=.35,learning_rate=.02,max_bin=127,feature_fraction=.9,bagging_fraction=.9,bagging_freq=1,
                num_threads=4,seed=seed,feature_fraction_seed=seed,bagging_seed=seed,data_random_seed=seed,
                deterministic=True,force_col_wise=True,verbosity=-1,**CAPACITY[config['capacity']])
    model=lgb.train(params,lgb.Dataset(x,label=target,weight=None if obj=='scale_five' else weight,categorical_feature=[12]),num_boost_round=400)
    out.mkdir(parents=True,exist_ok=True);(out/'model.txt').write_text(model.model_to_string(),encoding='utf8')
    for step in STEPS:
        d=model.predict(future.reshape(-1,future.shape[-1]),num_iteration=step).reshape(289,217)
        np.save(out/f'prediction{step:04d}.npy',decode(d,now,history,obj))
    b.write(out/'complete.json',{'origin':origin,'seed':seed,'family':family,'objective':obj,'capacity':config['capacity'],
        'feature_count':int(x.shape[1]),'training_examples':len(y),'label_min':int(z['times'].min()),'label_max':int(z['times'].max()),
        'feature_origins':sorted(set(z['feature_origins'].tolist())),'inverse_overlap_weight':True,
        'seconds':time.perf_counter()-start,'source_sha256':source_hashes(),'data':data.fingerprint,
        'model_sha256':b.sha(out/'model.txt'),'predictions':{str(s):b.sha(out/f'prediction{s:04d}.npy') for s in STEPS}})
    print('TRAIN',config['family'],obj,config['capacity'],origin,seed,'seconds',round(time.perf_counter()-start,1),flush=True)

def design(config,origin,seed=42):
    current=mean.load(origin)['current'];path=expert_path(config,origin,seed)
    meta=b.read(path.parent/'complete.json');assert b.sha(path)==meta['predictions'][str(config['step'])]
    expert=np.load(path,allow_pickle=False);hats=b.hats(current)
    delta=np.expm1(np.log1p(current)+np.clip(np.log1p(expert)-np.log1p(current),-np.log(1.5),np.log(1.5)))-current
    d=np.concatenate([delta[...,None]*hats,current[...,None]*hats],axis=-1)
    return current,d

def fit(config):
    fs=[design(config,o) for o in b.DEV];base=np.stack([f[0] for f in fs]);delta=np.stack([f[1] for f in fs]);n=10
    data=b.Data();y=np.stack([data.values[o:o+289] for o in b.DEV])
    refs={ref:np.array([[b.metrics(y[i],mean.load(o)[ref])[k] for k in b.METRICS] for i,o in enumerate(b.DEV)]) for ref in ['current','strong']}
    factor=refs['current']/refs['strong'];score=b.Scores(y,base,delta,refs['current'])
    def fun(c):
        r,g=score(c);return r.mean()+.01*np.mean(c*c),g.mean((0,1))+.02*c/n
    def con(c):
        r,g=score(c);return np.r_[.99999-r.mean(0),(1.02-r).ravel(),(1.02-r*factor).ravel()]
    def jac(c):
        r,g=score(c);return np.concatenate([-g.mean(0),-g.reshape(-1,n),-(g*factor[...,None]).reshape(-1,n)])
    start=time.perf_counter();opt=minimize(fun,np.zeros(n),jac=True,method='SLSQP',bounds=[(0,.6)]*5+[(-.03,.03)]*5,
        constraints=[{'type':'ineq','fun':con,'jac':jac}],options={'maxiter':160,'ftol':1e-10})
    ps={o:np.maximum(base[i]+delta[i]@opt.x,0) for i,o in enumerate(b.DEV)}
    result=mean.report(ps,b.DEV);result.update(name=config['name'],config=config,coefficients=opt.x.tolist(),
        optimizer_success=bool(opt.success),optimizer_message=str(opt.message),constraint_min=float(con(opt.x).min()),
        seconds=time.perf_counter()-start,expert_source_sha256={str(o):b.sha(expert_path(config,o)) for o in b.DEV})
    folder=ROOT/f"runs/development/{config['name']}";folder.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():np.save(folder/f'{o}.npy',p)
    b.write(folder/'result.json',result)
    print('FIT',config['name'],'gain',round(result['current']['mean_gain_percent'],6),'weak',round(result['current']['weakest_mean_metric_gain_percent'],6),flush=True)
    return result

def search():
    verify_registration();assert not (ROOT/'runs/frozen.json').exists()
    for config in configs():
        for origin in b.DEV:train(config,origin)
    rows=[]
    for config in configs():
        target=ROOT/f"runs/development/{config['name']}/result.json"
        rows.append(b.read(target) if target.exists() else fit(config));b.write(ROOT/'runs/screen.json',rows)

def freeze():
    verify_registration();assert not (ROOT/'runs/frozen.json').exists()
    rows=b.read(ROOT/'runs/screen.json');assert len(rows)==36
    five=[r for r in rows if r['preferred_five_mean']]
    four=[r for r in rows if r['eligible_mean_rule'] and sum(v>0 for v in r['current']['metric_gain_percent'].values())>=4]
    eligible=[r for r in rows if r['eligible_mean_rule']]
    pool=five or four or eligible or rows
    first=sorted(pool,key=lambda r:(-r['current']['weakest_mean_metric_gain_percent'],-r['current']['mean_gain_percent']))[0]
    remaining=[r for r in pool if (r['config']['family'],r['config']['objective'])!=(first['config']['family'],first['config']['objective'])]
    if not remaining:remaining=[r for r in pool if r['name']!=first['name']]
    selected=[first]+(sorted(remaining,key=lambda r:-r['current']['mean_gain_percent'])[:1])
    b.write(ROOT/'runs/frozen.json',{'created_unix':time.time(),'source_sha256':source_hashes(),'protocol_sha256':b.sha(ROOT/'protocol.json'),
        'selection_pool':'five' if five else 'four' if four else 'mean_only' if eligible else 'failed_diagnostics',
        'selected':selected,'development_predictions':{r['name']:{str(o):{'path':f"runs/development/{r['name']}/{o}.npy",'sha256':b.sha(ROOT/f"runs/development/{r['name']}/{o}.npy")} for o in b.DEV} for r in selected}})
    print('FROZEN',[r['name'] for r in selected],flush=True)

def predict(recipe,origin,seed=42):
    base,d=design(recipe['config'],origin,seed)
    return np.maximum(base+d@np.asarray(recipe['coefficients']),0)

def confirm():
    verify_registration();out=ROOT/'runs/confirmation.json';assert not out.exists()
    frozen=b.read(ROOT/'runs/frozen.json');assert frozen['source_sha256']==source_hashes()
    rows=[]
    for recipe in frozen['selected']:
        for o in b.CONFIRM+[1728]:train(recipe['config'],o)
        ps={o:predict(recipe,o) for o in b.CONFIRM+[1728]}
        folder=ROOT/f"runs/confirmation/{recipe['name']}";folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(folder/f'{o}.npy',p)
        row={'name':recipe['name'],'confirmation':mean.report(ps,b.CONFIRM)}
        ps.update({o:np.load(ROOT/f"runs/development/{recipe['name']}/{o}.npy") for o in b.DEV})
        row['all_six']=mean.report(ps,b.ALL);rows.append(row)
    b.write(out,{'created_unix':time.time(),'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'candidates':rows})
    print('CONFIRM saved; no candidate adjustment.',flush=True)

def verify_features():
    data=b.Data();checks=[]
    for o in [576,720,1008]:
        altered=data.values.copy();altered[o:]*=7
        for family in FAMILIES:
            a=features(data.values[:o],o,family);c=features(altered[:o],o,family)
            assert np.array_equal(a,c)
            z=bank(data.values[:o],o,family);zz=bank(altered[:o],o,family)
            for key in z:assert np.array_equal(z[key],zz[key]),key
            assert max(z['times'])<o and np.all(z['feature_origins']<=z['times'])
            assert np.array_equal(a[288],c[288])
            checks.append({'origin':o,'family':family,'feature_count':a.shape[-1],'prefix_exact':True,'step289_exact':True,'max_training_label':int(z['times'].max())})
    b.write(ROOT/'runs/correctness.json',{'checks':checks,'source_sha256':source_hashes()})
    print('FEATURE CHECKS',len(checks),'passed',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','verify','search','freeze','confirm']);args=parser.parse_args()
    {'register':register,'verify':verify_features,'search':search,'freeze':freeze,'confirm':confirm}[args.command]()
