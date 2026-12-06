"""One registered mean-first follow-up against the upgraded quantile15 benchmark."""
from pathlib import Path
import argparse, json, os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
BALANCED=ROOT.parent/'fusion_balanced';DIVERSE=BALANCED/'followup_diverse'
sys.path.insert(0,str(BALANCED))
import balanced as b
CURRENT='log_quantile40_l15_n150_joint5'
PENALTIES=[0.,.001,.01,.1]
STRUCTURES={
    'linear_cycle_3':(['linear','neural'],3),
    'log_cycle_3':(['log','neural'],3),
    'two_tree_cycle_3':(['linear','log','neural'],3),
    'two_tree_cycle_5':(['linear','log','neural'],5),
    'three_tree_cycle_3':(['quantile','linear','log','neural'],3),
    'three_tree_cycle_5':(['quantile','linear','log','neural'],5),
}


def paths(origin,seed=42):
    if origin in b.DEV:
        folder='development'
        current=DIVERSE/f'runs/{folder}/{CURRENT}/{origin}.npy'
    elif origin in b.CONFIRM:
        current=DIVERSE/f'runs/confirmation/{CURRENT}/{origin}.npy'
    else:current=DIVERSE/f'runs/final_predictions/{CURRENT}.npy'
    if seed!=42:current=DIVERSE/f'runs/quantile15_sensitivity/{seed}/{origin}.npy'
    return {'current':current,'strong':b.FRONT/f'runs/final_models/{origin}/candidate.npy',
        'linear':DIVERSE/f'runs/trees/linear_l1_l7_n150/{origin}/prediction.npy',
        'quantile':DIVERSE/f'runs/trees/log_quantile40_l15_n150/{origin}/prediction.npy',
        'log':b.NEXT/f'runs/selected_tree/{origin}/log_l1_l7_n300.npy',
        'neural':b.NEXT/f'runs/neural/{b.NEURAL}/seed{seed}/{origin}/prediction0600.npy'}


def load(origin,seed=42):
    reg=b.read(ROOT/'protocol.json');result={}
    for name,p in paths(origin,seed).items():
        assert b.sha(p)==reg['input_sha256'][str(seed)][str(origin)][name]
        a=np.load(p,allow_pickle=False);assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all();result[name]=a
    return result


def design(structure,origin,seed=42):
    inp=load(origin,seed);base=inp['current'];members,group_count=STRUCTURES[structure]
    load_hat=b.hats(base);groups=load_hat if group_count==5 else np.eye(3)[np.digitize(base,[3e5,1e6])]
    cols=[];names=[]
    for member in members:
        delta=np.expm1(np.log1p(base)+np.clip(np.log1p(inp[member])-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
        for k in range(group_count):cols.append(delta*groups[...,k]);names.append(f'{member}_load{k}')
    for k in range(5):cols.append(base*load_hat[...,k]);names.append(f'calibration_load{k}')
    return base,np.stack(cols,-1),names,len(members)*group_count


def report(predictions,origins):
    data=b.Data();rows=[]
    for origin in origins:
        y=data.values[origin:origin+289];m=b.metrics(y,predictions[origin]);inp=load(origin)
        row={'origin':origin,'metrics':m}
        for ref in ['current','strong']:
            rm=b.metrics(y,inp[ref]);ratios=np.array([m[k]/rm[k] for k in b.METRICS])
            row[ref]={'metrics':rm,'ratios':ratios.tolist(),'mean_gain_percent':float(100*(1-ratios.mean())),
                      'improved_metrics':int((ratios<1).sum()),'weakest_gain_percent':float(100*(1-ratios.max()))}
        rows.append(row)
    result={'folds':rows}
    for ref in ['current','strong']:
        ratios=np.array([r[ref]['ratios'] for r in rows]);mean=ratios.mean(0);foldmean=ratios.mean(1)
        result[ref]={'mean_gain_percent':float(100*(1-mean.mean())),'metric_gain_percent':dict(zip(b.METRICS,(100*(1-mean)).tolist())),
            'worst_metric_ratio':float(ratios.max()),'weakest_mean_metric_gain_percent':float(100*(1-mean.max())),
            'majority_origins_improve':bool((foldmean<1).sum()>len(rows)/2),'improved_origins':int((foldmean<1).sum()),
            'all_mean_metrics_improve':bool((mean<1).all()),'all_fold_metrics_improve':bool((ratios<1).all()),
            'worst_fold_mean_gain_percent':float(100*(1-foldmean.max()))}
    c=result['current'];s=result['strong']
    result['eligible_mean_rule']=bool(c['mean_gain_percent']>0 and c['majority_origins_improve'] and max(c['worst_metric_ratio'],s['worst_metric_ratio'])<=1.02)
    result['preferred_five_mean']=result['eligible_mean_rule'] and c['all_mean_metrics_improve'] and s['all_mean_metrics_improve']
    return result


def register():
    out=ROOT/'protocol.json';assert not out.exists()
    b.write(out,{'created_unix':time.time(),'development_origins':b.DEV,'confirmation_origins':b.CONFIRM,
        'current_reference':CURRENT,'strong_reference':'fusion_frontier frozen final_models',
        'reason':'User prioritizes majority-origin and overall mean improvement; previous per-origin minimax could sacrifice aggregate improvement.',
        'structures':STRUCTURES,'penalties':PENALTIES,'maximum_configurations':24,'maximum_frozen_candidates':3,
        'objective':'Mean of five current-relative error ratios plus coefficient mean-square regularization.',
        'constraints':'Each of five development mean current-relative errors <= .99999; each fold/metric <= 1.02 relative to BOTH current and strong references. Eligibility additionally requires a strict majority of DEV origins to improve their five-metric mean.',
        'coefficient_bounds':'Branch corrections in [-.15,.25] (small signed adjustments of already combined forecasts); five load calibration coefficients in [-.04,.04]. Every branch delta clipped to +/- log(1.5). No more than four branches, so bounds preserve positive output before numerical clipping.',
        'selection':'1) maximum weakest mean-metric gain among preferred-five eligible models; 2) maximum mean gain with distinct structure; 3) smallest parameter count with >=50% of best eligible mean gain, distinct structure. If none preferred, use mean-rule-eligible models; if no eligible models freeze best three development failures only. No confirmation-driven refit.',
        'seed_audit':'For each frozen recipe, replace the existing cycle seed everywhere, including within current quantile15 base, with 1903 and 2026; fixed weights/trees. Equal prediction average is diagnostic only. Main recipe remains seed42.',
        'historical_windows_repeatedly_exposed':True,'independent_holdout':False,'gpu_hours_planned':0,'training_runs_planned':0,
        'source_sha256':b.sha(__file__),'parent_source_sha256':b.sha(BALANCED/'balanced.py'),'data_fingerprint':b.Data().fingerprint,
        'prior_frozen_sha256':b.sha(DIVERSE/'runs/frozen.json'),
        'input_sha256':{str(seed):{str(o):{k:b.sha(p) for k,p in paths(o,seed).items()} for o in b.ALL+[1728]} for seed in [42,1903,2026]}})
    b.write(ROOT/'environment.json',{'python':sys.version,'numpy':np.__version__,'scipy':__import__('scipy').__version__,'pandas':__import__('pandas').__version__})


def fit(structure,penalty):
    fs=[design(structure,o) for o in b.DEV];base=np.stack([f[0] for f in fs]);d=np.stack([f[1] for f in fs]);n=d.shape[-1]
    data=b.Data();y=np.stack([data.values[o:o+289] for o in b.DEV])
    refs={ref:np.array([[b.metrics(y[i],load(o)[ref])[k] for k in b.METRICS] for i,o in enumerate(b.DEV)]) for ref in ['current','strong']}
    factor=refs['current']/refs['strong'];scores=b.Scores(y,base,d,refs['current'])
    def fun(x):
        r,g=scores(x);return r.mean()+penalty*np.mean(x*x),g.mean((0,1))+2*penalty*x/n
    def con(x):
        r,g=scores(x);return np.r_[.99999-r.mean(0),(1.02-r).ravel(),(1.02-r*factor).ravel()]
    def jac(x):
        r,g=scores(x);return np.concatenate([-g.mean(0),-g.reshape(-1,n),-(g*factor[...,None]).reshape(-1,n)])
    start=time.perf_counter();opt=minimize(fun,np.zeros(n),jac=True,method='SLSQP',bounds=[(-.15,.25)]*fs[0][3]+[(-.04,.04)]*5,
        constraints=[{'type':'ineq','fun':con,'jac':jac}],options={'maxiter':180,'ftol':1e-10})
    predictions={o:np.maximum(base[i]+d[i]@opt.x,0) for i,o in enumerate(b.DEV)}
    name=f'{structure}_p{penalty}';out=ROOT/f'runs/development/{name}';out.mkdir(parents=True,exist_ok=True)
    for o,p in predictions.items():np.save(out/f'{o}.npy',p)
    result=report(predictions,b.DEV);result.update(name=name,structure=structure,penalty=penalty,coefficients=opt.x.tolist(),feature_names=fs[0][2],
        parameters=n,optimizer_success=bool(opt.success),optimizer_message=str(opt.message),iterations=int(opt.nit),seconds=time.perf_counter()-start)
    b.write(out/'result.json',result)
    print('FIT',name,'gain%',round(result['current']['mean_gain_percent'],6),'5mean',result['preferred_five_mean'],
        'weakest%',round(result['current']['weakest_mean_metric_gain_percent'],6),'folds',result['current']['improved_origins'],flush=True)
    return result


def search():
    assert b.read(ROOT/'protocol.json')['source_sha256']==b.sha(__file__);assert not (ROOT/'runs/frozen.json').exists()
    rows=[]
    for structure in STRUCTURES:
        for penalty in PENALTIES:
            target=ROOT/f'runs/development/{structure}_p{penalty}/result.json'
            rows.append(b.read(target) if target.exists() else fit(structure,penalty));b.write(ROOT/'runs/screen.json',rows)


def freeze():
    out=ROOT/'runs/frozen.json';assert not out.exists();rows=b.read(ROOT/'runs/screen.json');assert len(rows)==24
    preferred=[r for r in rows if r['preferred_five_mean']];eligible=[r for r in rows if r['eligible_mean_rule']]
    pool=preferred or eligible or rows;chosen=[]
    def add(candidates,key):
        for r in sorted(candidates,key=key):
            if r['structure'] not in [s['structure'] for s in chosen]:chosen.append(r);break
    add(pool,lambda r:(-r['current']['weakest_mean_metric_gain_percent'],r['parameters'],-r['current']['mean_gain_percent']))
    add(pool,lambda r:(-r['current']['mean_gain_percent'],r['parameters']))
    best=max(r['current']['mean_gain_percent'] for r in pool)
    add([r for r in pool if r['current']['mean_gain_percent']>=.5*best],lambda r:(r['parameters'],-r['current']['weakest_mean_metric_gain_percent'],-r['current']['mean_gain_percent']))
    b.write(out,{'selected':chosen,'created_unix':time.time(),'source_sha256':b.sha(__file__),'protocol_sha256':b.sha(ROOT/'protocol.json')})
    print('FROZEN',[r['name'] for r in chosen],flush=True)


def predict(recipe,origin,seed=42):
    base,d,names,_=design(recipe['structure'],origin,seed);assert names==recipe['feature_names']
    return np.maximum(base+d@np.asarray(recipe['coefficients']),0)


def confirm():
    out=ROOT/'runs/confirmation.json';assert not out.exists();frozen=b.read(ROOT/'runs/frozen.json')
    assert frozen['source_sha256']==b.sha(__file__) and frozen['protocol_sha256']==b.sha(ROOT/'protocol.json')
    rows=[]
    for recipe in frozen['selected']:
        ps={o:predict(recipe,o) for o in b.CONFIRM};folder=ROOT/f'runs/confirmation/{recipe["name"]}';folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(folder/f'{o}.npy',p)
        row={'name':recipe['name'],'confirmation':report(ps,b.CONFIRM)}
        ps.update({o:np.load(ROOT/f'runs/development/{recipe["name"]}/{o}.npy') for o in b.DEV});row['all_six']=report(ps,b.ALL)
        dest=ROOT/f'runs/final_predictions/{recipe["name"]}.npy';dest.parent.mkdir(parents=True,exist_ok=True);np.save(dest,predict(recipe,1728));rows.append(row)
        print('CONFIRM',recipe['name'],'current',row['all_six']['current'],'strong',row['all_six']['strong'],'preferred',row['all_six']['preferred_five_mean'],flush=True)
    b.write(out,{'results':rows,'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'time_unix':time.time()})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','search','freeze','confirm']);args=parser.parse_args();globals()[args.command]()
