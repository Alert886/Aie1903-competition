"""DEV-only combination of independently frozen seed, regime and pure routes."""
from pathlib import Path
import argparse,time,functools
import core as c
import seed_run
import numpy as np
import pandas as pd
from scipy.optimize import minimize
ROOT=c.ROOT;PARENT=c.PARENT

def register():
    assert not (ROOT/'joint_protocol.json').exists()
    c.write(ROOT/'joint_protocol.json',{'created_unix':time.time(),'source_sha256':c.sha(__file__),
        'parent_sha256':c.sha(ROOT/'protocol.json'),'reference':c.BASE,
        'upstream':'First at most2 independently DEV-frozen candidates per pure/fusion/seed. Pure uses fixed recipe equal average of seeds42/1903/2026; no reselecting pure recipes from the three-seed results. Fusion and seed use fixed mean scenario.',
        'families':['all','without_pure','pure'],'groups':[1,5],'objectives':['mean','weakest'],'policies':['pooled','fold_bagged'],'maximum_configurations':24,
        'bounds':'Each expert weight [0,.35]; sum<=.60 per gate; five load calibration coefficients [-.01,.01]; expert logdelta clipped to log1.5.',
        'loss':'Mean five current-relative errors or maximize least mean metric gain; .03 mean squared coefficient penalty.',
        'constraints':'DEV mean gain each metric >=.002%; each fold metric <=1% deterioration. Bagged fits each pair and equally averages coefficients; all subfits must converge and be feasible.',
        'selection':'Freeze at most highest weakest mean metric and highest overall mean among feasible five-mean majority-improving recipes; four fallback only if none. Tie weakest rounded1e-5 percentage points, then overall mean.',
        'confirmation':'New branch confirmation scores unread until joint freeze. All six historical intervals already exposed in previous rounds. This is historical optimization, not a new blind test.',
        'retention':'Across frozen seed/fusion/joint candidates, prefer all5 mean metrics improve, at least4/6 interval means improve, maximum fold-metric deterioration<=2%. Select largest mean gain. Four means only if no five. Pure is separately compared to old best pure; no forced replacement.',
        'diagnostics':'Report unique-time overlap-weighted error and per-cell wins; diagnostics never used to refit coefficients or hand-pick cells.',
        'gpu_hours':0,'automatic_submission':False})

def guard():
    seed_run.guard();p=c.read(ROOT/'joint_protocol.json')
    assert p['source_sha256']==c.sha(__file__) and p['parent_sha256']==c.sha(ROOT/'protocol.json')
    return p

def bind(path):
    guard();assert not (ROOT/'joint_binding.json').exists()
    items=c.read(path)['candidates'];families=set(i['family'] for i in items)
    assert {'pure','fusion'}<=families<={'pure','fusion','seed'}
    for family in families:assert sum(i['family']==family for i in items)<=2
    for i in items:
        assert c.sha(PARENT/i['frozen_path'])==i['frozen_sha256']
        assert set(i['predictions'])==set(map(str,c.DEV))
        for v in i['predictions'].values():assert c.sha(PARENT/v['path'])==v['sha256']
    c.write(ROOT/'joint_binding.json',{'candidates':items,'created_unix':time.time(),
                                      'protocol_sha256':c.sha(ROOT/'joint_protocol.json')})

@functools.lru_cache(maxsize=7)
def members(origin):
    binding=c.read(ROOT/('joint_binding.json' if origin in c.DEV else 'joint_final_binding.json'))
    if origin not in c.DEV:assert (ROOT/'runs/joint_frozen.json').exists()
    result=[]
    for i in binding['candidates']:
        assert c.sha(PARENT/i['frozen_path'])==i['frozen_sha256']
        v=i['predictions'][str(origin)];path=PARENT/v['path'];assert c.sha(path)==v['sha256']
        a=np.load(path,allow_pickle=False)
        assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
        result.append((i['name'],i['family'],a))
    return result

def design(o,family,groups):
    base=c.current(o);hats=c.b.hats(base);gates=hats if groups==5 else np.ones((*base.shape,1))
    cols=[];names=[];count=0
    for name,f,a in members(o):
        if family=='without_pure' and f=='pure' or family=='pure' and f!='pure':continue
        delta=np.expm1(np.log1p(base)+np.clip(np.log1p(a)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
        for g in range(groups):cols.append(delta*gates[...,g]);names.append(f'{name}_g{g}')
        count+=1
    assert count
    for g in range(5):cols.append(base*hats[...,g]);names.append(f'calibration{g}')
    return base,np.stack(cols,-1),names,count*groups

def fit_once(family,groups,objective,origins):
    fs=[design(o,family,groups) for o in origins];base=np.stack([v[0] for v in fs]);d=np.stack([v[1] for v in fs]);n=d.shape[-1];mix=fs[0][3]
    data=c.Data();y=np.stack([data.values[o:o+289] for o in origins]);ref=np.array([[c.metrics(y[i],base[i])[m] for m in c.METRICS] for i in range(len(origins))])
    scores=c.Scores(y,base,d,ref);weak=objective=='weakest';sums=np.zeros((groups,n))
    for g in range(groups):sums[g,g:mix:groups]=1
    def fun(x):
        r,j=scores(x[:n]);penalty=.03*np.mean(x[:n]**2);pg=.06*x[:n]/n
        return (-x[n]+penalty,np.r_[pg,-1.]) if weak else (r.mean()+penalty,j.mean((0,1))+pg)
    def con(x):
        r,j=scores(x[:n]);margin=x[n] if weak else .00002
        return np.r_[1-margin-r.mean(0),(1.01-r).ravel(),.6-sums@x[:n]]
    def jac(x):
        r,j=scores(x[:n]);v=np.concatenate([-j.mean(0),-j.reshape(-1,n),-sums])
        return np.column_stack([v,np.r_[-np.ones(5),np.zeros(v.shape[0]-5)]]) if weak else v
    opt=minimize(fun,np.r_[np.zeros(n),.00002] if weak else np.zeros(n),jac=True,method='SLSQP',
        bounds=[(0,.35)]*mix+[(-.01,.01)]*5+([(.00002,.03)] if weak else []),
        constraints=[dict(type='ineq',fun=con,jac=jac)],options=dict(maxiter=150,ftol=1e-10))
    return {'coefficients':opt.x[:n].tolist(),'feature_names':fs[0][2],'feasible':bool(con(opt.x).min()>=-1e-7),
            'optimizer_success':bool(opt.success),'message':str(opt.message),'origins':origins}

def predict(recipe,o):
    base,d,names,_=design(o,recipe['family'],recipe['groups']);assert names==recipe['feature_names']
    return np.maximum(base+d@np.array(recipe['coefficients']),0)

def fit(family,groups,objective,policy):
    start=time.perf_counter()
    subsets=[[o for o in c.DEV if o!=omit] for omit in c.DEV] if policy=='fold_bagged' else [c.DEV]
    sub=[fit_once(family,groups,objective,origins) for origins in subsets]
    name=f'{family}_g{groups}_{objective}_{policy}';out=ROOT/f'runs/joint_development/{name}';out.mkdir(parents=True,exist_ok=True)
    recipe={'name':name,'family':family,'groups':groups,'objective':objective,'policy':policy,
            'coefficients':np.mean([x['coefficients'] for x in sub],axis=0).tolist(),'feature_names':sub[0]['feature_names'],
            'subfits':sub,'feasible':all(x['feasible'] and x['optimizer_success'] for x in sub)}
    ps={o:predict(recipe,o) for o in c.DEV}
    for o,p in ps.items():np.save(out/f'{o}.npy',p)
    recipe.update(c.report(ps,c.DEV));recipe['seconds']=time.perf_counter()-start;c.write(out/'result.json',recipe)
    print('JOINT_DEV',name,recipe['mean_gain_percent'],recipe['mean_metric_wins'],recipe['feasible'],flush=True);return recipe

def search():
    guard();assert not (ROOT/'runs/joint_frozen.json').exists();rows=[]
    for f in ['all','without_pure','pure']:
        for g in [1,5]:
            for o in ['mean','weakest']:
                for p in ['pooled','fold_bagged']:rows.append(fit(f,g,o,p));c.write(ROOT/'runs/joint_screen.json',rows)
    pool=[r for r in rows if r['feasible'] and r['preferred_five']]
    if not pool:pool=[r for r in rows if r['feasible'] and r['fallback_four']]
    selected=[]
    if pool:
        a=max(pool,key=lambda r:(round(r['weakest_mean_gain_percent'],5),r['mean_gain_percent']));b=max(pool,key=lambda r:r['mean_gain_percent'])
        selected=[a]+([b] if a['name']!=b['name'] else [])
    c.write(ROOT/'runs/joint_frozen.json',{'selected':selected,'created_unix':time.time(),'source_sha256':c.sha(__file__),
        'protocol_sha256':c.sha(ROOT/'joint_protocol.json'),'binding_sha256':c.sha(ROOT/'joint_binding.json'),'new_confirmation_scores_read':False})
    print('JOINT_FROZEN',[r['name'] for r in selected],flush=True)

def confirm(path):
    guard();assert not (ROOT/'runs/joint_confirmation.json').exists()
    frozen=c.read(ROOT/'runs/joint_frozen.json');assert frozen['source_sha256']==c.sha(__file__)
    assert frozen['protocol_sha256']==c.sha(ROOT/'joint_protocol.json') and frozen['binding_sha256']==c.sha(ROOT/'joint_binding.json')
    binding=c.read(path);old=c.read(ROOT/'joint_binding.json')
    assert [(i['name'],i['family'],i['frozen_sha256']) for i in binding['candidates']]==[(i['name'],i['family'],i['frozen_sha256']) for i in old['candidates']]
    for a,b in zip(binding['candidates'],old['candidates']):
        for o in c.DEV:assert a['predictions'][str(o)]['sha256']==b['predictions'][str(o)]['sha256']
        assert set(a['predictions'])==set(map(str,c.ALL+[1728]))
    c.write(ROOT/'joint_final_binding.json',binding);members.cache_clear();results=[];data=c.Data()
    for recipe in frozen['selected']:
        out=ROOT/f"runs/joint_final/{recipe['name']}";out.mkdir(parents=True,exist_ok=True);ps={}
        for o in c.ALL+[1728]:
            ps[o]=predict(recipe,o);np.save(out/f'{o}.npy',ps[o])
            if o in c.DEV:np.testing.assert_array_equal(ps[o],np.load(ROOT/f"runs/joint_development/{recipe['name']}/{o}.npy"))
        df=pd.DataFrame(ps[1728],columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:]);df.to_csv(out/'candidate.csv',index=False)
        result={'name':recipe['name'],'all_six':c.report(ps,c.ALL),'confirmation_only':c.report(ps,c.CONF)}
        results.append(result);print('JOINT_CONFIRM',recipe['name'],result['all_six']['mean_gain_percent'],flush=True)
    c.write(ROOT/'runs/joint_confirmation.json',{'results':results,'frozen_sha256':c.sha(ROOT/'runs/joint_frozen.json')})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','bind','search','confirm']);p.add_argument('--manifest');a=p.parse_args()
    globals()[a.command](a.manifest) if a.command in ['bind','confirm'] else globals()[a.command]()
