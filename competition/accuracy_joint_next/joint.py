"""Pre-registered small joint ensemble; DEV-only fitting until recipes are frozen."""
from pathlib import Path
import sys,time,argparse,os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent;PARENT=ROOT.parent
sys.path.insert(0,str(PARENT/'fusion_mean_next'))
import mean_run as known
b=known.b

def register():
    path=ROOT/'protocol.json';assert not path.exists()
    b.write(path,{'created_unix':time.time(),'source_sha256':b.sha(__file__),
        'upstream':'Take first at most two independently DEV-frozen pure and fusion candidates in their frozen order. No upstream CONF read before joint freeze.',
        'families':['pure','fusion','both'],'groups':[1,3,5],'group_meaning':{'1':'global','3':'known horizon first/middle/last blocks','5':'predicted-load smooth hats'},'penalties':[.001,.01,.1],'maximum_configurations':27,
        'development':b.DEV,'confirmation':b.CONFIRM,'maximum_frozen':2,
        'objective':'Mean five relative errors plus L2 coefficient penalty, no runtime term.',
        'bounds':'Member coefficients [0,.4], sum within each load group <=.7. Five calibration coefficients [-.02,.02]. Member log deltas clipped +/-log(1.5).',
        'constraints':'Each DEV metric mean ratio <=.99995; each DEV fold metric ratio <=1.01 against both current and original strong references.',
        'selection':'Among majority-DEV-improving candidates satisfying constraints, freeze max weakest mean-metric gain and max overall mean gain if different. If none feasible, freeze best overall mean as explicit exploratory failure; never refit using CONF.',
        'references':'Current quantile15 seed42 and original fusion_frontier; original defaults unchanged.',
        'data':b.Data().fingerprint,'repeated_historical_windows':True,
        'reference_sha256':{str(o):{k:b.sha(known.paths(o)[k]) for k in ['current','strong']} for o in b.ALL+[1728]},
        'gpu_training_hours':0})

def bind(path):
    protocol=b.read(ROOT/'protocol.json');assert protocol['source_sha256']==b.sha(__file__)
    assert not (ROOT/'dev_binding.json').exists()
    items=b.read(path)['candidates'];assert set(x['family'] for x in items)=={'pure','fusion'}
    for family in ['pure','fusion']:assert 1<=sum(x['family']==family for x in items)<=2
    for item in items:
        assert item['upstream_frozen_sha256'] and set(item['predictions'])==set(map(str,b.DEV))
        for info in item['predictions'].values():
            p=PARENT/info['path'];assert p.resolve().is_relative_to(PARENT.resolve()) and b.sha(p)==info['sha256']
    b.write(ROOT/'dev_binding.json',{'candidates':items,'protocol_sha256':b.sha(ROOT/'protocol.json'),'source_sha256':b.sha(__file__),'created_unix':time.time()})

def members(family):
    return [x for x in b.read(ROOT/'dev_binding.json')['candidates'] if family=='both' or x['family']==family]

def design(family,groups,origin,binding=None):
    binding=binding or b.read(ROOT/'dev_binding.json')
    chosen=[x for x in binding['candidates'] if family=='both' or x['family']==family]
    p=known.paths(origin)['current'];assert b.sha(p)==b.read(ROOT/'protocol.json')['reference_sha256'][str(origin)]['current']
    base=np.load(p);hats=b.hats(base)
    if groups==5:gate=hats
    elif groups==3:gate=np.broadcast_to(np.eye(3)[np.minimum(np.arange(289)//96,2)][:,None,:],(*base.shape,3))
    else:gate=np.ones((*base.shape,1))
    cols=[];names=[]
    for item in chosen:
        info=item['predictions'][str(origin)];p=PARENT/info['path'];assert b.sha(p)==info['sha256']
        prediction=np.load(p,allow_pickle=False);assert prediction.shape==(289,217) and np.isfinite(prediction).all() and (prediction>=0).all()
        delta=np.expm1(np.log1p(base)+np.clip(np.log1p(prediction)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
        for g in range(groups):cols.append(delta*gate[...,g]);names.append(f'{item["name"]}_g{g}')
    for g in range(5):cols.append(base*hats[...,g]);names.append(f'calibration{g}')
    return base,np.stack(cols,-1),names,len(chosen)*groups

def fit(family,groups,penalty):
    fs=[design(family,groups,o) for o in b.DEV];base=np.stack([f[0] for f in fs]);d=np.stack([f[1] for f in fs]);n=d.shape[-1];mix=fs[0][3]
    y=np.stack([b.Data().values[o:o+289] for o in b.DEV]);refs={k:np.array([[b.metrics(y[i],known.load(o)[k])[m] for m in b.METRICS] for i,o in enumerate(b.DEV)]) for k in ['current','strong']}
    scores=b.Scores(y,base,d,refs['current']);factor=refs['current']/refs['strong']
    sums=np.zeros((groups,n))
    for g in range(groups):sums[g,g:mix:groups]=1
    def fun(x):
        r,j=scores(x);return r.mean()+penalty*np.mean(x*x),j.mean((0,1))+2*penalty*x/n
    def con(x):
        r,j=scores(x);return np.r_[.99995-r.mean(0),(1.01-r).ravel(),(1.01-r*factor).ravel(),.7-sums@x]
    def jac(x):
        r,j=scores(x);return np.concatenate([-j.mean(0),-j.reshape(-1,n),-(j*factor[...,None]).reshape(-1,n),-sums])
    start=time.perf_counter();opt=minimize(fun,np.zeros(n),jac=True,method='SLSQP',bounds=[(0,.4)]*mix+[(-.02,.02)]*5,
        constraints=[{'type':'ineq','fun':con,'jac':jac}],options={'maxiter':180,'ftol':1e-10})
    predictions={o:np.maximum(base[i]+d[i]@opt.x,0) for i,o in enumerate(b.DEV)};name=f'{family}_g{groups}_p{penalty}'
    folder=ROOT/f'runs/development/{name}';folder.mkdir(parents=True,exist_ok=True)
    for o,p in predictions.items():np.save(folder/f'{o}.npy',p)
    r=known.report(predictions,b.DEV);r.update(name=name,family=family,groups=groups,penalty=penalty,coefficients=opt.x.tolist(),feature_names=fs[0][2],
        optimizer_success=bool(opt.success),optimizer_message=str(opt.message),feasible=bool(con(opt.x).min()>=-1e-7),seconds=time.perf_counter()-start,minimum_constraint=float(con(opt.x).min()))
    b.write(folder/'result.json',r);print('JOINT_DEV',name,r['current']['mean_gain_percent'],r['feasible'],flush=True);return r

def search():
    binding=b.read(ROOT/'dev_binding.json');assert binding['source_sha256']==b.sha(__file__) and binding['protocol_sha256']==b.sha(ROOT/'protocol.json')
    assert not (ROOT/'runs/frozen.json').exists();rows=[]
    for family in ['pure','fusion','both']:
        for groups in [1,3,5]:
            for penalty in [.001,.01,.1]:rows.append(fit(family,groups,penalty));b.write(ROOT/'runs/screen.json',rows)
    eligible=[r for r in rows if r['feasible'] and r['eligible_mean_rule']]
    if eligible:
        first=max(eligible,key=lambda r:r['current']['weakest_mean_metric_gain_percent']);second=max(eligible,key=lambda r:r['current']['mean_gain_percent'])
        selected=[first]+([second] if second['name']!=first['name'] else [])
    else:selected=[max(rows,key=lambda r:r['current']['mean_gain_percent'])]
    b.write(ROOT/'runs/frozen.json',{'selected':selected,'source_sha256':b.sha(__file__),'protocol_sha256':b.sha(ROOT/'protocol.json'),
        'dev_binding_sha256':b.sha(ROOT/'dev_binding.json'),'created_unix':time.time(),'all_candidates_failed_dev_constraints':not bool(eligible),'confirmation_access':False})
    print('FROZEN',[x['name'] for x in selected])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['register','bind','search']);parser.add_argument('--manifest',type=Path);a=parser.parse_args()
    if a.mode=='bind':assert a.manifest;bind(a.manifest)
    else:globals()[a.mode]()
