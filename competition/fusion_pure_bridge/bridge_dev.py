"""DEV-only integration of two independently frozen pure LSTM forecasts."""
from pathlib import Path
import argparse, json, sys, time, os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'fusion_mean_next'))
import mean_run as known
b=known.b


def checked_protocol():
    protocol=b.read(ROOT/'protocol.json')
    assert protocol['registration_source_sha256']==b.sha(ROOT/'register_bridge.py')
    return protocol


def bind(manifest):
    """Accept a root-supplied DEV-only manifest; reject any forecast origin outside DEV."""
    checked_protocol();target=ROOT/'dev_binding.json';assert not target.exists()
    packet=b.read(manifest);candidates=packet['candidates'];assert len(candidates)==2
    bound=[]
    for item in candidates:
        predictions=item['development_predictions'];hashes=item['prediction_sha256']
        assert set(predictions)==set(map(str,b.DEV))==set(hashes)
        paths={}
        for origin in b.DEV:
            p=Path(predictions[str(origin)]).resolve();assert b.sha(p)==hashes[str(origin)]
            # Bind metadata and file identity only; no prediction array is loaded here.
            paths[str(origin)]=str(p)
        assert item.get('frozen_identity'), 'Must identify the independently selected pure model.'
        bound.append({'name':item['name'],'frozen_identity':item['frozen_identity'],'development_predictions':paths,'prediction_sha256':hashes})
    b.write(target,{'candidates':bound,'created_unix':time.time(),'protocol_sha256':b.sha(ROOT/'protocol.json'),
        'source_sha256':b.sha(__file__),'input_manifest_sha256':b.sha(manifest),'confirmation_access':False})


def design(candidate,groups,origin):
    assert origin in b.DEV, 'This entry point cannot read or predict CONF.'
    binding=b.read(ROOT/'dev_binding.json');assert binding['source_sha256']==b.sha(__file__)
    p=Path(candidate['development_predictions'][str(origin)]);assert b.sha(p)==candidate['prediction_sha256'][str(origin)]
    pure=np.load(p,allow_pickle=False);assert pure.shape==(289,217) and np.isfinite(pure).all() and (pure>=0).all()
    source=known.paths(origin)['current'];assert b.sha(source)==checked_protocol()['current_and_strong_dev_sha256'][str(origin)]['current']
    base=np.load(source,allow_pickle=False);load=b.hats(base)
    gate=load if groups==5 else np.eye(3)[np.digitize(base,[3e5,1e6])]
    delta=np.expm1(np.log1p(base)+np.clip(np.log1p(pure)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
    cols=[delta*gate[...,k] for k in range(groups)]+[base*load[...,k] for k in range(5)]
    names=[f'pure_load{k}' for k in range(groups)]+[f'calibration_load{k}' for k in range(5)]
    return base,np.stack(cols,-1),names


def fit(candidate,groups,penalty):
    data=b.Data();fs=[design(candidate,groups,o) for o in b.DEV]
    base=np.stack([f[0] for f in fs]);d=np.stack([f[1] for f in fs]);y=np.stack([data.values[o:o+289] for o in b.DEV]);n=d.shape[-1]
    refs={ref:np.array([[b.metrics(y[i],known.load(o)[ref])[k] for k in b.METRICS] for i,o in enumerate(b.DEV)]) for ref in ['current','strong']}
    scores=b.Scores(y,base,d,refs['current']);factor=refs['current']/refs['strong']
    def fun(x):
        r,g=scores(x);return r.mean()+penalty*np.mean(x*x),g.mean((0,1))+2*penalty*x/n
    def con(x):
        r,g=scores(x);return np.r_[.99999-r.mean(0),(1.02-r).ravel(),(1.02-r*factor).ravel()]
    def jac(x):
        r,g=scores(x);return np.concatenate([-g.mean(0),-g.reshape(-1,n),-(g*factor[...,None]).reshape(-1,n)])
    start=time.perf_counter();opt=minimize(fun,np.zeros(n),jac=True,method='SLSQP',bounds=[(0,.3)]*groups+[(-.04,.04)]*5,
        constraints=[{'type':'ineq','fun':con,'jac':jac}],options={'maxiter':160,'ftol':1e-10})
    predictions={o:np.maximum(base[i]+d[i]@opt.x,0) for i,o in enumerate(b.DEV)}
    name=f'{candidate["name"]}_g{groups}_p{penalty}';out=ROOT/f'runs/development/{name}';out.mkdir(parents=True,exist_ok=True)
    for o,p in predictions.items():np.save(out/f'{o}.npy',p)
    result=known.report(predictions,b.DEV);result.update(name=name,pure_candidate=candidate['name'],frozen_identity=candidate['frozen_identity'],
        groups=groups,penalty=penalty,coefficients=opt.x.tolist(),feature_names=fs[0][2],parameters=n,optimizer_success=bool(opt.success),
        optimizer_message=str(opt.message),iterations=int(opt.nit),seconds=time.perf_counter()-start)
    b.write(out/'result.json',result)
    print('DEV',name,'current gain%',result['current']['mean_gain_percent'],'five mean',result['preferred_five_mean'],flush=True)
    return result


def search():
    binding=b.read(ROOT/'dev_binding.json');assert binding['source_sha256']==b.sha(__file__)
    assert binding['protocol_sha256']==b.sha(ROOT/'protocol.json') and not (ROOT/'runs/frozen.json').exists()
    rows=[]
    for candidate in binding['candidates']:
        for groups in [3,5]:
            for penalty in [.01,.1]:
                target=ROOT/f'runs/development/{candidate["name"]}_g{groups}_p{penalty}/result.json'
                rows.append(b.read(target) if target.exists() else fit(candidate,groups,penalty));b.write(ROOT/'runs/screen.json',rows)


def freeze():
    out=ROOT/'runs/frozen.json';assert not out.exists();rows=b.read(ROOT/'runs/screen.json');assert len(rows)==8
    selected=[]
    for candidate in b.read(ROOT/'dev_binding.json')['candidates']:
        choices=[r for r in rows if r['pure_candidate']==candidate['name'] and r['eligible_mean_rule']]
        if not choices:continue
        preferred=[r for r in choices if r['preferred_five_mean']];pool=preferred or choices
        pool.sort(key=lambda r:(-round(r['current']['mean_gain_percent'],6),r['parameters'],-r['penalty']))
        row=pool[0];p=np.load(ROOT/f'runs/development/{row["name"]}/720.npy')
        if not any(np.allclose(p,np.load(ROOT/f'runs/development/{r["name"]}/720.npy'),rtol=1e-10,atol=1e-6) for r in selected):selected.append(row)
    b.write(out,{'selected':selected,'created_unix':time.time(),'source_sha256':b.sha(__file__),'protocol_sha256':b.sha(ROOT/'protocol.json'),
        'dev_binding_sha256':b.sha(ROOT/'dev_binding.json'),'confirmation_access':False,
        'next_step':'Wait for explicit root authorization before loading any pure-model confirmation forecasts. If selected empty, stop with failure records.'})
    print('FROZEN',[r['name'] for r in selected],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['bind','search','freeze']);parser.add_argument('--manifest',type=Path)
    args=parser.parse_args()
    if args.command=='bind':assert args.manifest;bind(args.manifest)
    else:globals()[args.command]()
