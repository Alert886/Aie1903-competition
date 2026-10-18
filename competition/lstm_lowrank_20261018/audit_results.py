"""Independent NumPy DEV metrics, seed means, control identities and freeze audit."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
DEV=[720,864,1008];SEEDS=[42,1903,2026];KEYS=['MAE','RMSE','MAPE','M3','M6'];EPS=1e-8
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metric(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    assert y.shape==p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all() and (y>0).all()
    e=np.abs(y-p);m3=y>=300000;m6=y>=1000000
    return np.array([e.mean(),np.sqrt((e**2).mean()),100*(e/y).mean(),100*(e[m3]/y[m3]).mean(),100*(e[m6]/y[m6]).mean()])
def check(x,v):
    np.testing.assert_allclose(x,v['ratios'],rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(x.mean(),v['mean_ratio'],rtol=1e-12,atol=1e-14)
    assert abs(100*(1-x.mean())-v['mean_gain_percent'])<1e-9
    np.testing.assert_allclose(100*(1-x.mean(0)),[v['mean_metric_gain_percent'][k] for k in KEYS],atol=1e-9)
    assert v['improved_metrics']==int((x.mean(0)<1-EPS).sum())
    assert v['winning_windows']==int((x.mean(1)<1-EPS).sum())
    assert abs(100*(x.max()-1)-v['worst_metric_regression_percent'])<1e-9
def main():
    p=read(ROOT/'protocol.json');reg=read(ROOT/'runs/registration.json');freeze=read(ROOT/'runs/frozen.json');rows=read(ROOT/'runs/all_dev_results.json')
    assert p['development']==DEV and p['seeds']==SEEDS and len(rows)==10
    assert freeze['sources']==reg['sources'] and freeze['development_only'] and freeze['diagnostic_controls_excluded']
    for mapping in [reg['sources'],p['reference_dev_hashes']]:
        for name,h in mapping.items():assert sha(PROJECT/name)==h,name
    source=PROJECT/'lstm_scratch/data/cell_217_train.csv'
    assert sha(source)==p['data_fingerprint']['train_sha256']
    frame=pd.read_csv(source);assert frame.columns[1:].tolist()==p['data_fingerprint']['columns']
    y=frame.iloc[:,1:].to_numpy(dtype=np.float64);scores={};seed_scores={};metas={};weights=set();preds=set();mean_count=0
    for row in rows:
        cfg=row['config'];step=row['steps'];key=(cfg['name'],step)
        assert row['diagnostic_only']==(cfg['regularizer_kind']!='orthogonal')
        assert cfg==next(c for c in p['configs'] if c['name']==cfg['name'])
        for name,h in row['input_hashes'].items():assert sha(ROOT/name)==h,name
        scores[key]=[];seed_scores[key]={s:[] for s in SEEDS}
        for origin in DEV:
            members=[]
            for seed in SEEDS:
                d=ROOT/f'runs/models/{cfg["name"]}/{seed}/{origin}';path=d/f'step{step:04}.npy';weight=d/f'step{step:04}.pt'
                weights.add(str(weight));preds.add(str(path));meta=read(d/'complete.json');metas[(cfg['name'],seed,origin)]=meta
                assert meta['identity']['config']=={**cfg,'seed':seed} and meta['identity']['sources']==reg['sources']
                cache=ROOT/meta['identity']['feature_cache'];assert sha(cache)==meta['identity']['feature_cache_sha256']
                for f in [path,weight,d/'complete.json']:assert str(f.relative_to(ROOT)).replace('\\','/') in row['input_hashes']
                value=np.load(path,allow_pickle=False);members.append(value);seed_scores[key][seed].append(metric(y[origin:origin+289],value))
            mean=np.stack(members).astype(np.float64).mean(0);path=ROOT/f'runs/development_mean/{row["id"]}/{origin}.npy'
            np.testing.assert_array_equal(mean,np.load(path,allow_pickle=False));assert sha(path)==freeze['mean_prediction_hashes'][str(path.relative_to(ROOT)).replace('\\','/')]
            scores[key].append(metric(y[origin:origin+289],mean));mean_count+=1
        scores[key]=np.stack(scores[key]);seed_scores[key]={s:np.stack(v) for s,v in seed_scores[key].items()}
    for (name,seed,origin),meta in metas.items():
        for k in ['initial_state_sha256','sampler_sha256','feature_cache_sha256']:assert meta['identity'][k]==metas[('none',seed,origin)]['identity'][k]
    refs={k:np.stack([metric(y[o:o+289],np.load(PROJECT/path/f'{o}.npy',allow_pickle=False)) for o in DEV]) for k,path in p['references'].items()}
    n=0
    for row in rows:
        cfg=row['config'];step=row['steps'];key=(cfg['name'],step);iso='none' if cfg['strength']==0 else 'isotropic_'+str(cfg['strength']).replace('.','p')
        rr={**refs,'matched_no_regularizer':scores[('none',step)],'matched_isotropic':scores[(iso,step)],'same_recipe_seed42':seed_scores[key][42]}
        for name,ref in rr.items():check(scores[key]/ref,row['comparisons'][name]);n+=1
        for seed,values in seed_scores[key].items():
            for name,ref in refs.items():check(values/ref,row['per_seed_pure_references'][str(seed)][name]);n+=1
    def eligible(row):
        x=scores[(row['config']['name'],row['steps'])]/refs['bestpure']
        return not row['diagnostic_only'] and x.mean()<1-EPS and (x.mean(0)<1-EPS).sum()>=4 and (x.mean(1)<1-EPS).sum()>=2 and x.max()<=1.02+EPS
    ranking=sorted([r for r in rows if eligible(r)],key=lambda r:(r['comparisons']['bestpure']['improved_metrics']!=5,r['comparisons']['bestpure']['mean_ratio'],r['comparisons']['bestpure']['worst_metric_regression_percent'],r['steps'],r['id']))
    assert freeze['ranking']==[r['id'] for r in ranking] and [r['id'] for r in freeze['candidates']]==[r['id'] for r in ranking[:1]]
    assert len(weights)==len(preds)==90 and mean_count==30
    result={'passed':True,'audit_source_sha256':sha(__file__),'protocol_sha256':sha(ROOT/'protocol.json'),'frozen_sha256':sha(ROOT/'runs/frozen.json'),'comparison_count':n,'weight_hashes_verified':90,'prediction_hashes_verified':90,'mean_arrays_rebuilt':30,'selected':[r['id'] for r in ranking[:1]],'CONF_read':False,'training_modules_imported':False}
    (ROOT/'runs/independent_metrics_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
