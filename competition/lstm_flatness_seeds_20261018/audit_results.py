"""Independent NumPy metrics/mean/freeze audit; no training code or CUDA import."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent;DEV=[720,864,1008];SEEDS=[42,1903,2026]
KEYS=['MAE','RMSE','MAPE','M3','M6']


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metric(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    assert y.shape==p.shape and y.size and np.isfinite(y).all() and np.isfinite(p).all() and (y>0).all() and (p>=0).all()
    err=np.abs(p-y);three=y>=300000.;six=y>=1000000.
    assert three.any() and six.any()
    return np.array([err.mean(),np.sqrt(np.mean(err**2)),100*np.mean(err/y),100*np.mean(err[three]/y[three]),100*np.mean(err[six]/y[six])])


def check_summary(actual,record):
    np.testing.assert_allclose(actual,record['ratios'],rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(actual.mean(),record['mean_ratio'],rtol=1e-12,atol=1e-14)
    assert abs(100*(1-actual.mean())-record['mean_gain_percent'])<1e-9
    np.testing.assert_allclose(100*(1-actual.mean(0)),[record['mean_metric_gain_percent'][k] for k in KEYS],rtol=1e-10,atol=1e-9)
    assert record['improved_metrics']==int((actual.mean(0)<1-1e-8).sum())
    assert record['winning_windows']==int((actual.mean(1)<1-1e-8).sum())
    assert abs(100*(actual.max()-1)-record['worst_metric_regression_percent'])<1e-9


def main():
    protocol=read(ROOT/'protocol.json');registration=read(ROOT/'runs/registration.json');frozen=read(ROOT/'runs/frozen.json')
    assert protocol['candidate_count']==protocol['diagnostic_control_count']==1
    assert protocol['seeds']==SEEDS and protocol['development']==DEV and protocol['tolerance']==1e-8
    assert frozen['sources']==registration['sources'] and frozen['development_only'] and frozen['control_excluded']
    for mapping in [registration['sources'],protocol['reused_seed42_sha256'],protocol['reference_dev_hashes']]:
        for name,h in mapping.items():assert sha(PROJECT/name)==h,name
    data=Path(os.environ['AIE1903_DATA_DIR']) if 'AIE1903_DATA_DIR' in os.environ else PROJECT/'lstm_scratch/data'
    if not (data/'cell_217_train.csv').exists():data=PROJECT/'forecast/data'
    assert sha(data/'cell_217_train.csv')==protocol['data_fingerprint']['train_sha256']
    frame=pd.read_csv(data/'cell_217_train.csv');assert frame.columns[1:].tolist()==protocol['data_fingerprint']['columns']
    y=frame.iloc[:,1:].to_numpy(dtype=np.float64)
    rows=read(ROOT/'runs/all_dev_results.json');assert len(rows)==2 and [r['role'] for r in rows]==['candidate','control']
    all_scores={};single_scores={};metas={};verified_weights=set();verified_predictions=set()
    for row in rows:
        role=row['role'];assert row['diagnostic_only']==(role=='control')
        expected=protocol['candidate' if role=='candidate' else 'diagnostic_control']
        assert row['id']==expected['id']
        for name,h in row['input_hashes'].items():assert sha(PROJECT/name)==h,name
        all_scores[role]=[];single_scores[role]={seed:[] for seed in SEEDS}
        for origin in DEV:
            members=[]
            for seed in SEEDS:
                if seed==42:
                    directory=PROJECT/'lstm_flatness_20261018/runs/models'/expected['config']['name']/'42'/str(origin)
                    weight=directory/f"{expected['readout']}_0600.pt";path=directory/f"{expected['readout']}_0600.npy"
                else:
                    directory=ROOT/'runs/models'/role/str(seed)/str(origin);weight=directory/'model.pt';path=directory/'prediction.npy'
                verified_weights.add(str(weight));verified_predictions.add(str(path))
                for path_to_check in [weight,path,directory/'complete.json']:
                    key=str(path_to_check.relative_to(PROJECT)).replace('\\','/');assert key in row['input_hashes']
                values=np.load(path,allow_pickle=False);assert values.shape==(289,217) and np.isfinite(values).all() and (values>=0).all()
                members.append(values);single_scores[role][seed].append(metric(y[origin:origin+289],values))
                meta=read(directory/'complete.json');metas[(role,seed,origin)]=meta
                config={**expected['config'],'seed':seed};assert meta['identity']['config']==config
                if seed!=42:assert meta['identity']['sources']==registration['sources'] and meta['identity']['steps']==600
            mean=np.stack(members).astype(np.float64).mean(0)
            path=ROOT/f'runs/development_mean/{role}/{origin}.npy'
            np.testing.assert_array_equal(mean,np.load(path,allow_pickle=False))
            assert sha(path)==frozen['mean_prediction_hashes'][str(path.relative_to(ROOT)).replace('\\','/')]
            all_scores[role].append(metric(y[origin:origin+289],mean))
        all_scores[role]=np.stack(all_scores[role]);single_scores[role]={seed:np.stack(values) for seed,values in single_scores[role].items()}
    for seed in SEEDS:
        for origin in DEV:
            for field in ['initial_state_sha256','sampler_sha256']:
                assert metas[('candidate',seed,origin)]['identity'][field]==metas[('control',seed,origin)]['identity'][field]
    refs={key:np.stack([metric(y[o:o+289],np.load(PROJECT/path/f'{o}.npy',allow_pickle=False)) for o in DEV]) for key,path in protocol['references'].items()}
    comparison_count=0
    for row in rows:
        role=row['role'];rr={**refs,'matched_three_seed_control':all_scores['control'],'same_recipe_seed42':single_scores[role][42]}
        for name,ref in rr.items():check_summary(all_scores[role]/ref,row['comparisons'][name]);comparison_count+=1
        for seed,values in single_scores[role].items():
            for name,ref in refs.items():check_summary(values/ref,row['per_seed_diagnostics'][str(seed)][name]);comparison_count+=1
    ratio=all_scores['candidate']/refs['bestpure']
    eligible=bool(ratio.mean()<1-1e-8 and (ratio.mean(0)<1-1e-8).sum()>=4 and (ratio.mean(1)<1-1e-8).sum()>=2 and ratio.max()<=1.02+1e-8)
    ids=[rows[0]['id']] if eligible else []
    assert frozen['ranking']==ids and [r['id'] for r in frozen['candidates']]==ids
    assert len(verified_weights)==len(verified_predictions)==18
    result={'passed':True,'audit_source_sha256':sha(__file__),'protocol_sha256':sha(ROOT/'protocol.json'),
            'frozen_sha256':sha(ROOT/'runs/frozen.json'),'comparison_count':comparison_count,
            'weight_hashes_verified':len(verified_weights),'prediction_hashes_verified':len(verified_predictions),
            'mean_arrays_rebuilt':6,'selected':ids,'CONF_read':False,'training_modules_imported':False}
    (ROOT/'runs/independent_metrics_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
