"""Independent pure three-seed arithmetic prediction average and metric audit."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent;P=R.parent;S=P/'lstm_flatness_seeds_20261018'
sys.path.insert(0,str(P/'refinement_20261018'))
from audit_fusion import sha,read,metric
DEV=[720,864,1008];SEEDS=[42,1903,2026]

def check(r,saved):
    assert np.allclose(r,saved['ratios'],rtol=1e-12,atol=0)
    assert abs(100*(1-r.mean())-saved['mean_gain_percent'])<1e-9
    assert abs(r.mean()-saved['mean_ratio'])<1e-12
    assert int((r.mean(0)<1-1e-8).sum())==saved['improved_metrics']
    assert int((r.mean(1)<1-1e-8).sum())==saved['winning_windows']
    assert abs(100*(r.max()-1)-saved['worst_metric_regression_percent'])<1e-9
    assert np.allclose(100*(1-r.mean(0)),list(saved['mean_metric_gain_percent'].values()),rtol=0,atol=1e-9)

def main():
    protocol=read(S/'protocol.json');registration=read(S/'runs/registration.json');frozen=read(S/'runs/frozen.json')
    assert frozen['sources']==registration['sources']
    for name,digest in registration['sources'].items():assert sha(P/name)==digest,name
    for field in ['reused_seed42_sha256','reference_dev_hashes']:
        for name,digest in protocol[field].items():assert sha(P/name)==digest,name
    data=P/'lstm_scratch/data/cell_217_train.csv'
    if not data.exists():data=P/'forecast/data/cell_217_train.csv'
    assert sha(data)==protocol['data_fingerprint']['train_sha256']
    y=pd.read_csv(data).iloc[:,1:].to_numpy(dtype=float)
    rows=read(S/'runs/all_dev_results.json');assert [r['role'] for r in rows]==['candidate','control']
    means={};scores={};members={};checks=[]
    for row in rows:
        role=row['role'];spec=protocol['candidate' if role=='candidate' else 'diagnostic_control'];allpred=[];member_scores={seed:[] for seed in SEEDS}
        for path,digest in row['input_hashes'].items():assert sha(P/path)==digest,path
        for o in DEV:
            arrays=[]
            for seed in SEEDS:
                if seed==42:path=P/'lstm_flatness_20261018/runs/models'/spec['config']['name']/'42'/str(o)/f"{spec['readout']}_0600.npy"
                else:path=S/'runs/models'/role/str(seed)/str(o)/'prediction.npy'
                a=np.load(path,allow_pickle=False);assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all();arrays.append(a)
                member_scores[seed].append(metric(y[o:o+289],a))
            mean=np.stack(arrays).astype(np.float64).mean(0);path=S/'runs/development_mean'/role/f'{o}.npy';assert np.array_equal(mean,np.load(path,allow_pickle=False))
            assert sha(path)==frozen['mean_prediction_hashes'][path.relative_to(S).as_posix()];allpred.append(mean)
            checks.append(dict(role=role,origin=o,three_seed_mean_exact=True))
        means[role]=allpred;scores[role]=np.stack([metric(y[o:o+289],p) for o,p in zip(DEV,allpred)])
        members[role]={seed:np.stack(v) for seed,v in member_scores.items()}
    refs={key:np.stack([metric(y[o:o+289],np.load(P/path/f'{o}.npy',allow_pickle=False)) for o in DEV]) for key,path in protocol['references'].items()}
    for row in rows:
        role=row['role'];references={**refs,'matched_three_seed_control':scores['control'],'same_recipe_seed42':members[role][42]}
        for key,ref in references.items():check(scores[role]/ref,row['comparisons'][key])
        for seed in SEEDS:
            for key,ref in refs.items():check(members[role][seed]/ref,row['per_seed_diagnostics'][str(seed)][key])
    ratio=scores['candidate']/refs['bestpure']
    eligible=bool(ratio.mean()<1-1e-8 and (ratio.mean(0)<1-1e-8).sum()>=4 and (ratio.mean(1)<1-1e-8).sum()>=2 and ratio.max()<=1.02+1e-8)
    assert frozen['candidates']==([rows[0]] if eligible else []) and frozen['control_excluded']
    report=dict(passed=True,source_sha256=sha(Path(__file__)),protocol_sha256=sha(S/'protocol.json'),frozen_sha256=sha(S/'runs/frozen.json'),checks=checks,
        member_prediction_count=18,ensemble_count=6,all_bound_weight_hashes_verified=True,eligible=eligible,selected=[r['id'] for r in frozen['candidates']],CONF_read=False)
    (R/'seed_average_independent_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PARENT_THREE_SEED_AUDIT_PASS',eligible)

if __name__=='__main__':main()
