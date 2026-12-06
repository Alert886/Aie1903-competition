"""Recompute all flatness metrics and the DEV-only freeze from saved predictions."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;S=P/'lstm_flatness_20261018'
sys.path.insert(0,str(P/'refinement_20261018'))
from audit_fusion import sha,read,metric
DEV=[720,864,1008]

def main():
    p=read(S/'protocol.json');reg=read(S/'runs/registration.json');frozen=read(S/'runs/frozen.json')
    assert p['numerical_ratio_tolerance']==1e-8
    assert frozen['sources']==reg['sources']
    for path,h in reg['sources'].items():assert sha(P/path)==h,path
    for path,h in p['reference_dev_hashes'].items():assert sha(P/path)==h,path
    data=P/'lstm_scratch/data'
    if not (data/'cell_217_train.csv').exists():data=P/'forecast/data'
    assert sha(data/'cell_217_train.csv')==p['data_fingerprint']['train_sha256']
    y=pd.read_csv(data/'cell_217_train.csv').iloc[:,1:].to_numpy(dtype=float)
    rows=read(S/'runs/all_dev_results.json');assert len(rows)==40
    checks=[];eligible=[];seen=set();predictions={}
    for row in rows:
        assert row['id'] not in seen;seen.add(row['id'])
        assert row['steps'] in [100,600] and row['config']['seed']==42
        for path,h in row['input_hashes'].items():assert sha(S/path)==h,path
        scores=[];controls=[];twices=[];raws=[];arrays=[]
        for o in DEV:
            base=S/'runs/models'/row['config']['name']/'42'/str(o)
            a=np.load(base/f"{row['readout']}_{row['steps']:04}.npy",allow_pickle=False)
            assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
            ctl=S/'runs/models'/f"{row['config']['head']}_adamw"/'42'/str(o)
            cm=read(ctl/'complete.json');actual=read(base/'complete.json')
            for key in ['initial_state_sha256','sampler_sha256']:assert cm['identity'][key]==actual['identity'][key]
            arrays.append(a);scores.append(metric(y[o:o+289],a))
            controls.append(metric(y[o:o+289],np.load(ctl/f"raw_{row['steps']:04}.npy",allow_pickle=False)))
            twices.append(metric(y[o:o+289],np.load(S/'runs/models'/f"{row['config']['head']}_adamw2x"/'42'/str(o)/f"raw_{row['steps']:04}.npy",allow_pickle=False)))
            raws.append(metric(y[o:o+289],np.load(base/f"raw_{row['steps']:04}.npy",allow_pickle=False)))
        predictions[row['id']]=np.stack(arrays)
        for key,comparison in row['comparisons'].items():
            refs=np.array({'matched_same_updates':controls,'adamw_two_pass_diagnostic':twices,'same_trajectory_raw':raws}[key]) if key in {'matched_same_updates','adamw_two_pass_diagnostic','same_trajectory_raw'} else np.array([metric(y[o:o+289],np.load(P/p['references'][key]/f'{o}.npy',allow_pickle=False)) for o in DEV])
            ratios=np.array(scores)/refs
            assert np.allclose(ratios,comparison['ratios'],rtol=1e-12,atol=0)
            assert abs(float(100*(1-ratios.mean()))-comparison['mean_gain_percent'])<1e-9
            wins=int((ratios.mean(0)<1-1e-8).sum());folds=int((ratios.mean(1)<1-1e-8).sum())
            assert wins==comparison['improved_metrics'] and folds==comparison['winning_windows']
        r=row['comparisons']['bestpure'];rr=np.array(r['ratios'])
        ok=bool(not row['diagnostic_only'] and rr.mean()<1-1e-8 and r['improved_metrics']>=4 and r['winning_windows']>=2 and rr.max()<=1.02+1e-8)
        if ok:eligible.append(row)
        checks.append(dict(id=row['id'],eligible=ok,bestpure_gain=r['mean_gain_percent'],matched_same_updates_gain=row['comparisons']['matched_same_updates']['mean_gain_percent']))
    ranked=sorted(eligible,key=lambda r:(r['comparisons']['bestpure']['improved_metrics']!=5,r['comparisons']['bestpure']['mean_ratio'],r['comparisons']['bestpure']['worst_metric_regression_percent'],r['steps'],r['id']))
    chosen=[]
    for row in ranked:
        if all(not np.allclose(predictions[row['id']],predictions[c['id']],rtol=0,atol=1e-6) for c in chosen):chosen.append(row)
        if len(chosen)==2:break
    assert [r['id'] for r in chosen]==[r['id'] for r in frozen['candidates']]
    assert [r['id'] for r in ranked]==frozen['ranking']
    output=dict(passed=True,source_sha256=sha(Path(__file__)),protocol_sha256=sha(S/'protocol.json'),
        frozen_sha256=sha(S/'runs/frozen.json'),candidates=checks,selected=[r['id'] for r in chosen],
        dev_prediction_arrays=120,all_bound_weight_hashes_verified=True,CONF_read=False)
    (ROOT/'pure_independent_audit.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print('PARENT_PURE_AUDIT_PASS',len(checks),output['selected'])

if __name__=='__main__':main()
