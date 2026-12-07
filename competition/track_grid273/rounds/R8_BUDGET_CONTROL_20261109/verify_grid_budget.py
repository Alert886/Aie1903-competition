"""CPU-only independent reconstruction: no optimizer or project metrics imported."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

NAMES=['MAE','RMSE','MAPE','MAPE_ge_10000','MAPE_ge_100000']
R70=np.array([127380.5978,556363.2156,580.2534,49.1858,41.3050])
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metrics(y,p):
    e=abs(y-p)
    return np.array([e.mean(),np.sqrt(np.mean(e**2))]+[100*np.mean(e[m]/y[m]) for m in (y>0,y>=1e4,y>=1e5)])
def replay(base,members,w):
    safe=np.maximum(np.exp(np.mean(np.log(np.maximum(members,1e-12)),axis=0)),1.)
    geo=np.exp(np.mean(np.log(np.maximum(members,1e-12)),axis=0))
    options=[geo,safe,np.maximum(members.mean(axis=0),1.),np.maximum(np.median(members,axis=0),1.)]
    options += [base+np.clip((c-base)/(.3*c),0,1)*(safe-base) for c in (1e3,1e4,1e5,5e5,1e6)]
    confidence=1/(1+(members.std(axis=0)/(members.mean(axis=0)+1))**2)
    options.append(base+confidence*(safe-base))
    options += [base+np.clip((t-safe)/(.7*t),0,1)*confidence*np.minimum(safe-base,0) for t in (100,1000,10000)]
    transitions=[np.clip((np.log10(base)-lo)/width,0,1) for lo,width in ((2.5,1),(3.7,.6),(5,.7))]
    bands=[1-transitions[0],transitions[0]-transitions[1],transitions[1]-transitions[2],transitions[2]]
    w=np.asarray(w).reshape(4,len(options));assert w.min()>=-1e-10 and np.max(w.sum(axis=1))<=1+1e-8
    delta=np.zeros_like(base)
    for b,coeff in zip(bands,w):
        for c,p in zip(coeff,options):delta+=.8*c*b*(p-base)
    return np.maximum(base+delta,0)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root
    dep=root/'dependencies';grid=dep/'gridroot';ref=grid/'v5_reference_windows_20261107';r8=root/'r8_budget_aligned'
    for f in json.loads((root/'DEPENDENCIES_MANIFEST.json').read_text())['files']:assert sha(dep/f['path'])==f['sha256']
    selected=json.loads((root/'r8_v5_budget_fusion/selection.json').read_text())['selected'];assert selected['eligible']
    audit=json.loads((r8/'AUDIT.json').read_text());assert audit['new_gpu_runs']==3 and audit['new_checkpoints']==9 and audit['formal_weights_changed'] is False
    for s in audit['origins']['861']['proof']:
        ck=r8/'training/lstm/mape_direct'/('s'+str(s['seed']))/'861/step1500.pt'
        assert sha(ck)==s['checkpoint_sha256'] and s['reload_bitwise_equal'] and s['future_mutation_equal'] and s['max_training_label']==860
    runs=0
    for d in ('tree_training','tree_calendar_training'):
        m=json.loads((root/d/'TRAINING_MANIFEST.json').read_text());assert m['completed_gpu_runs']==20
        for r in m['runs']:assert r['gpu_device']=='cuda:0' and r['max_training_label']<r['origin'] and r['future_features_equal'] and r['reloaded_predictions_close']
        runs+=m['completed_gpu_runs']
    truth=pd.read_csv(grid/'input/data/grid_train.csv').iloc[:,1:].to_numpy(float);rows=[];preds={}
    for o in (861,1150,1439,1728):
        members=np.load(r8/f'members_{o}.npy');assert sha(r8/f'members_{o}.npy')==audit['origins'][str(o)]['members_sha256']
        base=np.load(ref/f'prediction_{o}.npy');p=replay(base,members,selected['weights']);preds[o]=p
        if o==1728:
            np.testing.assert_allclose(p,np.load(root/'r8_v5_budget_fusion'/f"{selected['profile']}_prediction_1728.npy"),rtol=1e-13,atol=1e-7)
            continue
        y=truth[o:o+289];m=metrics(y,p);b=metrics(y,base)
        saved=selected['per_window'][(861,1150).index(o)] if o in (861,1150) else selected['retrospective']
        np.testing.assert_allclose(m,[saved['metrics'][n] for n in NAMES],rtol=1e-12,atol=1e-7)
        rows.append(dict(origin=o,metrics=dict(zip(NAMES,m.tolist())),relative_change_pct=dict(zip(NAMES,(100*(m/b-1)).tolist())),fixed_r70_mean_gain_pct=float(100*(1-(m/R70).mean()/(b/R70).mean()))))
    csv=root/'r8_v5_budget_fusion/grid273_R70_R8_BUDGET_FUSION_V12.csv';frame=pd.read_csv(csv);template=pd.read_csv(grid/'input/data/grid_test.csv')
    assert frame.shape==(289,274) and frame.columns.equals(template.columns) and frame.iloc[:,0].equals(template.iloc[:,0])
    p=frame.iloc[:,1:].to_numpy(float);assert np.isfinite(p).all() and (p>=0).all();np.testing.assert_allclose(p,preds[1728],rtol=1e-13,atol=1e-7)
    assert sha(csv)=='e90a1559256c2f50e3aa20d201679b7056cd142414bcdc5bbaa03d4d230ebd46'
    base=np.load(ref/'prediction_1728.npy');norms=np.array([abs(p-base).mean(),np.sqrt(np.mean((p-base)**2))]);np.testing.assert_allclose(norms,selected['formal_change_norm'],atol=1e-7)
    original=json.loads((dep/'v6_original/selection.json').read_text())['selected'];oldmembers=np.load(grid/'r8_aligned_20261107/members_1728.npy')
    np.testing.assert_array_equal(oldmembers,np.load(r8/'members_1728.npy'))
    v6=replay(base,oldmembers,original['weights']);np.testing.assert_allclose(v6,pd.read_csv(dep/'v6_original/grid273_R8_V5_FUSION_V6.csv').iloc[:,1:],rtol=1e-13,atol=1e-7)
    result=dict(passed=True,candidate_sha256=sha(csv),profile=selected['profile'],new_gpu_tree_runs=runs,new_gpu_lstm_runs=3,new_lstm_checkpoints=9,
        formal_r8_weights_changed=False,formal_v6_unchanged=True,window_results=rows,formal_change_norm=norms.tolist(),
        conditional_official_mae_rmse_upper=(norms+np.array([128799.8793,562749.5159])).tolist(),
        independent_computation=True,independent_validation=False,official_result=None,
        limitations='Historical windows repeatedly used for tuning and safety selection; these are adaptive retrospective gains. Bounds require exact V5 identity and identical pooled scorer/targets; no masked metric guarantee.')
    (root/'V12_INDEPENDENT_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
