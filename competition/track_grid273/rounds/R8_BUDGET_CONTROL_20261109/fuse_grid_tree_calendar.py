"""Select constrained low-flow/peak tree corrections against frozen V5 windows."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--gridroot',type=Path,required=True);a=ap.parse_args()
    sys.path.insert(0,str(a.gridroot/'input'))
    from experiment import sha,write
    from fuse_r8_v5 import solve,scored,R70,V5_OFFICIAL
    from r70_joint_guards_gpu import directions
    out=a.root/'tree_calendar_fusion';out.mkdir(exist_ok=True)
    train=pd.read_csv(a.gridroot/'input/data/grid_train.csv').iloc[:,1:].to_numpy(float)
    manifest=json.loads((a.root/'tree_calendar_training/TRAINING_MANIFEST.json').read_text());assert manifest['completed_gpu_runs']==20
    for rec in manifest['runs']:
        p=a.root/f'tree_calendar_training/{rec["origin"]}/{rec["method"]}/model.ubj'
        assert sha(p)==rec['model_sha256'] and rec['max_training_label']<rec['origin'] and rec['gpu_device']=='cuda:0'
    bases={};matrices={};names=None
    for origin in (861,1150,1439,1728):
        base=np.load(a.gridroot/f'v5_reference_windows_20261107/prediction_{origin}.npy');bases[origin]=base
        with np.load(a.root/f'tree_calendar_training/outputs_{origin}.npz') as z:heads={k:z[k] for k in z.files}
        prob=heads['regime'];small=prob[...,1:5].sum(-1)/np.maximum(1-prob[...,0],1e-5)
        high10=prob[...,6:].sum(-1);high100=prob[...,7:].sum(-1)
        options={}
        for i in (0,1):
            target=heads['mape_quantile'][...,i]
            for cap in (10000,100000):
                gate=np.sqrt(np.clip(small,0,1))*(1-high10)**2*np.clip(1-base/cap,0,1)
                options[f'mape_{i}_{cap}']=base+gate*(np.minimum(target,base)-base)
        for label,gate in [('mask10k',high10**2),('mask100k',high100**2),('raw_squared',np.clip((base-100000)/(base+100000),0,1))]:
            target=heads[label];delta=np.clip(target-base,-.3*base,.3*base)
            options[label]=base+gate*delta
        if names is None:names=list(options)
        assert names==list(options)
        matrices[origin]=.8*directions(base,base,options)
    windows=[(train[o:o+289].ravel(),bases[o].ravel(),matrices[o]) for o in (861,1150)]
    rows=[]
    for label,allow,budget in [('strict',.003,.005),('balanced',.01,.01),('overall',.02,.02)]:
        w,solver=solve(windows,matrices[1728],np.array([allow,allow,0,allow,allow]),np.array([allow*1.5,allow*1.5,0,allow*1.5,allow*1.5]),budget)
        preds={o:np.maximum(bases[o]+(matrices[o]@w).reshape(289,273),0) for o in bases}
        per=[scored(train[o:o+289],preds[o],bases[o]) for o in (861,1150)]
        retro=scored(train[1439:],preds[1439],bases[1439]);eligible=bool(solver['minimum_constraint']>=-1e-7 and min(r['fixed_r70_composite_gain_pct'] for r in per)>.3 and retro['fixed_r70_composite_gain_pct']>.3)
        row=dict(label=label,weights=w.tolist(),solver=solver,per_window=per,retrospective=retro,eligible=eligible,
                 minimum_development_gain_pct=min(r['fixed_r70_composite_gain_pct'] for r in per),formal_budget=budget,
                 conditional_mae_rmse_upper=(V5_OFFICIAL[:2]+np.array([abs(preds[1728]-bases[1728]).mean(),np.sqrt(np.mean((preds[1728]-bases[1728])**2))])).tolist())
        np.save(out/f'{label}_1439.npy',preds[1439]);np.save(out/f'{label}_1728.npy',preds[1728]);rows.append(row)
        print('TREE_FUSION',json.dumps(row),flush=True)
    selected=max((r for r in rows if r['eligible']),key=lambda r:r['minimum_development_gain_pct'],default=None)
    if selected:
        pred=np.load(out/f'{selected["label"]}_1728.npy');template=pd.read_csv(a.gridroot/'input/data/grid_test.csv');template[template.columns[1:]]=pred
        p=out/'grid273_GPU_TREE_V8.csv';template.to_csv(p,index=False,float_format='%.10f');np.testing.assert_allclose(pd.read_csv(p).iloc[:,1:],pred,rtol=1e-14,atol=1e-8)
        selected['candidate_sha256']=sha(p)
    write(out/'TREE_FUSION_REPORT.json',dict(selected=selected,candidates=rows,option_names=names,source_sha256=sha(Path(__file__)),
          new_gpu_tree_models=20,development_origins=[861,1150],retrospective_origin=1439,independent_validation=False,official_result=None,portal_action=False))
    print('GRID_TREE_FUSION_FINISHED',json.dumps(selected),flush=True)
if __name__=='__main__':main()
