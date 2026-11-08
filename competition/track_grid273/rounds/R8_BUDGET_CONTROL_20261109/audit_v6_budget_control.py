"""Re-evaluate the unchanged V6 weights under both R8 training budgets."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--gridroot',type=Path,required=True);a=ap.parse_args();sys.path.insert(0,str(a.gridroot/'input'))
    from fuse_r8_v5 import options,scored
    from r70_joint_guards_gpu import directions
    old=json.loads((a.gridroot/'r8_v5_fusion_v6_20261107/selection.json').read_text());w=np.array(old['selected']['weights'])
    truth=pd.read_csv(a.gridroot/'input/data/grid_train.csv').iloc[:,1:].to_numpy(float);results=[];formal=[]
    for origin in (861,1150,1439,1728):
        base=np.load(a.gridroot/f'v5_reference_windows_20261107/prediction_{origin}.npy');row=dict(origin=origin)
        for label,folder in [('original',a.gridroot/'r8_aligned_20261107'),('uniform_budget',a.root/'r8_budget_aligned')]:
            members=np.load(folder/f'members_{origin}.npy');bank=options(members,base)
            matrix=.8*directions(base,base,bank);p=np.maximum(base+(matrix@w).reshape(289,273),0)
            if origin!=1728:row[label]=scored(truth[origin:origin+289],p,base)
            else:formal.append(p)
        if origin!=1728:results.append(row)
    np.testing.assert_array_equal(formal[0],formal[1])
    canonical=pd.read_csv(a.gridroot/'r8_v5_fusion_v6_20261107/grid273_R8_V5_FUSION_V6.csv').iloc[:,1:].to_numpy(float)
    np.testing.assert_allclose(formal[1],canonical,rtol=1e-14,atol=1e-8)
    result=dict(formal_prediction_unchanged=True,window_comparisons=results,independent_validation=False,official_result=None)
    (a.root/'V6_UNIFORM_BUDGET_REEVALUATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
