import sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch01'))
from common import ROOT,read,write,METRICS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    path=HERE/'fit_inputs.npz'
    if path.exists():raise FileExistsError(path)
    source=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv';assert sha(source)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0,nrows=288);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    ranking=np.argsort(frame.to_numpy(float).mean(0),kind='stable');groups=np.array_split(ranking,3);labels=np.empty(30,int)
    for k,cells in enumerate(groups):labels[cells]=k
    theta=np.asarray(read(HERE.parent/'batch25/FREEZE.json')['weights']);np.testing.assert_array_equal(theta,read(HERE.parent/'batch25/selection.json')['weights'])
    packed={'cell_groups':labels};counts={}
    files={str(b):HERE.parent/f'batch{b:02}'/('fit_inputs.npz' if b==25 else 'fit_heads.npz') for b in (13,25,27,29)}
    with np.load(files['25'],allow_pickle=False) as old,np.load(files['13'],allow_pickle=False) as linear,np.load(files['27'],allow_pickle=False) as nonlinear,np.load(files['29'],allow_pickle=False) as errors:
        for o in (861,1150):
            p=old[f'{o}_source'];difference=np.clip(nonlinear[str(o)]-linear[f'{o}_direct'],-.15*p[...,None],.15*p[...,None])
            current=errors[f'{o}_relative'];full=np.concatenate([(old[f'{o}_d']@theta)[...,None],current,difference],-1)
            off=np.concatenate([(old[f'{o}_off']@theta)[...,None],current,difference],-1)
            full=np.clip(full,-.15*p[...,None],.15*p[...,None]);off=np.clip(off,-.15*p[...,None],.15*p[...,None])
            packed.update({f'{o}_d':full,f'{o}_off':off,**{f'{o}_{name}':old[f'{o}_{name}'] for name in ('y','source','R65','R81')}})
            y=old[f'{o}_y'];counts[str(o)]={}
            for g in range(3):
                ys=y[:,labels==g];num=[ys.size,ys.size,int((ys>0).sum()),int((ys>=3e5).sum()),int((ys>=1e6).sum())]
                assert min(num)>0;counts[str(o)][str(g)]=dict(zip(METRICS,num))
    np.savez_compressed(path,**packed)
    write(HERE/'basis.json',{'names':['frozen25composite']+[f'{a}_{m}' for a in ('relative_error29','PAVA27_minus_scalar13') for m in METRICS],
        'cell_groups':labels.tolist(),'sorted_monday_mean_cells':ranking.tolist(),'risk_counts':counts,'frozen25_weights':theta.tolist(),
        'old39weights_not_refit':True,'only_two_real_FIT_dates':True})
    write(HERE/'input_receipt.json',{'sources':{k:{'path':str(p),'sha256':sha(p)} for k,p in files.items()},'plan_sha256':sha(HERE/'PREDECLARED.json')})
    print('Frozen11directions,3groups from Monday; original25coefficients unchanged, no1439.')
if __name__=='__main__':main()
