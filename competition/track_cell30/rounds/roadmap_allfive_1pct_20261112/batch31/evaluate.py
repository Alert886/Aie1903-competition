import sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if (HERE/'selection.json').exists():raise FileExistsError(HERE/'selection.json')
    assert read(HERE/'TERMINAL.json')['status']=='complete';banks={'control':{},'latent':{}};packed={};metadata={}
    for o in (861,1150):
        path=HERE/'trained'/f'{o}.npz';meta=read(path.with_suffix('.json'));assert sha(path)==meta['output_sha256'] and sha(HERE/'inputs'/f'{o}.npz')==meta['input_sha256']
        assert meta['no_current_forecast_truth_used'] and not meta['new_backbone_training'];metadata[str(o)]=meta
        for arm,j in meta['arms'].items():assert j['training_max_label']<j['validation_first_label'] and j['validation_last_label']==o-1
        with np.load(path,allow_pickle=False) as f:
            p=prior.t.load_base(o)
            for arm in banks:
                d=f[arm].astype(float);assert d.shape==(289,30,5) and np.isfinite(d).all() and np.max(abs(d)/p[...,None])<=.1500001
                banks[arm][o]=np.clip(d,-.15*p[...,None],.15*p[...,None]);packed[f'{o}_{arm}']=banks[arm][o]
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    fits={a:prior.fit(frame,b) for a,b in banks.items()};inc=fits['latent']['min_fit_gain_pct']-fits['control']['min_fit_gain_pct']
    eligible=[a for a,v in fits.items() if v['success'] and v['min_fit_gain_pct']>=.1 and (a=='control' or inc>=.01)]
    chosen=max(eligible,key=lambda a:(fits[a]['min_fit_gain_pct'],a=='control'),default=None)
    np.savez_compressed(HERE/'fit_heads.npz',**packed)
    write(HERE/'selection.json',{'arms':fits,'latent_increment_pp':inc,'chosen_before1439':chosen,'eligible_before1439':chosen is not None,
        'prefix_training':metadata,'selection_frozen':True,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print({a:v['min_fit_gain_pct'] for a,v in fits.items()},'increment',inc,'chosen',chosen,flush=True)
if __name__=='__main__':main()
