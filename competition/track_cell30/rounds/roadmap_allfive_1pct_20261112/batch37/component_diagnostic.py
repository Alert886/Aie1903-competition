"""FIT-only descriptive comparison; no new model/weight search or eligibility."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluate
from common import ROOT,write,scores,keyed
prior=evaluate.prior
def main():
    dest=HERE/'COMPONENT_DIAGNOSTIC.json'
    if dest.exists():raise FileExistsError(dest)
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    result={}
    for o in (861,1150):
        p=prior.t.load_base(o);y=prior.t.truth(o,frame);ref=scores(y,p)
        with np.load(HERE/'trained'/f'{o}.npz',allow_pickle=False) as f:raw=evaluate.decode(f['raw_samples'])
        delta=raw-p[...,None];clipped=np.clip(delta,-.15*p[...,None],.15*p[...,None])
        with np.load(HERE.parent/'batch34/fit_heads.npz',allow_pickle=False) as f:old=f[f'{o}_target30']
        rows={}
        for k,name in enumerate(('median','mean','positive_inverse_median','ge300k_inverse_median','ge1m_inverse_median')):
            a=delta[...,k].ravel();b=old[...,k].ravel();c=clipped[...,k].ravel()
            rows[name]={'raw_action_gain_pct':keyed(100*(1-scores(y,raw[...,k])/ref)),
                'clipped_action_gain_pct':keyed(100*(1-scores(y,p+clipped[...,k])/ref)),
                'component_clipped_points':int(np.count_nonzero(delta[...,k]!=clipped[...,k])),
                'fraction_clipped':float(np.mean(delta[...,k]!=clipped[...,k])),
                'same34teacher_cosine':float(c@b/max(np.linalg.norm(c)*np.linalg.norm(b),1e-30)),
                'raw_vs_clipped_cosine':float(a@c/max(np.linalg.norm(a)*np.linalg.norm(c),1e-30)),
                'relative_delta_quantiles':np.quantile(delta[...,k]/p,[0,.1,.5,.9,1]).tolist()}
        result[str(o)]=rows
    write(dest,{'scope':'two exposedFITwindows, descriptive only, no1439','no_new_fits_or_selection':True,
        'original37_failure_unchanged':True,'arms':result})
    print(result)
if __name__=='__main__':main()
