import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('error_stream_median',HERE.parent/'batch23/evaluate.py');decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def actions(raw,p,levels,arm):
    q=np.sort(raw.astype(float),axis=0)
    if arm=='relative':
        assert abs(q).max()<600,'Inverse asinh overflow guard'
        support=np.maximum(p[None]*(1+.15*np.sinh(q)),0)
    else:support=np.maximum(p[None]+1e6*q,0)
    assert np.isfinite(support).all() and (np.diff(support,axis=0)>=0).all()
    center=support[np.flatnonzero(levels==.5).item()];mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None]
    inverse=mass/np.maximum(support,1)
    return np.stack([center,(mass*support).sum(0),*[decoder.median(support,inverse*m,center) for m in (support>0,support>=3e5,support>=1e6)]],-1)

def main():
    if (HERE/'selection.json').exists():raise FileExistsError(HERE/'selection.json')
    assert read(HERE/'TERMINAL.json')['status']=='complete'
    banks={'absolute':{},'relative':{}};packed={};identity={}
    for o in (861,1150):
        path=HERE/'trained'/f'{o}.npz';meta=read(path.with_suffix('.json'))
        assert meta['output_sha256']==sha(path) and meta['input_sha256']==sha(HERE/'inputs'/f'{o}.npz') and meta['backbone_frozen'] and meta['no_current_forecast_truth_used']
        p=prior.t.load_base(o)
        with np.load(path,allow_pickle=False) as f:
            for arm in banks:
                zero=actions(np.zeros((15,289,30)),p,f['levels'],arm)
                identity[f'{o}_{arm}']=float(np.max(abs(zero-p[...,None])));assert identity[f'{o}_{arm}']<1e-8
                raw=actions(f[f'{arm}_quantiles'],p,f['levels'],arm)-p[...,None]
                banks[arm][o]=np.clip(raw,-.15*p[...,None],.15*p[...,None]);packed[f'{o}_{arm}']=banks[arm][o]
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    fits={arm:prior.fit(frame,b) for arm,b in banks.items()};eligible=[a for a,v in fits.items() if v['success'] and v['min_fit_gain_pct']>=.1]
    chosen=max(eligible,key=lambda a:(fits[a]['min_fit_gain_pct'],min(v['RMSE'] for v in fits[a]['fit_gains_pct'].values()),a=='absolute'),default=None)
    np.savez_compressed(HERE/'fit_heads.npz',**packed)
    write(HERE/'selection.json',{'arms':fits,'chosen_before1439':chosen,'eligible_before1439':chosen is not None,
        'zero_error_decoder_max_error':identity,'selection_frozen':True,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print({a:v['min_fit_gain_pct'] for a,v in fits.items()},'chosen',chosen,flush=True)
if __name__=='__main__':main()
