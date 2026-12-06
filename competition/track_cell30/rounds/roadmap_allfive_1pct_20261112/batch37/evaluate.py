import sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def median(support,weights,fallback):
    total=weights.sum(0);index=(weights.cumsum(0)<total[None]/2).sum(0).clip(0,len(support)-1)
    return np.where(total>1e-12,np.take_along_axis(support,index[None],axis=0)[0],fallback)
def decode(samples):
    support=np.sort(np.maximum(samples.astype(float),0),axis=0);mass=np.full_like(support,1/len(support))
    center=median(support,mass,support[0]);inverse=mass/np.maximum(support,1)
    return np.stack([center,support.mean(0),*[median(support,inverse*m,center) for m in (support>0,support>=3e5,support>=1e6)]],axis=-1)
def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(HERE/'TERMINAL.json')['status']=='complete' and read(HERE/'trained/REPLAY.json')['same_stream_bitwise']
    for value in (0.,123.,400000.,1500000.):
        result=decode(np.full((128,2,3),value));np.testing.assert_allclose(result,value,atol=1e-9)
    fixture=np.array([1.,2.,4.,8.])[:,None,None];got=decode(fixture)[0,0]
    np.testing.assert_allclose(got,[2,3.75,1,2,2])
    write(HERE/'DECODER_CHECK.json',{'constant_and_empty_mask_fallback_passed':True,'discrete_manual_fixture_passed':True,'synthetic_not_training':True})
    bank={};saved={}
    for o in (861,1150):
        path=HERE/'trained'/f'{o}.npz';meta=read(path.with_suffix('.json'))
        assert sha(path)==meta['output_sha256'] and sha(HERE/'inputs'/f'{o}.npz')==meta['input_sha256']
        assert not meta['new_model_training'] and not meta['new_sunday_access'] and not meta['future_target_truth_used']
        assert meta['actual_prepare_static_calls'][0]['group_counts']==[32] and meta['native_full_horizon_no_rollout']
        with np.load(path,allow_pickle=False) as f:
            raw=f['raw_samples'];assert raw.shape==(128,289,30) and np.isfinite(raw).all()
            assert int((raw<0).sum())==meta['raw_negative_values'];action=decode(raw)
        p=prior.t.load_base(o);d=np.clip(action-p[...,None],-.15*p[...,None],.15*p[...,None]);bank[o]=d;saved[str(o)]=d
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    fit=prior.fit(frame,bank)
    reference=max(read(HERE.parent/'batch33/selection.json')['arms']['joint30']['min_fit_gain_pct'],
        read(HERE.parent/'batch34/selection.json')['arms']['target30']['min_fit_gain_pct'])
    increment=fit['min_fit_gain_pct']-reference;eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    np.savez_compressed(HERE/'fit_heads.npz',**saved)
    write(dest,{'arms':{'pathfm300m':fit},'increment_over_frozen_control_pp':increment,'frozen_control_minFIT_gain_pct':reference,
        'eligible_before1439':eligible,'chosen_before1439':'pathfm300m' if eligible else None,'selection_frozen':True,
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print('PathFM300M',fit['min_fit_gain_pct'],'increment',increment,'eligible',eligible,flush=True)
if __name__=='__main__':main()
