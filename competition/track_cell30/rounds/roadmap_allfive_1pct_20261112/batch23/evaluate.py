"""Decode actual GPU forecasts and run fixed outer FIT selection."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
import signed_teacher as prior
from common import *
import pandas as pd

OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def median(v,w,fallback):
    total=w.sum(0);index=(w.cumsum(0)<total[None]/2).sum(0).clip(0,len(v)-1)
    return np.where(total>1e-12,np.take_along_axis(v,index[None],axis=0)[0],fallback)

def decode(q,mean,levels):
    support=np.sort(np.maximum(q,0),axis=0);center=support[np.flatnonzero(levels==.5).item()]
    mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None]
    inverse=mass/np.maximum(support,1)
    return np.stack([center,np.maximum(mean,0),*[median(support,inverse*m,center) for m in (support>0,support>=3e5,support>=1e6)]],axis=-1)

def main():
    dest=OUT/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(OUT/'TERMINAL.json')['status']=='complete'
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    bank={'control':{},'fitted':{}};fingerprints={};saved={};training={}
    for o in (861,1150):
        path=OUT/'trained'/f'{o}.npz';meta=read(path.with_suffix('.json'));training[str(o)]=meta
        assert sha(path)==meta['output_sha256'] and sha(OUT/'inputs'/f'{o}.npz')==meta['input_sha256']
        assert meta['backbone_frozen'] and meta['no_current_forecast_truth_used']
        assert meta['training_max_label_original']<meta['validation_first_label_original'] and meta['validation_last_label_original']==o-1
        with np.load(path,allow_pickle=False) as data:arrays={k:data[k].copy() for k in data.files}
        reference=ROOT/f'track_cell30/rounds/cisco_aligned_rollout_20261111/trained/{o}.npz'
        with np.load(reference,allow_pickle=False) as old:
            fingerprints[str(o)]={'control_mean_max_abs':float(np.max(abs(arrays['control_mean']-old['native_mean']))),
                'control_raw_quantiles_max_abs':float(np.max(abs(arrays['control_quantiles']-old['raw_quantiles'])))}
        # Same pinned model and aligned raw-context inference, checked against actual control.
        assert max(fingerprints[str(o)].values())<=1e-5,fingerprints[str(o)]
        p=prior.t.load_base(o)
        for arm in bank:
            actions=decode(arrays[f'{arm}_quantiles'],arrays[f'{arm}_mean'],arrays['levels'])
            assert actions.shape==(289,30,5) and np.isfinite(actions).all()
            bank[arm][o]=np.clip(actions-p[...,None],-.15*p[...,None],.15*p[...,None]);saved[f'{o}_{arm}']=bank[arm][o]
    fit={name:prior.fit(frame,d) for name,d in bank.items()};increment=fit['fitted']['min_fit_gain_pct']-fit['control']['min_fit_gain_pct']
    eligible=[name for name,j in fit.items() if j['success'] and j['min_fit_gain_pct']>=.1 and (name=='control' or increment>=.01)]
    chosen=max(eligible,key=lambda name:fit[name]['min_fit_gain_pct'],default=None)
    write(dest,{'arms':fit,'head_increment_pp':increment,'chosen_before1439':chosen,'eligible_before1439':chosen is not None,
        'selection_frozen':True,'control_fingerprints':fingerprints,'prefix_training':training,
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'fit_heads.npz',**saved)
    print({name:{'minimum_FIT_gain_pct':v['min_fit_gain_pct'],'fit_success':v['success']} for name,v in fit.items()},flush=True)
    print('Frozen chosen',chosen,'headincrement_pp',increment,flush=True)

if __name__=='__main__':main()
