"""A matched forward-prefix empirical probability-mass calibration."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch07'))
import signed_teacher as prior
import visible_training as visible
from common import *
import pandas as pd

OUT=Path(__file__).resolve().parent

def quantiles(o,name):
    q=np.load(prior.t.CACHE/f'origins/{o}/{name}_quantiles.npy',allow_pickle=False)
    assert q.shape==(21,289,30) and np.isfinite(q).all()
    return np.sort(q,axis=0)

def mass(o,frame):
    groups=visible.visible_rows(o);output=[];counts=[]
    for name in prior.t.METHODS:
        total=np.zeros(21,dtype=np.int64)
        for s,rows in groups.items():
            assert s+max(rows)<o
            q=quantiles(s,name)[:,rows];edges=(q[:-1]+q[1:])/2
            y=prior.t.truth(s,frame)[rows]
            bins=(y[None]>edges).sum(0)
            total+=np.bincount(bins.ravel(),minlength=21)
        assert total.sum()==sum(map(len,groups.values()))*30
        weights=(total+8670*prior.t.MASS[:,0,0])/(total.sum()+8670)
        np.testing.assert_allclose(weights.sum(),1.,atol=1e-14)
        output.append(weights);counts.append(total.tolist())
    return np.array(output),{'origin':o,'actual_origins':list(groups),'max_training_label':max(s+max(r) for s,r in groups.items()),
        'unique_timestamps':sum(map(len,groups.values())),'counts':counts,'masses':np.array(output).tolist(),
        'pseudo_count':8670,'no_new_sunday_access':True,'no_current_window_truth':True}

def weighted_median(v,w,fallback):
    order=np.argsort(v,axis=0,kind='stable');v=np.take_along_axis(v,order,axis=0);w=np.take_along_axis(w,order,axis=0)
    total=w.sum(0);where=(np.cumsum(w,axis=0)<total[None]/2).sum(0).clip(0,len(v)-1)
    value=np.take_along_axis(v,where[None],axis=0)[0]
    return np.where(total>1e-12,value,fallback)

def heads(o,frame):
    calibrated,metadata=mass(o,frame);support=np.concatenate([quantiles(o,name) for name in prior.t.METHODS])
    base=prior.t.load_base(o);banks={}
    for name,masses in [('native_mass',np.tile(prior.t.MASS[:,0,0],(4,1))),('prefix_calibrated',calibrated)]:
        w=np.broadcast_to(masses.reshape(84,1,1)/4,support.shape)
        inverse=w/np.maximum(support,1.)
        actions=[weighted_median(support,w,base),(support*w).sum(0),
            *[weighted_median(support,inverse*m,base) for m in (support>0,support>=3e5,support>=1e6)]]
        actions=np.stack(actions,axis=-1)
        assert actions.shape==(289,30,5) and np.isfinite(actions).all() and (actions>=0).all()
        banks[name]=np.clip(actions-base[...,None],-.15*base[...,None],.15*base[...,None])
    return banks,metadata

def main():
    dest=OUT/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert (OUT/'PREDECLARED.json').exists()
    source=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    bank={'native_mass':{},'prefix_calibrated':{}};metadata={};saved={}
    for o in (861,1150):
        result,metadata[str(o)]=heads(o,frame)
        for name,d in result.items():bank[name][o]=d;saved[f'{o}_{name}']=d
    fit={name:prior.fit(frame,d) for name,d in bank.items()}
    increment=fit['prefix_calibrated']['min_fit_gain_pct']-fit['native_mass']['min_fit_gain_pct']
    eligible=[name for name,j in fit.items() if j['success'] and j['min_fit_gain_pct']>=.1 and (name=='native_mass' or increment>=.01)]
    chosen=max(eligible,key=lambda name:fit[name]['min_fit_gain_pct'],default=None)
    write(dest,{'arms':fit,'calibrated_increment_pp':increment,'chosen_before1439':chosen,'selection_frozen':True,
        'calibration':metadata,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'fit_heads.npz',**saved)
    print({name:{'minFIT_gain_pct':v['min_fit_gain_pct'],'fit_success':v['success']} for name,v in fit.items()},flush=True)
    if chosen is None:return
    late,late_meta=heads(1439,frame);weights=np.array(fit[chosen]['signed_weights']);base={o:prior.t.load_base(o) for o in ORIGINS}
    delta={o:(late[chosen] if o==1439 else bank[chosen][o])@weights for o in ORIGINS}
    cases=truth_cases();own=comparison(cases,base,{o:base[o]+delta[o] for o in ORIGINS});transfers={}
    for name,directory,key in [('R65','round65_cell30_seven_family_grand_pareto_20261104','causal_selected'),
            ('R81','round81_cell30_eight_phase_harmonic_bayes_20261104','c30_r81_eight_phase_ultra_mae_rmse')]:
        parent={o:prediction(directory,o,key) for o in ORIGINS}
        transfers[name]=comparison(cases,parent,{o:np.maximum(parent[o]+delta[o],1.) for o in ORIGINS})
    gate=bool(own['original_per_window_001pct_gate'] and min(own['pooled']['gain_pct'].values())>0 and
        all(min(r['pooled']['gain_pct'].values())>=-1e-10 and all(min(v['gain_pct'].values())>=-1e-10 for v in r['windows'].values()) for r in transfers.values()))
    write(OUT/'results.json',{'chosen':chosen,'late_calibration':late_meta,'own_parent':own,'transfers':transfers,
        'performance_gate_pass':gate,'late1439_built_or_scored':True,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'predictions.npz',**{str(o):base[o]+delta[o] for o in ORIGINS})
    print('Postfreeze',own['windows']['1439']['gain_pct'],'qualified',gate,flush=True)

if __name__=='__main__':main()
