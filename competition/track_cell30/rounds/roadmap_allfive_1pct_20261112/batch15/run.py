"""Bridge known endpoint state without reading forecast-period traffic values."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
import signed_teacher as prior
from common import *
import pandas as pd

OUT=Path(__file__).resolve().parent

def heads(o,frame):
    n=o-290;past=frame.iloc[:n];assert len(past)>=7
    times=pd.to_datetime(frame.index);last=np.asarray(past.iloc[-1],float);now=prior.t.load_base(o)
    elapsed=np.asarray((times[n:n+289]-times[n-1]).total_seconds()/60,float)[:,None]
    assert elapsed.shape==(289,1) and elapsed.min()>0
    recent=past.iloc[-7:].to_numpy(float);dt=np.asarray(np.diff(pd.to_datetime(past.index[-7:])).astype('timedelta64[s]').astype(float)/60)
    assert (dt>0).all()
    velocity=np.median(np.diff(recent,axis=0)/dt[:,None],axis=0)
    decay=np.exp(-elapsed/60.)
    level=np.clip((last-now[0])*decay,-.15*now,.15*now)
    slope=np.clip(velocity*elapsed*decay,-.15*now,.15*now)
    a=np.zeros((289,30,5));a[...,0]=level;b=a.copy();b[...,1]=slope
    return {'level_only':a,'level_plus_slope':b},{'origin':o,'raw_observation_max':o-1,'prefix_rows':n,
        'last_observation_time':str(times[n-1]),'first_forecast_time':str(times[n]),'decay_minutes':60,
        'slope_observations':7,'raw_future_values_used':False,'no_new_sunday_access':True}

def main():
    dest=OUT/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert (OUT/'PREDECLARED.json').exists()
    source=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    bank={'level_only':{},'level_plus_slope':{}};metadata={};saved={}
    for o in (861,1150):
        result,metadata[str(o)]=heads(o,frame)
        for name,d in result.items():bank[name][o]=d;saved[f'{o}_{name}']=d
    fit={name:prior.fit(frame,d) for name,d in bank.items()};increment=fit['level_plus_slope']['min_fit_gain_pct']-fit['level_only']['min_fit_gain_pct']
    eligible=[name for name,j in fit.items() if j['success'] and j['min_fit_gain_pct']>=.1 and (name=='level_only' or increment>=.01)]
    chosen=max(eligible,key=lambda name:fit[name]['min_fit_gain_pct'],default=None)
    write(dest,{'arms':fit,'slope_increment_pp':increment,'chosen_before1439':chosen,'selection_frozen':True,
        'causal_heads':metadata,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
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
    write(OUT/'results.json',{'chosen':chosen,'late_teacher':late_meta,'own_parent':own,'transfers':transfers,
        'performance_gate_pass':gate,'late1439_built_or_scored':True,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'predictions.npz',**{str(o):base[o]+delta[o] for o in ORIGINS})
    print('Postfreeze',own['windows']['1439']['gain_pct'],'qualified',gate,flush=True)

if __name__=='__main__':main()
