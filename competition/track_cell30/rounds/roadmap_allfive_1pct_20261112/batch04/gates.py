"""Fixed night/peak/masked-risk gates, no searched parameters."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch01'))
import replay_r81 as replay
from common import *
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT_PLAN=OUT.parent
CACHE=Path(r'C:\Users\poror\AppData\Local\Temp\aie1903-substantial-replay-20261112\extracted')
LEVELS=np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])
MASS=np.diff(np.r_[0,(LEVELS[:-1]+LEVELS[1:])/2,1.])[:,None,None]

def circular(original):
    def weights(timestamps):
        out=[w.copy() for w in original(timestamps)]
        ts=pd.to_datetime(pd.Series(timestamps));m=(ts.dt.hour*60+ts.dt.minute).to_numpy()
        offset=(m+720)%1440-720;take=abs(offset)<=30
        a=(offset[take]+30)/60
        out[0][take,0]=a;out[7][take,0]=1-a
        np.testing.assert_allclose(sum(out),1.,atol=1e-14)
        return out
    return weights

def main():
    path=OUT/'results.json'
    if path.exists():raise FileExistsError(path)
    assert (OUT/'PREDECLARED.json').exists()
    cases=truth_cases();ns=replay.namespace();ns['eight_phase_weights']=circular(ns['eight_phase_weights'])
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    with np.load(HERE/'wiring_predictions.npz',allow_pickle=False) as b:
        control={o:b[f'{o}_correct'].copy() for o in ORIGINS}
    with np.load(ROOT_PLAN/'batch03/predictions.npz',allow_pickle=False) as b:
        sub={o:b[f'{o}_substantial'].copy() for o in ORIGINS}
    with np.load(ROOT_PLAN/'batch02/predictions.npz',allow_pickle=False) as b:
        delta8={o:b[f'{o}_E08_mask1m']-b[f'{o}_control'] for o in ORIGINS}
    night={};point_peak={};prob_peak={};plain_m1={};guarded_m1={};packed={};diagnostics={}
    for o in ORIGINS:
        n=o-290;prefix=np.full((o,30),np.nan);prefix[290:]=frame.iloc[:n].to_numpy(float)
        sha=next(x['sha256'] for x in read(ROOT/replay.R48/'plan.json')['origins'] if x['origin']==o)
        args=dict(y_prefix=prefix,o=o,sha_o=sha,timestamps=frame.index[n:n+289],
            r78=prediction('round78_cell30_diurnal_four_zone_20261104',o,'c30_diurnal_grand_pareto'),
            ref=prediction(replay.R48,o,'R45_style_causal_rebuild'),r56=prediction('round56_cell30_fourier_regime_hybrid_20261104',o,'fourier_r54_bridge'),
            r60=prediction(replay.R60,o,'gpu_gated_pareto'),r61=prediction(replay.R61,o,'cal_gpu_pareto_25'),
            r64_br=prediction(replay.R64,o,'toto2_r56_bridge'),r65_g61=prediction(replay.R65,o,'grand_pareto_br_g61'),
            emp=replay.empirical_weekday(prefix[290:],np.arange(290,o),o))
        night[o]=ns['build_r81_for_origin'](**args)['c30_r81_eight_phase_ultra_mae_rmse']
        qs=[np.load(CACHE/f'origins/{o}/{name}_quantiles.npy',allow_pickle=False) for name in ('raw_risk','log_joint','raw_long','raw_risk_absolute')]
        p3=np.mean([np.sum(MASS*(q>=3e6),axis=0) for q in qs],axis=0)
        p1=np.mean([np.sum(MASS*(q>=1e6),axis=0) for q in qs],axis=0)
        qr=np.load(CACHE/f'origins/{o}/raw_reference_quantiles.npy',allow_pickle=False)
        shift=.1*np.sum(MASS*(qs[-1]-qr),axis=0)
        shift=np.clip(shift,-.10*sub[o],.10*sub[o])
        g_point=np.clip((sub[o]-3e6)/3e6,0,1);g_prob=np.clip((p3-.1)/.3,0,1);g_mask=np.clip((p1-.6)/.3,0,1)
        point_peak[o]=np.maximum(sub[o]+g_point*shift,1.)
        prob_peak[o]=np.maximum(sub[o]+g_prob*shift,1.)
        plain_m1[o]=np.maximum(sub[o]+delta8[o],1.)
        guarded_m1[o]=np.maximum(sub[o]+g_mask*delta8[o],1.)
        # Truth is used only here to describe gates after all predictions are fixed.
        y=cases[o]['y'];selected=g_prob>0;miss=(sub[o]<3e6)&(y>=3e6)
        diagnostics[str(o)]={'prob_peak_active_points':int(selected.sum()),'active_true_peak_points':int((selected&(y>=3e6)).sum()),
           'active_nonpeak_points':int((selected&(y<3e6)).sum()),'underpredicted_peak_points':int(miss.sum()),
           'gate_covers_underpredicted_peak_points':int((selected&miss).sum()),'night_changed_points':int(np.count_nonzero(night[o]!=control[o]))}
        packed.update({f'{o}_night':night[o],f'{o}_point_peak':point_peak[o],f'{o}_prob_peak':prob_peak[o],f'{o}_plain_m1':plain_m1[o],f'{o}_guarded_m1':guarded_m1[o]})
    shift_n={o:night[o]-control[o] for o in ORIGINS}
    legacy_r81={o:prediction(replay.R81,o,'c30_r81_eight_phase_ultra_mae_rmse') for o in ORIGINS}
    result={'E12_periodic_vs_control':comparison(cases,control,night),
      'E12_transfer':{n:comparison(cases,p,{o:np.maximum(p[o]+shift_n[o],1.) for o in ORIGINS}) for n,p in {'R81':legacy_r81,'Substantial':sub}.items()},
      'E13_probability_vs_point_gate':comparison(cases,point_peak,prob_peak),
      'E13_point_vs_original':comparison(cases,sub,point_peak),'E13_probability_vs_original':comparison(cases,sub,prob_peak),
      'E14_guarded_vs_plain':comparison(cases,plain_m1,guarded_m1),'E14_guarded_vs_original':comparison(cases,sub,guarded_m1),
      'diagnostics':diagnostics,'accepted_upgrades':0,'official_submissions':0,'sunday_loaded':False,'new_fit_or_training':False}
    write(path,result);np.savez_compressed(OUT/'predictions.npz',**packed)
    for key in ('E12_periodic_vs_control','E13_probability_vs_original','E14_guarded_vs_original'):
        print(key,result[key]['pooled']['gain_pct'],flush=True)

if __name__=='__main__':main()
