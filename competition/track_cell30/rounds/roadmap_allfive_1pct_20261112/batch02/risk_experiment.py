"""Four fixed risk-head contrasts, no coefficient search or new teacher training."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch01'))
import replay_r81 as replay
from common import *
import pandas as pd

OUT=Path(__file__).resolve().parent
MODES=('E07_mask300','E08_mask1m','E09_inverse','E10_mixture')
SPECS=[('toto','toto1b','asinh_joint',.14),('toto','toto1b','raw_joint',.11),('toto','toto1b','log_joint',.11),
       ('toto','toto1b','asinh_uni',.06),('toto','toto22m','asinh_joint',.06),('toto','toto22m','log_joint',.05),
       ('beta','t0beta','asinh',.06),('beta','t0beta','log',.05),('base','timesfm','raw',.10),
       ('base','timesfm','log',.08),('gpu','timesfm','asinh',.06),('base','chronos','raw',.05),
       ('base','timestral','raw',.04),('base','t0gamma','log',.03)]

def weighted_median(v,w,fallback):
    order=np.argsort(v,axis=0,kind='stable');v=np.take_along_axis(v,order,axis=0);w=np.take_along_axis(np.broadcast_to(w,v.shape),order,axis=0)
    total=w.sum(0);i=(w.cumsum(0)<.5*total).sum(0).clip(0,len(v)-1)
    return np.where(total>0,np.take_along_axis(v,i[None],axis=0)[0],fallback)

def factory(ns,original,mode):
    def calculate(o,sha):
        q33,*_=original(o,sha)
        support=q33;mass=np.ones_like(q33)
        if mode=='E10_mixture':
            parts=[];masses=[];bar=np.zeros_like(q33)
            for kind,family,transform,weight in SPECS:
                directory={'toto':replay.R64,'beta':replay.R64,'base':replay.R48,'gpu':replay.R60}[kind]
                q,l=replay.quantile(directory,family,transform,o,sha)
                raw=np.stack([ns['at_quantile'](q,l,u) for u in np.linspace(.1,.9,33)])
                parts.append(np.maximum(raw,1.));masses.append(np.full((33,1,1),weight/33));bar+=weight*raw
            np.testing.assert_allclose(np.maximum(bar,1.),q33,atol=1e-7,rtol=1e-12)
            support=np.concatenate(parts);mass=np.concatenate(masses)
        low=3e5 if mode=='E07_mask300' else 2.6e5
        high=1e6 if mode=='E08_mask1m' else 8.8e5
        floor=1. if mode=='E09_inverse' else 1e4
        all_w=mass/np.maximum(support,floor)
        low_w=np.where(support>=low,mass/np.maximum(support,low),0.)
        high_w=np.where(support>=high,mass/np.maximum(support,high),0.)
        return q33,weighted_median(support,all_w,q33[8]),weighted_median(support,low_w,np.maximum(q33[8],3e5)),weighted_median(support,high_w,np.maximum(q33[12],1e6))
    return calculate

def main():
    resultpath=OUT/'results.json'
    if resultpath.exists():raise FileExistsError(resultpath)
    assert (OUT/'PREDECLARED.json').exists()
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    cases=truth_cases();ns=replay.namespace();original=ns['build_14model_33q_bayes']
    controls={};treatments={m:{} for m in MODES};packed={}
    with np.load(HERE/'wiring_predictions.npz',allow_pickle=False) as bank:
        expected_control={o:bank[f'{o}_correct'].copy() for o in ORIGINS}
    for o in ORIGINS:
        n=o-290;prefix=np.full((o,30),np.nan);prefix[290:]=frame.iloc[:n].to_numpy(float)
        sha=next(x['sha256'] for x in read(ROOT/replay.R48/'plan.json')['origins'] if x['origin']==o)
        args=dict(y_prefix=prefix,o=o,sha_o=sha,timestamps=frame.index[n:n+289],
                  r78=prediction('round78_cell30_diurnal_four_zone_20261104',o,'c30_diurnal_grand_pareto'),
                  ref=prediction(replay.R48,o,'R45_style_causal_rebuild'),r56=prediction('round56_cell30_fourier_regime_hybrid_20261104',o,'fourier_r54_bridge'),
                  r60=prediction(replay.R60,o,'gpu_gated_pareto'),r61=prediction(replay.R61,o,'cal_gpu_pareto_25'),
                  r64_br=prediction(replay.R64,o,'toto2_r56_bridge'),r65_g61=prediction(replay.R65,o,'grand_pareto_br_g61'),
                  emp=replay.empirical_weekday(prefix[290:],np.arange(290,o),o))
        name='c30_r81_eight_phase_ultra_mae_rmse'
        ns['build_14model_33q_bayes']=original
        controls[o]=ns['build_r81_for_origin'](**args)[name]
        np.testing.assert_allclose(controls[o],expected_control[o],atol=1e-8,rtol=1e-13)
        packed[f'{o}_control']=controls[o]
        for mode in MODES:
            ns['build_14model_33q_bayes']=factory(ns,original,mode)
            treatments[mode][o]=ns['build_r81_for_origin'](**args)[name]
            packed[f'{o}_{mode}']=treatments[mode][o]
        print('Completed four frozen decision contrasts',o,flush=True)
    result={'origins':ORIGINS,'control_reproduced':True,'experiments':{},'accepted_upgrades':0,'official_submissions':0,'sunday_loaded':False}
    parents={n:{o:prediction(d,o,k) for o in ORIGINS} for n,(d,k) in {
        'R65':(replay.R65,'causal_selected'),'R81':(replay.R81,'c30_r81_eight_phase_ultra_mae_rmse')}.items()}
    for mode,p in treatments.items():
        change=comparison(cases,controls,p)
        delta={o:p[o]-controls[o] for o in ORIGINS}
        stress={n:comparison(cases,parent,{o:np.maximum(parent[o]+delta[o],1.) for o in ORIGINS}) for n,parent in parents.items()}
        result['experiments'][mode]={'paired':change,'cross_parent_additive_delta':stress,'accepted':False}
        print(mode,change['pooled']['gain_pct'],flush=True)
    write(resultpath,result);np.savez_compressed(OUT/'predictions.npz',**packed)

if __name__=='__main__':main()
