"""Recover frozen Substantial outputs and isolate native tail support values."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch01'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch02'))
import replay_r81 as replay
import risk_experiment as risk
from preflight import functions
from common import *
import pandas as pd

OUT=Path(__file__).resolve().parent
CACHE=Path(r'C:\Users\poror\AppData\Local\Temp\aie1903-substantial-replay-20261112\extracted')

def substantial(cases):
    manifest=read(CACHE/'manifest.json')
    members=[p for p in CACHE.rglob('*') if p.is_file() and p.relative_to(CACHE).as_posix() in manifest]
    for p in members:
        entry=manifest[p.relative_to(CACHE).as_posix()]
        assert p.stat().st_size==entry['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256']
    ns={'np':np,'Path':Path,'H':289,'ORIGINS':(336,625,861,1150,1439,1728),
        'METHODS':('raw_risk','log_joint','raw_long','raw_risk_absolute'),'read':read,
        'LEVELS':np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])}
    functions(CACHE/'research_sources/substantial_model.py',['predict'],ns)
    preds={}
    for o in (*ORIGINS,1728):
        p=ns['predict'](CACHE,o)
        np.testing.assert_allclose(p,np.load(CACHE/f'origins/{o}/expected_prediction.npy',allow_pickle=False),rtol=1e-12,atol=1e-7)
        if o in ORIGINS:preds[o]=p
        else:
            official=pd.read_csv(ROADMAP.parent/'guarded_affine_weekday_20261109/references/inputs/CELL30_SUBSTANTIAL_RESEARCH.csv',index_col=0)
            np.testing.assert_allclose(p,official.to_numpy(float),atol=1e-7,rtol=1e-12)
    result={'extracted_manifest_members_verified':len(members),'saved_predictions_reproduced':True,'formal_reference_file_reproduced':True,
        'raw_training_csv_extracted_or_read':False,'metrics':{},'comparisons':{}}
    y=np.concatenate([cases[o]['y'] for o in ORIGINS]);result['metrics']=keyed(scores(y,np.concatenate([preds[o] for o in ORIGINS])))
    for n,d,k in [('R65',replay.R65,'causal_selected'),('R81',replay.R81,'c30_r81_eight_phase_ultra_mae_rmse')]:
        result['comparisons'][n]=comparison(cases,{o:prediction(d,o,k) for o in ORIGINS},preds)
    return result,preds

def factory(ns,original,full):
    u=np.r_[.01,.05,np.linspace(.1,.9,33),.95,.99]
    mass0=np.diff(np.r_[0.,(u[:-1]+u[1:])/2,1.])
    assert np.isclose(mass0.sum(),1)
    def calculate(o,sha):
        q33,*_=original(o,sha);parts=[];masses=[]
        for kind,family,transform,weight in risk.SPECS:
            directory={'toto':replay.R64,'beta':replay.R64,'base':replay.R48,'gpu':replay.R60}[kind]
            q,l=replay.quantile(directory,family,transform,o,sha)
            use=np.clip(u,l[0] if full else max(.1,l[0]),l[-1] if full else min(.9,l[-1]))
            parts.append(np.maximum(np.stack([ns['at_quantile'](q,l,a) for a in use]),1.))
            masses.append((weight*mass0)[:,None,None])
        v=np.concatenate(parts);m=np.concatenate(masses)
        inv=m/np.maximum(v,1e4)
        m3=np.where(v>=2.6e5,m/np.maximum(v,2.6e5),0)
        m1=np.where(v>=8.8e5,m/np.maximum(v,8.8e5),0)
        return q33,risk.weighted_median(v,inv,q33[8]),risk.weighted_median(v,m3,np.maximum(q33[8],3e5)),risk.weighted_median(v,m1,np.maximum(q33[12],1e6))
    return calculate

def main():
    path=OUT/'results.json'
    if path.exists():raise FileExistsError(path)
    assert (OUT/'PREDECLARED.json').exists()
    cases=truth_cases();sr,sp=substantial(cases)
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    ns=replay.namespace();original=ns['build_14model_33q_bayes'];control={};treated={};packed={}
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
        ns['build_14model_33q_bayes']=factory(ns,original,False);control[o]=ns['build_r81_for_origin'](**args)[name]
        ns['build_14model_33q_bayes']=factory(ns,original,True);treated[o]=ns['build_r81_for_origin'](**args)[name]
        packed.update({f'{o}_clamped':control[o],f'{o}_native':treated[o],f'{o}_substantial':sp[o]})
        print('Native-tail matched comparison',o,flush=True)
    shift={o:treated[o]-control[o] for o in ORIGINS}
    transfer={n:comparison(cases,p,{o:np.maximum(p[o]+shift[o],1.) for o in ORIGINS}) for n,p in {
       'R65':{o:prediction(replay.R65,o,'causal_selected') for o in ORIGINS},
       'R81':{o:prediction(replay.R81,o,'c30_r81_eight_phase_ultra_mae_rmse') for o in ORIGINS}}.items()}
    result={'E05_substantial':sr,'E11_native_vs_clamped':comparison(cases,control,treated),
            'E11_cross_parent_additive_delta':transfer,'accepted_upgrades':0,'official_submissions':0,'sunday_loaded':False,
            'legacy_inheritance':'Unchanged old parents/LoRA forecasts; not new Sunday-free teachers.'}
    write(path,result);np.savez_compressed(OUT/'predictions.npz',**packed)
    print('Substantial historical scores:',sr['metrics'])
    print('Native-tail paired gains:',result['E11_native_vs_clamped']['pooled']['gain_pct'])

if __name__=='__main__':main()
