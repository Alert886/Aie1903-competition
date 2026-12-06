"""Use causally visible labels instead of discarding incomplete forecast packets."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch05'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
import train_risk as t
from signed_teacher import fit
from common import *
import pandas as pd
import lightgbm as lgb

OUT=Path(__file__).resolve().parent

def visible_rows(origin):
    chosen={}
    for s in (336,625,861,1150,1439):
        if s<origin:
            for h in range(min(289,origin-s)):chosen[s+h]=(s,h)
    groups={}
    for target,(s,h) in sorted(chosen.items()):
        assert target<origin and target==s+h and target>=336
        groups.setdefault(s,[]).append(h)
    assert len(chosen)==sum(len(v) for v in groups.values())
    return groups

def teachers(o,frame):
    groups=visible_rows(o);xx=[];yy=[];pp=[]
    for s,rows in groups.items():
        xx.append(t.features(s,frame)['native21'][rows].reshape(-1,32))
        yy.append(t.truth(s,frame)[rows].ravel());pp.append(t.load_base(s)[rows].ravel())
    x=np.concatenate(xx);y=np.concatenate(yy);p=np.concatenate(pp);residual=(y-p)/1e6
    cap=float(np.clip(np.quantile(abs(y-p)/np.maximum(p,1),.75),.02,.15));base=t.load_base(o)
    now=t.features(o,frame)['native21'].reshape(-1,32);heads=[]
    for name,objective,weight in [('mae','regression_l1',np.ones(len(y))),('rmse','regression',np.ones(len(y))),
            ('mape','regression_l1',1/y),('m3','regression_l1',(y>=3e5)/y),('m1','regression_l1',(y>=1e6)/y)]:
        keep=weight>0;weight=weight[keep]/weight[keep].mean()
        model=lgb.train({'objective':objective,'learning_rate':.04,'num_leaves':7,'max_depth':3,'min_data_in_leaf':256,
            'lambda_l2':20.,'seed':1903,'deterministic':True,'force_col_wise':True,'num_threads':4,'verbosity':-1},
            lgb.Dataset(x[keep],label=residual[keep],weight=weight),num_boost_round=60)
        delta=model.predict(now,num_threads=4).reshape(289,30)*1e6;heads.append(np.clip(delta,-cap*base,cap*base))
        folder=OUT/'trained'/str(o);folder.mkdir(parents=True,exist_ok=True);(folder/(name+'.txt')).write_text(model.model_to_string(),encoding='utf-8')
    meta={'origin':o,'forecast_rows_used':{str(s):{'first_h':min(h),'last_h':max(h),'count':len(h)} for s,h in groups.items()},
          'max_training_label':max(s+max(h) for s,h in groups.items()),'unique_target_times':sum(map(len,groups.values())),
          'training_points':len(y),'cap_fraction':cap,'duplicate_target_rows':0,'new_sunday_access':False}
    assert meta['max_training_label']<o
    return np.stack(heads,-1),meta

def main():
    path=OUT/'selection.json'
    if path.exists():raise FileExistsError(path)
    assert (OUT/'PREDECLARED.json').exists()
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    bank={};meta={};packed={}
    for o in t.FIT:
        bank[o],meta[str(o)]=teachers(o,frame);packed[str(o)]=bank[o]
        print('Causal visible-label teacher',o,meta[str(o)],flush=True)
    result=fit(frame,bank);eligible=bool(result['success'] and result['min_fit_gain_pct']>=.1)
    selection={'fit':result,'eligible_before1439':eligible,'selection_frozen':True,'training':meta,'official_submission':False}
    write(path,selection);np.savez_compressed(OUT/'fit_heads.npz',**packed)
    print('Visible-label FIT',result,flush=True)
    if not eligible:
        write(OUT/'results.json',{'selection':selection,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
        return
    banklate,late_meta=teachers(1439,frame);weights=np.array(result['signed_weights']);cases=truth_cases();base={};candidate={};forecasts={}
    for o in ORIGINS:
        base[o]=t.load_base(o);candidate[o]=base[o]+(banklate if o==1439 else bank[o])@weights;forecasts[str(o)]=candidate[o]
    delta={o:candidate[o]-base[o] for o in ORIGINS};parents={n:{o:prediction(d,o,k) for o in ORIGINS} for n,d,k in [
       ('R65','round65_cell30_seven_family_grand_pareto_20261104','causal_selected'),
       ('R81','round81_cell30_eight_phase_harmonic_bayes_20261104','c30_r81_eight_phase_ultra_mae_rmse')]}
    transfers={n:comparison(cases,p,{o:np.maximum(p[o]+delta[o],1.) for o in ORIGINS}) for n,p in parents.items()}
    own=comparison(cases,base,candidate)
    gate=bool(own['original_per_window_001pct_gate'] and all(min(r['pooled']['gain_pct'].values())>=-1e-10
        and all(min(v['gain_pct'].values())>=-1e-10 for v in r['windows'].values()) for r in transfers.values()))
    write(OUT/'results.json',{'selection':selection,'late1439_built_or_scored':True,'late_teacher':late_meta,'own_parent':own,
       'transfers':transfers,'performance_gate_pass':gate,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'predictions.npz',**forecasts)
    print('Postfreeze pooled',own['pooled']['gain_pct'],flush=True);print('Postfreeze1439',own['windows']['1439']['gain_pct'],flush=True)

if __name__=='__main__':main()
