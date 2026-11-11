"""Known membership of frozen Grid forecasts supplies new causal covariates."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch07'))
import signed_teacher as prior
import visible_training as visible
from common import *
import pandas as pd
import lightgbm as lgb

OUT=Path(__file__).resolve().parent
GRID=ROOT/'track_grid273/rounds/weighted_r70_20261109/inputs'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def mapping(frame):
    path=GRID/'input/data/grid_cell_membership.csv';membership=pd.read_csv(path)
    empty=GRID/'input/data/grid_test.csv';template=pd.read_csv(empty,index_col=0)
    assert template.shape==(289,273) and template.isna().all().all()
    assert membership.shape==(273,3) and membership.grid_id.is_unique
    assert set(membership.grid_id)==set(template.columns) and set(membership.cell_id)==set(frame.columns)
    indexed=membership.set_index('grid_id').loc[template.columns]
    ids=[np.flatnonzero(indexed.cell_id.to_numpy()==cell) for cell in frame.columns]
    assert all(len(x)>0 for x in ids) and sum(map(len,ids))==273
    first=pd.Timestamp(template.index[0])-pd.Timedelta(minutes=1728*5)
    receipt={'membership_sha256':sha(path),'empty_grid_template_sha256':sha(empty),'indices_by_cell':dict(zip(frame.columns,[x.tolist() for x in ids])),
        'grid_time_zero':str(first),'no_grid_truth_read':True,'cached_forecast_legacy_inheritance':True}
    return ids,first,receipt

def features(o,frame,ids,first,arm):
    p=prior.t.load_base(o);native=prior.t.features(o,frame)['native21']
    if arm=='matched':extra=np.zeros((289,30,5))
    else:
        path=GRID/f'rebuilt/predictions/{o}/grand_pareto_5m.npy';g=np.load(path,allow_pickle=False)
        assert g.shape==(289,273) and np.isfinite(g).all() and (g>=0).all()
        assert pd.Timestamp(frame.index[o-290])==first+pd.Timedelta(minutes=o*5)
        extra=np.empty((289,30,5))
        for j,index in enumerate(ids):
            child=g[:,index];total=child.sum(1);peak=child.max(1)
            extra[:,j]=np.stack([np.log1p(total)-np.log1p(p[:,j]),np.log1p(peak)-np.log1p(p[:,j]),
                child.std(1)/np.maximum(total,1),total/np.maximum(peak*len(index),1),np.full(289,len(index)/10)],axis=-1)
    value=np.concatenate([native,extra],axis=-1)
    assert value.shape==(289,30,37) and np.isfinite(value).all()
    return np.clip(value,-30,30).astype(np.float32)

def teachers(o,frame,ids,first,arm):
    groups=visible.visible_rows(o);xx=[];yy=[];pp=[];hashes={}
    for s,rows in groups.items():
        assert s+max(rows)<o
        xx.append(features(s,frame,ids,first,arm)[rows].reshape(-1,37));yy.append(prior.t.truth(s,frame)[rows].ravel());pp.append(prior.t.load_base(s)[rows].ravel())
        if arm=='membership':hashes[str(s)]=sha(GRID/f'rebuilt/predictions/{s}/grand_pareto_5m.npy')
    x=np.concatenate(xx);y=np.concatenate(yy);p=np.concatenate(pp);residual=(y-p)/1e6
    cap=float(np.clip(np.quantile(abs(y-p)/np.maximum(p,1),.75),.02,.15));base=prior.t.load_base(o)
    query=features(o,frame,ids,first,arm).reshape(-1,37);heads=[]
    if arm=='membership':hashes[str(o)]=sha(GRID/f'rebuilt/predictions/{o}/grand_pareto_5m.npy')
    for name,objective,weight in [('mae','regression_l1',np.ones(len(y))),('rmse','regression',np.ones(len(y))),
            ('mape','regression_l1',1/y),('m3','regression_l1',(y>=3e5)/y),('m1','regression_l1',(y>=1e6)/y)]:
        keep=weight>0;weight=weight[keep]/weight[keep].mean()
        model=lgb.train({'objective':objective,'learning_rate':.04,'num_leaves':7,'max_depth':3,'min_data_in_leaf':256,
            'lambda_l2':20.,'seed':1903,'deterministic':True,'force_col_wise':True,'num_threads':4,'verbosity':-1},
            lgb.Dataset(x[keep],label=residual[keep],weight=weight),num_boost_round=60)
        d=model.predict(query,num_threads=4).reshape(289,30)*1e6;heads.append(np.clip(d,-cap*base,cap*base))
        folder=OUT/'trained'/arm/str(o);folder.mkdir(parents=True,exist_ok=True);(folder/(name+'.txt')).write_text(model.model_to_string(),encoding='utf-8')
    return np.stack(heads,-1),{'origin':o,'arm':arm,'grid_forecast_hashes':hashes,'training_points':len(y),'feature_count':37,'max_training_label':max(s+max(r) for s,r in groups.items()),
        'cap_fraction':cap,'no_new_sunday_access':True,'no_grid_truth_read':True}

def main():
    dest=OUT/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert (OUT/'PREDECLARED.json').exists()
    source=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert sha(source)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    ids,first,receipt=mapping(frame);write(OUT/'input_receipt.json',receipt)
    bank={'matched':{},'membership':{}};metadata={};saved={}
    for arm in bank:
        metadata[arm]={}
        for o in (861,1150):
            bank[arm][o],metadata[arm][str(o)]=teachers(o,frame,ids,first,arm);saved[f'{o}_{arm}']=bank[arm][o]
        print('Completed causalGrid covariate arm',arm,flush=True)
    with np.load(OUT.parent/'batch07/fit_heads.npz',allow_pickle=False) as old:
        fingerprint={str(o):float(np.max(abs(bank['matched'][o]-old[str(o)]))) for o in (861,1150)}
    fit={name:prior.fit(frame,d) for name,d in bank.items()};increment=fit['membership']['min_fit_gain_pct']-fit['matched']['min_fit_gain_pct']
    eligible=[name for name,j in fit.items() if j['success'] and j['min_fit_gain_pct']>=.1 and (name=='matched' or increment>=.01)]
    chosen=max(eligible,key=lambda name:fit[name]['min_fit_gain_pct'],default=None)
    write(dest,{'arms':fit,'membership_increment_pp':increment,'chosen_before1439':chosen,'selection_frozen':True,
        'training':metadata,'matched_vs_batch07_max_abs':fingerprint,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'fit_heads.npz',**saved)
    print({name:{'minFIT_gain_pct':v['min_fit_gain_pct'],'fit_success':v['success']} for name,v in fit.items()},flush=True)
    if chosen is None:return
    late,late_meta=teachers(1439,frame,ids,first,chosen);weights=np.array(fit[chosen]['signed_weights']);base={o:prior.t.load_base(o) for o in ORIGINS}
    delta={o:(late if o==1439 else bank[chosen][o])@weights for o in ORIGINS}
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
