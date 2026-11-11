"""Conditional rank mass, with the same global calibration prior and support."""
import sys,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
import signed_teacher as prior
from common import *
import pandas as pd
import lightgbm as lgb

OUT=Path(__file__).resolve().parent

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def heads(o,frame,grid,marginal,ids,first):
    groups=grid.visible.visible_rows(o);xx=[]
    for s,rows in groups.items():
        assert s+max(rows)<o
        xx.append(grid.features(s,frame,ids,first,'membership')[rows].reshape(-1,37))
    x=np.concatenate(xx);n=len(x);query=grid.features(o,frame,ids,first,'membership').reshape(-1,37)
    supports=[];masses=[];metadata=[]
    for name in prior.t.METHODS:
        bins=[]
        for s,rows in groups.items():
            q=marginal.quantiles(s,name)[:,rows];y=prior.t.truth(s,frame)[rows]
            bins.append((y[None]>(q[:-1]+q[1:])/2).sum(0).ravel())
        labels=np.concatenate(bins);assert labels.shape==(n,) and labels.min()>=0 and labels.max()<=20
        model=lgb.train({'objective':'multiclass','num_class':21,'learning_rate':.04,'num_leaves':7,'max_depth':3,
            'min_data_in_leaf':256,'lambda_l2':20.,'seed':1903,'deterministic':True,'force_col_wise':True,'num_threads':4,'verbosity':-1},
            lgb.Dataset(x,label=labels),num_boost_round=60)
        probabilities=model.predict(query,num_threads=4).T.reshape(21,289,30)
        assert np.isfinite(probabilities).all() and probabilities.min()>=0
        np.testing.assert_allclose(probabilities.sum(0),1.,rtol=1e-12,atol=1e-12)
        mass=(n*probabilities+8670*prior.t.MASS)/(n+8670)
        supports.append(marginal.quantiles(o,name));masses.append(mass/4)
        folder=OUT/'trained'/str(o);folder.mkdir(parents=True,exist_ok=True);(folder/f'{name}.txt').write_text(model.model_to_string(),encoding='utf-8')
        metadata.append({'teacher':name,'training_bin_counts':np.bincount(labels,minlength=21).tolist(),
            'mass_min':float(mass.min()),'mass_max':float(mass.max()),'query_points':len(query)})
    support=np.concatenate(supports);w=np.concatenate(masses);base=prior.t.load_base(o)
    np.testing.assert_allclose(w.sum(0),1.,rtol=1e-12,atol=1e-12)
    inverse=w/np.maximum(support,1.)
    actions=[marginal.weighted_median(support,w,base),(support*w).sum(0),
        *[marginal.weighted_median(support,inverse*m,base) for m in (support>0,support>=3e5,support>=1e6)]]
    values=np.stack(actions,-1);assert np.isfinite(values).all() and values.min()>=0
    return np.clip(values-base[...,None],-.15*base[...,None],.15*base[...,None]),{
        'origin':o,'training_points':n,'actual_origins':list(groups),'max_training_label':max(s+max(rows) for s,rows in groups.items()),
        'pseudo_count':8670,'conditional_query_probabilities_not_validated_confidence':True,'no_new_sunday_access':True,'teachers':metadata}

def main():
    dest=OUT/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert (OUT/'PREDECLARED.json').exists()
    grid=module('conditional_grid',OUT.parent/'batch16/run.py');marginal=module('fixed_marginal',OUT.parent/'batch14/run.py')
    source=grid.ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert grid.sha(source)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    ids,first,receipt=grid.mapping(frame);write(OUT/'input_receipt.json',receipt)
    bank={};metadata={}
    for o in (861,1150):
        bank[o],metadata[str(o)]=heads(o,frame,grid,marginal,ids,first)
        print('Completed conditional probability models',o,flush=True)
    fit=prior.fit(frame,bank);control=read(OUT.parent/'batch14/selection.json')['arms']['prefix_calibrated'];increment=fit['min_fit_gain_pct']-control['min_fit_gain_pct']
    eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    write(dest,{'conditional':fit,'frozen_global_control':control,'minimum_FIT_increment_pp':increment,'eligible_before1439':eligible,
        'training':metadata,'selection_frozen':True,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'fit_heads.npz',**{str(o):v for o,v in bank.items()})
    print({'minFIT_gain_pct':fit['min_fit_gain_pct'],'global_increment_pp':increment,'eligible_before1439':eligible},flush=True)
    if not eligible:return
    # Saved selection is immutable before the first late reconstruction/score.
    late,late_meta=heads(1439,frame,grid,marginal,ids,first);weights=np.array(fit['signed_weights']);base={o:prior.t.load_base(o) for o in ORIGINS}
    delta={o:(late if o==1439 else bank[o])@weights for o in ORIGINS};cases=truth_cases()
    own=comparison(cases,base,{o:base[o]+delta[o] for o in ORIGINS});transfers={}
    for name,directory,key in [('R65','round65_cell30_seven_family_grand_pareto_20261104','causal_selected'),
            ('R81','round81_cell30_eight_phase_harmonic_bayes_20261104','c30_r81_eight_phase_ultra_mae_rmse')]:
        parent={o:prediction(directory,o,key) for o in ORIGINS}
        transfers[name]=comparison(cases,parent,{o:np.maximum(parent[o]+delta[o],1.) for o in ORIGINS})
    gate=bool(own['original_per_window_001pct_gate'] and min(own['pooled']['gain_pct'].values())>0 and
        all(min(r['pooled']['gain_pct'].values())>=-1e-10 and all(min(v['gain_pct'].values())>=-1e-10 for v in r['windows'].values()) for r in transfers.values()))
    write(OUT/'results.json',{'late_teacher':late_meta,'own_parent':own,'transfers':transfers,
        'performance_gate_pass':gate,'late1439_built_or_scored':True,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'predictions.npz',**{str(o):base[o]+delta[o] for o in ORIGINS})
    print('Postfreeze',own['windows']['1439']['gain_pct'],'qualified',gate,flush=True)

if __name__=='__main__':main()
