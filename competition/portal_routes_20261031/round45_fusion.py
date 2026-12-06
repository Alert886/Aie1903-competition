"""R44-anchored, five-seed consensus fusion with forecast-only high-flow guards."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT,H,METRICS,metrics,write,read,sha
from round36_robust import inputs,OUT as R36
from round44_export import apply_adapter

R44=ROOT.parent/'round44_cell30_R36_weekend_20261104'
OUT=ROOT.parent/'round45_cell30_consensus_fusion_20261104'
SEEDS=(42,1903,2026,1103,3407)
PRIMARY='protected_consensus_boost'

def fuse(base,anchor,seed_delta,experts,dates,protect=True,force=False):
    assert seed_delta.shape==(5,*base.shape) and experts.shape[:2]==base.shape
    assert anchor.shape==base.shape and np.isfinite(seed_delta).all() and np.isfinite(experts).all()
    assert np.isfinite(base).all() and np.isfinite(anchor).all() and (base>=0).all() and (anchor>=0).all()
    med=np.median(seed_delta,axis=0);mad=np.median(abs(seed_delta-med),axis=0)
    agree=np.where(med>0,(seed_delta>0).sum(0),(seed_delta<0).sum(0))
    strength=np.clip((agree-3)/2,0,1)
    confidence=strength*abs(med)/np.maximum(abs(med)+mad,1.)
    confidence*=med*(anchor-base)>0
    extra=.1*confidence*np.clip(med,-.2*base,.2*base)
    upper=np.quantile(experts,.75,axis=-1);lower=np.quantile(experts,.25,axis=-1)
    high_risk=np.clip((np.maximum(base,upper)-7e5)/6e5,0,1)
    high_support=np.clip((np.minimum(base,lower)-7e5)/6e5,0,1)
    if protect:extra*=np.where(extra<0,1-high_risk,1-high_risk+high_risk*high_support)
    enabled=np.ones(len(base),bool) if force else np.asarray(pd.DatetimeIndex(dates).dayofweek>=5)
    extra*=enabled[:,None];p=anchor+extra
    assert np.isfinite(p).all() and (p>=0).all()
    assert np.max(abs(extra)/np.maximum(base,1e-12))<=.02000001
    np.testing.assert_array_equal(p[~enabled],anchor[~enabled])
    return p,dict(confidence=confidence,high_risk=high_risk,high_support=high_support,extra=extra,agreement=agree)

def get_members(o):
    equal=[];weekend=[]
    for seed in SEEDS:
        root=R44 if seed in SEEDS[:3] else OUT
        for mode,result in [('equal',equal),('weekend',weekend)]:
            path=root/f'gpu/runs/{o}/s{seed}/{mode}'
            m=read(path/'complete.json');assert m['reload_equal'] and m['future_mutation_equal'] and m['frozen_encoder_equal'] and m['last_training_label']<o
            result.append(np.load(path/'prediction.npy'))
    return np.stack(equal),np.stack(weekend)

def main():
    assert not (OUT/'delivery.json').exists(),'Do not overwrite completed research/submission artifacts.'
    plan=read(OUT/'plan.json');assert plan['primary']==PRIMARY
    official=read(OUT/'official_feedback.json')
    assert sha(R44/'cell30_R44_R36_WEEKEND_ADAPTED.csv')==official['file_sha256']
    train=pd.read_csv(ROOT/'data/cell30/cell_30_train.csv');y=train.iloc[:,1:].to_numpy(float)
    template=pd.read_csv(ROOT/'data/cell30/cell_30_test.csv')
    dates=pd.date_range(pd.to_datetime(train.iloc[0,0]),periods=1728+H,freq='5min')
    _,_,experts=inputs();results={};diagnostics={};stats=[]
    for o in (1439,1728):
        b=np.load(R36/f'flow_worst_day/prediction_{o}.npy');equal,weekend=get_members(o)
        force=o==1439
        anchor=apply_adapter(b,equal[:3].mean(0),weekend[:3].mean(0),dates[o:o+H],force)
        if o==1728:np.testing.assert_array_equal(anchor,np.load(R44/'final_prediction.npy'))
        pool={'R44':anchor,'five_seed_reestimate':apply_adapter(b,equal.mean(0),weekend.mean(0),dates[o:o+H],force)}
        for name,protect in [('consensus_boost',False),(PRIMARY,True)]:
            pool[name],diagnostics[o,name]=fuse(b,anchor,weekend-equal,experts[o],dates[o:o+H],protect,force)
        for name,p in pool.items():
            path=OUT/'predictions'/name;path.mkdir(parents=True,exist_ok=True);np.save(path/f'prediction_{o}.npy',p)
            d=p-anchor;stats.append(dict(origin=o,model=name,mean_absolute_change=float(abs(d).mean()),max_absolute_change=float(abs(d).max()),changed_points=int((abs(d)>1e-8).sum())))
        results[o]=pool
    rows=[dict(model=n,**dict(zip(METRICS,metrics(y[1439:1728],p)))) for n,p in results[1439].items()]
    pd.DataFrame(rows).to_csv(OUT/'friday_forced_weekend_STRESS_ONLY.csv',index=False)
    pd.DataFrame(stats).to_csv(OUT/'prediction_changes.csv',index=False)
    primary=results[1728][PRIMARY];anchor=results[1728]['R44'];b=np.load(R36/'flow_worst_day/prediction_1728.npy')
    np.testing.assert_array_equal(primary[:2],anchor[:2])
    frame=pd.DataFrame(primary,columns=template.columns[1:]);frame.insert(0,template.columns[0],template.iloc[:,0])
    filename='cell30_R45_R44_CONSENSUS_FUSION.csv';target=OUT/filename
    frame.to_csv(target,index=False,float_format='%.10f');check=pd.read_csv(target)
    assert check.shape==(289,31) and list(check)==list(template) and check.iloc[:,0].equals(template.iloc[:,0])
    np.testing.assert_allclose(check.iloc[:,1:].to_numpy(float),primary,rtol=1e-12,atol=1e-8)
    m=diagnostics[1728,PRIMARY];difference=primary-anchor
    other=results[1728]['consensus_boost']-anchor
    write(OUT/'delivery.json',dict(file=filename,sha256=sha(target),primary=PRIMARY,
        anchor_file='cell30_R44_R36_WEEKEND_ADAPTED.csv',anchor_sha256=official['file_sha256'],
        anchor_official=official['R44'],new_official_scores=None,
        seeds=list(SEEDS),extra_base_training_runs=4,extra_adapted_heads=8,
        modified_weekend_points=int((abs(difference[2:])>1e-8).sum()),weekend_points=8610,
        mean_absolute_change_from_R44=float(abs(difference).mean()),max_absolute_change_from_R44=float(abs(difference).max()),
        max_relative_increment_vs_R36=float((abs(difference)/np.maximum(b,1e-12)).max()),
        fully_suppressed_increment_points=int(((abs(other)>1e-8)&(abs(difference)<=1e-8)).sum()),
        friday_rows_unchanged=True,all_finite_nonnegative=True,csv_reload_equal=True,
        primary_fixed_before_scores=True,official_scores_used_as_training_labels=False,sunday_is_training=True,
        independent_weekend_validation=False,automatic_submission=False))
    # Train and stress evidence are kept separate from official metrics.
    write(OUT/'evaluation.json',dict(friday_forced_weekend_stress=rows,stress_is_not_weekend_validation=True,
        known_history_R36_high_bias=[-407699.226401671,-340975.8960807563,-397009.8814182019],
        direction='negative increments suppressed when forecast ensemble indicates likely high traffic; probabilities are not calibrated',
        sunday_training_scores_not_reported_as_validation=True))
    print(pd.DataFrame(rows).to_string(index=False))
    print('DELIVERED',target,'CHANGED',int((abs(difference)>1e-8).sum()),'MEAN_ABS',float(abs(difference).mean()),flush=True)

if __name__=='__main__':main()
