"""Explicitly reopen Sunday for development at the user's request.

Existing archived evaluations remain untouched. Replay R42 weekday-fitted
gates on R41 midnight expert inputs before comparing. Sunday-selected scores
are resubstitution scores, not independent validation or Saturday estimates.
"""
import itertools
import numpy as np
import pandas as pd
from round33_protocol import ROOT,METRICS,metrics,write,read
from round41_fit import at_quantile
from round42_midrange import design,flow_scores
from round42_distribution import distribution_design

OLD=ROOT.parent/'round41_cell30_sunday_holdout_20261103'
R42=ROOT.parent/'round42_cell30_midrange_20261104'
OUT=ROOT.parent/'round43_cell30_sunday_development_20261104'

def history_features(y,at):
    phase=np.arange(len(y))%288;high=[];mid=[];q75=[]
    for c in np.arange(at,at+289)%288:
        a=y[phase==c];assert len(a)>0
        high.append((a>=1e6).mean(0));mid.append(((a>=3e5)&(a<1e6)).mean(0));q75.append(np.quantile(a,.75,axis=0))
    return np.stack(mid),np.stack(high),np.stack(q75)

def get_inputs(at):
    y=pd.read_csv(OLD/'weekday_train.csv').iloc[:,1:].to_numpy(float)
    if at==1440:
        t=np.load(OLD/'frozen/timestral_raw_median/prediction_1440.npy')
        l=np.load(OLD/'frozen/lstm_simple/prediction_1440.npy')
        q=np.load(OLD/'foundation/timestral/raw/1440/quantiles.npy');meta=read(OLD/'foundation/timestral/raw/1440/complete.json')
    else:
        assert at==1438
        t=np.load(R42/'predictions/Timestral/prediction_1438.npy');l=np.load(R42/'predictions/pure_LSTM/prediction_1438.npy')
        q=np.load(R42/'experts/timestral/1438/quantiles.npy');meta=read(R42/'experts/timestral/1438/complete.json')
    return t,l,q,np.array(meta['levels']),history_features(y,at)

def features(pack,method):
    t,l,q,levels,(hm,hh,h75)=pack
    if method.startswith('distribution_'):return distribution_design(t,l,q,levels,hm,hh,method)
    return design(t,l,at_quantile(q,levels,.75),h75,method)

def select_config(y,reference,candidates):
    base=metrics(y,reference);bf=flow_scores(y,reference);qualified=[]
    for name,p in candidates.items():
        v=metrics(y,p);f=flow_scores(y,p)
        if (v<base-1e-8).sum()>=4 and np.all(v[:2]<=base[:2]+1e-8) and f['high_MAE']<=bf['high_MAE']+1e-8 and f['high_RMSE']<=bf['high_RMSE']+1e-8 and f['middle_MAE']<bf['middle_MAE']-1e-8:
            qualified.append((float(np.mean(v/base)),name))
    return min(qualified)[1] if qualified else 'Timestral',len(qualified)

def main():
    assert not (OUT/'results.json').exists(),'Read the saved development scores instead of silently retuning.'
    specs={f'{method}_a{a}_b{b}':dict(method=method,alpha=a,beta=b)
        for method,a,b in itertools.product(('distribution_gate','distribution_history'),(0.,.25,.5),(0.,.5,1.))}
    write(OUT/'plan.json',dict(role_change='User explicitly requests Sunday-based tuning on 2026-11-04; Sunday is now a development set',
        expert_training='Unchanged weekday-only weights; no Sunday gradient training',
        alignment='R41 midnight input and first288 slots for every Sunday comparison. Final contest inference is separately at1438/23:50.',
        old_model_comparison='R41 scores replayed; R42 weekday-fitted gate coefficients replayed on the exact same midnight expert inputs',
        grid=specs,selection='>=4 metrics improve over Timestral; global/high MAE and RMSE do not regress; middle MAE improves; then lowest mean relative five errors',
        internal_check='four leave-six-hours-out selections from the same fixed grid; same-day dependence remains, not independent days',
        limitations='Reverse-time same-clock transfer. One Sunday is not Saturday; selected-on-Sunday score is optimistic.',submission=False))
    pack=get_inputs(1440);t,l=pack[:2]
    pool={'Timestral':t,'pure_LSTM':l,'half_mix':.5*(t+l)};kinds={k:'fixed_existing' for k in pool}
    for name in ('early_dual_foundation','R30_style_weekday_refit','R36_style_weekday_refit','R38_style_rmse_mape_high','R38_style_relative_three'):
        pool[name]=np.load(OLD/f'frozen/{name}/prediction_1440.npy');kinds[name]='R41_archived_core_or_structural_control'
    for stage,folder in [('A',R42),('B',R42/'distribution_followup'),('C',R42/'mean_objective_followup')]:
        record=read(folder/'models.json')
        names={key.rsplit('_',1)[0] for key in record if key.endswith('_1438')}
        for method in sorted(names):
            d=features(pack,method);p=t.copy()
            for group in record[f'{method}_1438']['groups']:
                cells=group['excluded_cells'];p[:,cells]+=1e6*(d[:,cells]@group['model']['weights'])
            name=f'R42{stage}_{method}';pool[name]=p;kinds[name]='weekday_fitted_gate_replayed_at_midnight'
    candidate={}
    for name,cfg in specs.items():
        d=features(pack,cfg['method']);candidate[name]=t+1e6*(d@np.array([cfg['alpha'],cfg['beta']]))
        assert np.max(abs(candidate[name]-t)/np.maximum(t,1))<=.10000001
    # Only now load Sunday labels; all candidate formulas already fixed above.
    frame=pd.read_csv(OLD/'sunday_validation_ONLY.csv');y=frame.iloc[:,1:].to_numpy(float)
    assert y.shape==(288,30)
    dates=pd.to_datetime(frame.iloc[:,0]);assert dates.iloc[0]==pd.Timestamp('2024-12-01') and dates.iloc[-1]==pd.Timestamp('2024-12-01 23:55')
    rows=[];screen=[]
    for name,p in pool.items():rows.append(dict(model=name,kind=kinds[name],**dict(zip(METRICS,metrics(y,p[:288]))),**flow_scores(y,p[:288])))
    # Verify identical clock alignment reproduces the previously published baseline.
    archived=read(OLD/'evaluation/results.json')['scores']
    ref=next(r for r in archived if r['model']=='timestral_raw_median')
    np.testing.assert_allclose(metrics(y,t[:288]),[ref[k] for k in METRICS],rtol=1e-12)
    for name,p in candidate.items():screen.append(dict(model=name,**specs[name],**dict(zip(METRICS,metrics(y,p[:288]))),**flow_scores(y,p[:288])))
    selected,n=select_config(y,t[:288],{name:p[:288] for name,p in candidate.items()})
    chosen=t if selected=='Timestral' else candidate[selected]
    rows.append(dict(model='Sunday_selected_apparent',kind='tuned_and_scored_on_same_Sunday',**dict(zip(METRICS,metrics(y,chosen[:288]))),**flow_scores(y,chosen[:288])))
    crossfit=np.empty_like(y);folds=[]
    for k in range(4):
        hold=np.zeros(288,bool);hold[k*72:(k+1)*72]=True
        name,count=select_config(y[~hold],t[:288][~hold],{name:p[:288][~hold] for name,p in candidate.items()})
        p=t if name=='Timestral' else candidate[name];crossfit[hold]=p[:288][hold]
        folds.append(dict(start_hour=k*6,end_hour=(k+1)*6,selected=name,qualified_training_configs=count,
            scores=dict(zip(METRICS,metrics(y[hold],p[:288][hold]))),reference=dict(zip(METRICS,metrics(y[hold],t[:288][hold])))))
    rows.append(dict(model='Sunday_six_hour_crossfit',kind='same_day_block_crossfit_not_independent_weekend',**dict(zip(METRICS,metrics(y,crossfit))),**flow_scores(y,crossfit)))
    pd.DataFrame(rows).to_csv(OUT/'sunday_comparison.csv',index=False);pd.DataFrame(screen).to_csv(OUT/'sunday_search.csv',index=False)
    np.save(OUT/'sunday_selected_prediction.npy',chosen[:288]);np.save(OUT/'sunday_crossfit_prediction.npy',crossfit)
    final=get_inputs(1438);fp=final[0]
    if selected!='Timestral':
        cfg=specs[selected];fp=fp+1e6*(features(final,cfg['method'])@np.array([cfg['alpha'],cfg['beta']]))
    template=pd.read_csv(ROOT/'data/cell30/cell_30_test.csv')
    assert template.shape==(289,31) and str(template.iloc[0,0])=='2024-12-06 23:50:00'
    export=pd.DataFrame(fp,columns=template.columns[1:]);export.insert(0,template.columns[0],template.iloc[:,0])
    assert np.isfinite(fp).all() and (fp>=0).all()
    export_name='cell30_R43_FALLBACK_TIMESTRAL.csv' if selected=='Timestral' else 'cell30_R43_SUNDAY_TUNED_RESEARCH.csv'
    export.to_csv(OUT/export_name,index=False,float_format='%.10f')
    replay=pd.read_csv(OUT/export_name)
    np.testing.assert_allclose(replay.iloc[:,1:].to_numpy(float),fp,rtol=1e-12,atol=1e-8)
    write(OUT/'results.json',dict(selected=selected,qualified_configs=n,selected_config=specs.get(selected),rows=rows,block_crossfit=folds,
        sunday_now_development=True,official_submission=False,independent_weekend_validation=False,
        prior_reports_unchanged=True,contest_export=export_name))
    print(pd.DataFrame(rows).to_string(index=False));print('SELECTED',selected,'QUALIFIED',n)

if __name__=='__main__':main()
