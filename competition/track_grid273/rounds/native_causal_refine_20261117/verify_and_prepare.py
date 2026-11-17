from pathlib import Path
import json,platform
import numpy as np
import pandas as pd
import scipy
from refine import P,OS,H,load,directions,fit,score

def main():
    y,base,native,pack,ch=load();report=json.loads((P/'budget_results.json').read_text())
    warm=json.loads((P/'warmup_results.json').read_text());choices={}
    for n,r in report['results'].items():
        if r['passed_gate']:choices[n]=('budget_predictions.npz',r)
    for n in ['warmup_extended']:
        r=warm['results'][n]
        if r['passed_gate']:choices[n]=('warmup_predictions.npz',r)
    assert choices
    name=max(choices,key=lambda n:min(choices[n][1]['pooled']['gain_latest_pct']))
    filename,result=choices[name];cache=np.load(P/filename);pred={o:cache[f'{name}_{o}'] for o in OS}
    assert name=='budget4_guarded'
    cfg=next(c for c in json.loads((P/'BUDGET_PLAN.json').read_text())['arms'] if c['id']==name)
    frozen=json.loads((P/'budget_frozen_fits.json').read_text())[name]
    bank={o:directions(o,base,native,pack,ch) for o in OS}
    # Actual current1439 fitting repeated. Change all newly unavailable labels and
    # later-origin prediction banks, rather than merely checking a feature flag.
    altered=y.copy();altered[1439-290:]=9.87654321e10
    alteredbank={o:(np.full_like(b,8e9),np.full_like(d,-7e8)) if o>1439 else (b.copy(),d.copy()) for o,(b,d) in bank.items()}
    w_clean,m_clean=fit(1439,y,base,bank,cfg)
    w_changed,m_changed=fit(1439,altered,base,alteredbank,cfg)
    w_saved=np.array(frozen['1439']['deployed_weights'])
    assert np.array_equal(w_clean,w_saved) and np.array_equal(w_changed,w_saved)
    b,d=bank[1439];replayed=b+d@w_clean
    assert np.array_equal(replayed,pred[1439])
    # Exported formal recipe still passes each past-day loss constraint after
    # shrinkage; this is a training check, not new validation.
    formal_w=np.array(frozen['1728']['deployed_weights']);training=[]
    for o in OS[:-1]:
        b,d=bank[o];yy=y[o-290:o-290+H];g=100*(1-score(yy,b+d@formal_w)/score(yy,b))
        assert (g>=-1e-6).all();training.append(g.tolist())
    # Independent recomputation of every historical output and exact five metrics.
    for o in OS:
        b,d=bank[o]
        w=np.array(frozen[str(o)].get('deployed_weights',frozen[str(o)].get('weights')))
        assert np.array_equal(b+d@w,pred[o])
        assert np.isfinite(pred[o]).all() and (pred[o]>=0).all()
        assert np.max(abs(pred[o]-b)/np.maximum(b,1e-12))<=.08
        if o in [861,1150]:assert np.array_equal(pred[o],b)
        else:assert frozen[str(o)]['max_target']==o-1
        if o!=1728:
            met=score(y[o-290:o-290+H],pred[o]);assert np.allclose(met,result[str(o)]['metrics'],rtol=1e-13)
    reference=P.parent/'multifamily_6origin_20261115/exports/grid273_MULTIFAMILY_6ORIGIN_TRI_GUARDED_20261115.csv'
    template=pd.read_csv(reference,float_precision='round_trip')
    assert template.shape==(289,274) and np.array_equal(template.iloc[:,1:].to_numpy(float),base['final_1728'])
    assert not np.array_equal(pred[1728],base['final_1728'])
    prior_transfer=P.parent/'cell30_weight_transfer_20261117/predictions.npz'
    assert not np.array_equal(pred[1728],np.load(prior_transfer)['prediction_1728'])
    selected={'selected':name,'source_config':cfg,'metrics':result,'baseline':'Exact MULTIFAMILY_6ORIGIN_TRI_GUARDED_20261115',
              'deployed_fits':frozen,'active_history_origins':[1439],'unchanged_warmup_origins':[861,1150],
              'historical_performance_gate_passed':True,'official_performance_gate_passed':False,
              'independent_blind_validation':False,'official_score_estimate':None,
              'selection_exposure':'History repeatedly used. Warmup rule and budget refined after diagnostics. This is development evidence, not untouched test data.',
              'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'seed':1903}
    (P/'selected.json').write_text(json.dumps(selected,indent=2),encoding='utf8')
    np.savez_compressed(P/'selected_predictions.npz',**{f'prediction_{o}':v for o,v in pred.items()})
    proof={'status':'passed','actual1439_clean_refit_matches_frozen_weights_and_predictions':True,
           'future_labels_and_later_forecast_mutation_weight_max_diff':float(abs(w_clean-w_changed).max()),
           'new_layer_only':True,'inherited_baseline_fully_reaudited':False,
           'all_historical_metrics_recomputed':True,'formal_weights_each_past_day_gains_pct':training,
           'formal_output_distinct_from_parent_and_failed_transfer':True,
           'formal_max_relative_change':float(np.max(abs(pred[1728]-base['final_1728'])/np.maximum(base['final_1728'],1e-12))),
           'cold_start_ties_explicit':[861,1150],'active_evaluation_dates':1,
           'new_sunday_labels_used':False,'official_feedback_in_fit':False}
    (P/'causality_verification.json').write_text(json.dumps(proof,indent=2),encoding='utf8')
    export=P/'exports';export.mkdir(exist_ok=True)
    rows=[list(template.columns),*[[str(template.iloc[i,0]),*p.tolist()] for i,p in enumerate(pred[1728])]]
    payload={'filename':'grid273_NATIVE_CAUSAL_REFINED_1728_20261117.csv','rows':rows}
    (export/'payload.json').write_text(json.dumps(payload,separators=(',',':')),encoding='utf8')
    print(json.dumps({'selected':name,'pooled':result['pooled'],'1439':result['1439'],'verification':proof},indent=2))

if __name__=='__main__':main()
