"""Frozen variant inventory, identical weekday truth; no fitting or selection."""
import pandas as pd
from common import *

R81='round81_cell30_eight_phase_harmonic_bayes_20261104'
R83='round83_cell30_sunday16h_upweighted_20261105'
R65='round65_cell30_seven_family_grand_pareto_20261104'
MODELS={
 'R45':('round48_cell30_causal_state_20261104','R45_style_causal_rebuild'),
 'R64_bridge':('round64_cell30_toto2_t0beta_families_20261104','toto2_r56_bridge'),
 'R65_selected':(R65,'causal_selected'),
 'R65_g61':(R65,'grand_pareto_br_g61'),
 'R78':('round78_cell30_diurnal_four_zone_20261104','c30_diurnal_grand_pareto'),
 'R81_grand':(R81,'c30_r81_eight_phase_grand_pareto'),
 'R81_ultra':(R81,'c30_r81_eight_phase_ultra_mae_rmse'),
 'R81_relative':(R81,'c30_r81_eight_phase_ultra_relative'),
 'R83_grand':(R83,'c30_r83_sunday16h_grand_pareto'),
 'R83_peak':(R83,'c30_r83_sunday16h_peak_mae_rmse')}

def formal_pair(directory, pure, adapted):
    paths=[ROOT/directory/'submissions'/f for f in (pure,adapted)]
    if not all(p.exists() for p in paths):return {'status':'missing','files':[str(p) for p in paths]}
    a,b=[pd.read_csv(p,index_col=0) for p in paths]
    assert a.shape==b.shape==(289,30) and a.columns.equals(b.columns) and a.index.equals(b.index)
    delta=b.to_numpy()-a.to_numpy()
    np.testing.assert_array_equal(delta[:2],0.)
    return {'status':'verified','delta':delta,'unchanged_initial_rows':2,'rmse_of_prediction_change':float(np.sqrt(np.mean(delta**2))),
            'limitation':'No Saturday labels available; pure/adapted score contribution remains unmeasured.'}

def main():
    out=HERE/'cache_benchmark_results.json'
    if out.exists():raise FileExistsError(out)
    assert (HERE/'PREDECLARED.json').exists() and (HERE/'preflight_results.json').exists()
    cases=truth_cases(); predictions={n:{o:prediction(d,o,k) for o in ORIGINS} for n,(d,k) in MODELS.items()}
    truth=np.concatenate([cases[o]['y'] for o in ORIGINS])
    metrics={n:keyed(scores(truth,np.concatenate([v[o] for o in ORIGINS]))) for n,v in predictions.items()}
    archived=read(ROOT/R81/'evaluation.json')['outer_3window_metrics']
    expected=next(x for x in archived if x['model']=='c30_r81_eight_phase_ultra_mae_rmse')
    np.testing.assert_allclose([metrics['R81_ultra'][k] for k in METRICS],[expected[k] for k in METRICS],rtol=1e-12)
    result={'origins':ORIGINS,'truth_alignment_matches_archived_R81_metrics':True,'pooled':metrics,
            'vs_R81_ultra':{n:comparison(cases,predictions['R81_ultra'],v) for n,v in predictions.items() if n!='R81_ultra'},
            'vs_R65_selected':{n:comparison(cases,predictions['R65_selected'],v) for n,v in predictions.items() if n!='R65_selected'},
            'formal_pairs':{},'accepted_upgrades':0,'official_submissions_used':0,
            'scope':'Frozen legacy outputs may inherit Sunday; only verified weekday truth loaded. No exact historical Second claim; no candidate fitting.'}
    pairs={
      'R65':formal_pair(R65,'cell30_R65_SEVEN_FAMILY_GRAND_PARETO_PURE_CAUSAL.csv','cell30_R65_SEVEN_FAMILY_GRAND_PARETO_WEEKEND_ADAPTED.csv'),
      'R81':formal_pair(R81,'cell30_R81_EIGHT_PHASE_GRAND_PARETO.csv','cell30_R81_EIGHT_PHASE_WEEKEND_ADAPTED.csv'),
      'R83':formal_pair(R83,'cell30_R83_SUNDAY16H_UPWEIGHTED_GRAND_PARETO.csv','cell30_R83_SUNDAY16H_UPWEIGHTED_WEEKEND_ADAPTED.csv')}
    deltas={n:v.pop('delta') for n,v in pairs.items() if 'delta' in v}
    for n,d in deltas.items():
        np.testing.assert_allclose(d,deltas['R65'],rtol=1e-12,atol=1e-8)
    result['formal_pairs']=pairs;result['formal_pairs_share_same_frozen_delta']=len(deltas)==3
    write(out,result)
    pd.DataFrame([{'model':k,**v} for k,v in metrics.items()]).to_csv(HERE/'cache_metrics.csv',index=False)
    print(pd.DataFrame([{'model':k,**v} for k,v in metrics.items()]).to_string(index=False))
    print('Verified historical alignment and matched formal delta; no official gain inferred.')

if __name__=='__main__':main()
