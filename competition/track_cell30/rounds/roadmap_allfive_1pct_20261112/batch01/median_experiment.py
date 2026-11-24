"""Single-factor discrete median using the original conditional distributions."""
import sys
import pandas as pd
from common import *

def discrete_median(values,weights,fallback):
    order=np.argsort(values,axis=0,kind='stable')
    v=np.take_along_axis(values,order,axis=0);w=np.take_along_axis(weights,order,axis=0)
    total=w.sum(0);i=(w.cumsum(0)<.5*total).sum(0).clip(0,len(v)-1)
    return np.where(total>1e-12,np.take_along_axis(v,i[None],axis=0)[0],fallback)

def main():
    out=HERE/'median_results.json'
    if out.exists():raise FileExistsError(out)
    assert (HERE/'HEAD_PLAN.json').exists()
    sys.path.insert(0,str(ROADMAP.parent/'flow_band_training_weekday_20261109'))
    import experiment as flow
    cases=truth_cases()
    history,_=flow.incumbent.load((flow.base.EARLY,*flow.base.ORIGINS))
    lock=read(ROADMAP.parent/'flow_band_training_weekday_20261109/results/conditional/selection.json')
    weights=lock['arms']['probability_shrunk']['weights']
    oldmedian=flow.conditional.median;original={};treated={};saved={};diagnostics={}
    mapping=dict(zip(ORIGINS,flow.base.ORIGINS))
    assert mapping=={861:571,1150:860,1439:1149}
    for o,weekday in mapping.items():
        w=history[weekday];captured=[]
        def paired(values,mass,fallback):
            old=oldmedian(values,mass,fallback);new=discrete_median(values,mass,fallback)
            captured.append((old,new))
            return old
        flow.conditional.median=paired
        try:heads,counts=flow.conditional.predict(w,history)
        finally:flow.conditional.median=oldmedian
        assert len(captured)==8
        newheads={k:{**v} for k,v in heads.items()}
        for group,mode in enumerate(('probability','probability_shrunk')):
            for offset,name in enumerate(('mae','mape','mask1','mask2')):
                before,after=captured[4*group+offset]
                np.testing.assert_allclose(heads[mode][name]+w.incumbent,before,atol=1e-8,rtol=1e-12)
                newheads[mode][name]=after-w.incumbent
        original[o]=flow.predict(w,flow.decorate(w,heads)['probability_shrunk'],weights)
        np.testing.assert_allclose(original[o],cases[o]['p'],atol=1e-7,rtol=1e-12)
        treated[o]=flow.predict(w,flow.decorate(w,newheads)['probability_shrunk'],weights)
        diagnostics[str(o)]={'training_counts':counts,'changed_points':int(np.count_nonzero(treated[o]!=original[o])),
                           'per_head':{k:{'old':keyed(scores(w.truth,heads['probability_shrunk'][k]+w.incumbent)),
                                          'new':keyed(scores(w.truth,newheads['probability_shrunk'][k]+w.incumbent))}
                                       for k in ('mae','mape','mask1','mask2')}}
        saved.update({f'{o}_old':original[o],f'{o}_discrete':treated[o]})
        print('Paired unchanged-distribution decision test',o,flush=True)
    legacy={n:{o:prediction(d,o,k) for o in ORIGINS} for n,(d,k) in {
      'R65':('round65_cell30_seven_family_grand_pareto_20261104','causal_selected'),
      'R81':('round81_cell30_eight_phase_harmonic_bayes_20261104','c30_r81_eight_phase_ultra_mae_rmse')}.items()}
    delta={o:treated[o]-original[o] for o in ORIGINS}
    stress={n:comparison(cases,p,{o:np.maximum(p[o]+delta[o],1.) for o in ORIGINS}) for n,p in legacy.items()}
    result={'single_factor':comparison(cases,original,treated),'cross_parent_additive_delta':stress,'diagnostics':diagnostics,
        'frozen_research_proxy_reproduced':True,'sunday_loaded':False,'proxy_mode_unchanged':'probability_shrunk',
        'source_clarification':'This is the saved research proxy, not a historically accepted/released probability model. See CLARIFICATIONS.json.',
        'cross_parent_scope':'Post-hoc exploratory exposure; no parent selection or upgrade acceptance based on these rows.',
            'new_blend_weights_searched':False,'accepted_upgrade':False,'official_submission':False}
    write(out,result);np.savez_compressed(HERE/'median_predictions.npz',**saved)
    print('Discrete-median pooled gain:',result['single_factor']['pooled']['gain_pct'])
    print('Original per-window gate:',result['single_factor']['original_per_window_001pct_gate'])

if __name__=='__main__':main()
