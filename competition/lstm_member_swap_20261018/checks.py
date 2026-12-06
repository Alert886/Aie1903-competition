"""CPU algebra, source-lineage and cached-prediction future-contamination checks."""
import numpy as np
import trial as t
class Poison:
    def __array__(self,*args,**kwargs):raise AssertionError('Future labels must never be read by composition')
    def __getitem__(self,key):raise AssertionError('Future labels must never be read by composition')
def main():
    p=t.validate();rows=t.recipes();assert len(rows)==16 and sum(not r['diagnostic_only'] for r in rows)==6
    max_formula_error=0.;count=0
    for origin in t.DEV:
        s=t.sources(origin,p)
        np.testing.assert_allclose(.075*s['P']+.15*s['Q']+.525*s['N']+.25*s['S'],s['B'],rtol=0,atol=1e-6)
        for row in rows:
            pred,clipped=t.compose(s,row);assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
            np.testing.assert_array_equal(pred,t.compose({**s,'future_truth':Poison(),'future_other_cells':Poison()},row)[0])
            altered={**s,'future_truth':np.full((289,217),np.nan),'future_other_cells':np.full((289,217),1e30)}
            np.testing.assert_array_equal(pred,t.compose(altered,row)[0])
            zero={**row,'alpha':0.};np.testing.assert_array_equal(t.compose(s,zero)[0],s['B'])
            if row['route']=='A':
                a=row['alpha'];target=s[row['member']]
                expanded=.075*s['P']+.15*s['Q']+.25*s['S']+.525*((1-a)*s['N']+a*target)
                delta=float(np.max(np.abs(pred-expanded)));max_formula_error=max(max_formula_error,delta);assert delta<1e-6 and clipped==0
            if row['route']=='D':
                np.testing.assert_array_equal(t.compose({**s,row['member']:s['C']},row)[0],s['B'])
            count+=1
        for a in t.ALPHAS:
            ar=t.compose(s,{'route':'A','member':'R','alpha':a})[0];ac=t.compose(s,{'route':'A','member':'C','alpha':a})[0]
            np.testing.assert_allclose(ar-ac,.525*a*(s['R']-s['C']),rtol=0,atol=1e-6)
    for origin in [576,1152,1439,1728]:
        try:t.sources(origin,p)
        except AssertionError:pass
        else:raise AssertionError('Non-DEV origin was permitted')
    synthetic={name:np.ones((289,217)) for name in t.PATHS};synthetic['C']*=100
    pred,n=t.compose(synthetic,{'route':'D','member':'R','alpha':1.});assert n==289*217 and (pred==0).all()
    # Match the exact existing 27 regularized/control checkpoints to their prior CUDA audit.
    audit=t.read(t.PROJECT/'lstm_lowrank_20261018/runs/audit_cuda.json');inherited=[]
    for x in audit['checks']:
        if x['config'] not in ['none','orthogonal_0p3','isotropic_0p3'] or x['step']!=100:continue
        assert x['origin'] in t.DEV and x['reload_max_abs_error']==0 and x['future_modified_identical']
        for name,h in x['input_hashes'].items():assert p['sources_manifest']['lstm_lowrank_20261018/'+name]==h
        inherited.append({k:x[k] for k in ['config','origin','seed','step']})
    assert len(inherited)==27
    result={'passed':True,'sources':t.stamp(),'composition_checks':count,'maximum_expanded_formula_error':max_formula_error,
       'alpha_zero_exact_baseline':True,'paired_difference_identity':True,'nonDEV_origin_blocked':True,'synthetic_negative_clipping_checked':True,
       'future_label_and_other_cell_poison_ignored':True,'future_check_scope':'Cached composition reads only fixed DEV source predictions; not a new training-prefix test.',
       'inherited_matched_CUDA_prefix_checkpoints':inherited,'new_GPU_used':False,'candidate_scores_computed':False}
    t.write(t.ROOT/'runs/cpu_checks.json',result);print({'passed':True,'composition_checks':count,'inherited_CUDA_checks':27,'scored':False})
if __name__=='__main__':main()
