"""Read-only source/DEV checks of root seed-aware fitting. No CONF scores read."""
from pathlib import Path
import sys,json
from types import SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];TARGET=PROJECT/'accuracy_seed_next'
sys.path.insert(0,str(TARGET))
import core as c
import seed_run as run

def synthetic_gradient():
    rng=np.random.default_rng(31903);checks=[]
    for folds in [1,2,3,12]:
        y=rng.uniform(5e4,2e6,size=(folds,7,13));base=y+rng.uniform(2e4,3e5,size=y.shape)
        d=rng.normal(0,3e4,size=(*y.shape,6));ref=np.array([[c.metrics(y[f],base[f])[k] for k in c.METRICS] for f in range(folds)])
        score=c.Scores(y,base,d,ref);x=np.arange(6)*.003;ratios,grad=score(x)
        direct=np.array([[c.metrics(y[f],base[f]+d[f]@x)[k] for k in c.METRICS] for f in range(folds)])/ref
        assert np.max(abs(ratios-direct))<1e-12;errors=[]
        for j in range(6):
            h=np.zeros(6);h[j]=1e-5;numerical=(score(x+h)[0]-score(x-h)[0])/2e-5
            errors.append(float(np.max(abs(numerical-grad[...,j]))))
        assert max(errors)<1e-8
        checks.append({'folds':folds,'canonical_max_error':float(np.max(abs(ratios-direct))),'gradient_max_error':max(errors)})
    return checks

def scenario_jacobian():
    checks=[];original=run.minimize
    def inspect(fun,x0,jac,method,bounds,constraints,options):
        z=np.asarray(x0,dtype=float);z[:-1]=.0013;z[-1]=.00002
        v,g=fun(z);con=constraints[0];value=con['fun'](z);matrix=con['jac'](z);errors=[]
        for j in [0,len(z)//2,len(z)-1]:
            h=np.zeros_like(z);h[j]=1e-8
            numeric=(con['fun'](z+h)-con['fun'](z-h))/2e-8
            ng=(fun(z+h)[0]-fun(z-h)[0])/2e-8
            errors.append({'column':j,'constraint_max_abs':float(np.max(abs(numeric-matrix[:,j]))),'objective_abs':float(abs(ng-g[j]))})
        assert max(x['constraint_max_abs'] for x in errors)<3e-6
        assert max(x['objective_abs'] for x in errors)<3e-6
        # 4 seed scenarios x5 mean metrics, 12 folds x5 fold metrics,1 sum.
        assert value.shape==(81,) and matrix.shape==(81,len(z))
        assert np.array_equal(matrix[:20,-1],-np.ones(20)) and np.array_equal(matrix[20:,-1],np.zeros(61))
        checks.extend(errors)
        return SimpleNamespace(x=z,success=False,message='Review-only Jacobian check; optimizer intentionally not run')
    run.minimize=inspect
    try:run.fit_once('seed_only',1,'weakest',c.DEV,c.SEEDS)
    finally:run.minimize=original
    return checks

def main():
    reg=c.read(TARGET/'protocol.json');assert reg['reference']==c.BASE
    for name,h in reg['source_sha256'].items():assert c.sha(TARGET/name)==h
    assert c.Data().fingerprint==reg['data']
    audit=c.read(PROJECT/'accuracy_shape_next/audit_packet.json')
    item=next(x for x in audit['candidates'] if x['name']=='joint_all_g5_weakest')
    for o in c.DEV:
        expected=PROJECT/f'{c.BASE}/{o}.npy';info=item['predictions'][str(o)]
        assert (PROJECT/info['path']).resolve()==expected.resolve() and info['sha256']==reg['current_hashes'][str(o)]==c.sha(expected)
        assert np.array_equal(c.current(o),np.load(expected,allow_pickle=False))
    result={'source_sha256':{name:c.sha(TARGET/name) for name in ['core.py','seed_run.py','joint.py','verify.py']},
        'reference':c.BASE,'arbitrary_fold_gradients':synthetic_gradient(),'scenario_constraints_jacobian':scenario_jacobian(),
        'baseline_dev_identity':True,'CONF_arrays_or_scores_read':False}
    rows=c.read(TARGET/'runs/screen.json');bagged=[]
    for row in rows:
        if row['policy']!='fold_bagged':continue
        expected=np.mean([x['coefficients'] for x in row['subfits']],axis=0);assert np.array_equal(expected,np.array(row['coefficients']))
        for sub,omit in zip(row['subfits'],c.DEV):assert sub['origins']==[o for o in c.DEV if o!=omit] and sub['seeds']==['mean']
        predictions={}
        for o in c.DEV:
            base,d,names,_=run.design(o,row['family'],row['groups']);predictions[o]=np.maximum(base+d@expected,0)
        recomputed=c.report(predictions,c.DEV);assert abs(recomputed['mean_gain_percent']-row['mean_gain_percent'])<1e-9
        gain=recomputed['weakest_mean_gain_percent'];worst=recomputed['worst_single_deterioration_percent']
        bagged.append({'name':row['name'],'subfits_feasible':row['feasible'],'final_weakest_mean_gain_percent':gain,
                       'final_worst_single_deterioration_percent':worst,'final_original_constraints_met':gain>=.00199 and worst<=1.00001,
                       'final_retention_guard_met':recomputed['eligible']})
    result['fold_bagged']=bagged
    result['notes']=['Averaged coefficients satisfy convex coefficient bounds, but disjoint pair constraints do not guarantee identical full-DEV loss constraints.',
                     'core.current uses prior audit packet path; current DEV mapping is verified here, but runtime guard only hashes the fixed BASE files, not that packet mapping.',
                     'joint.search should also validate joint_binding.protocol_sha256; current member-file hashes and upstream frozen hashes are checked separately.']
    c.write(HERE/'seed_development_review.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
