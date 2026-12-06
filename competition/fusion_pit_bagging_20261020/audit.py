"""Frozen bagging arithmetic and dual-reference audit, DEV only."""
from pathlib import Path
import numpy as np
import bag_core as b

def main():
    b.guard();dev=b.read(b.ROOT/'runs/development.json');f=b.read(b.ROOT/'runs/frozen.json')
    assert dev['total_fits']==24 and len(dev['rows'])==18 and len(dev['controls'])==6
    assert b.sha(b.ROOT/'runs/development.json')==f['development_sha256']
    maxpred=maxratio=0.;eligible=[];reports=[]
    for row in dev['rows']+dev['controls']:
        pred={};coef=np.array(row['coefficients'])
        for o in b.DEV:
            g=b.ev.load(b.G/f'{o}.npy')
            if row['control']:x=g+coef[0]*g
            else:
                point=b.ev.load(b.ROOT/'runs/experts'/row['method']/f'{o}.npy')
                prior=b.ev.load(b.PIT/'runs/experts/prior_mape'/f'{o}.npy')
                d=np.clip(g/(g+1e6)*(point-prior),-.5*g,.5*g)
                x=g+np.stack([d,g],-1)@coef
            rec=row['predictions'][str(o)];assert b.sha(b.P/rec['path'])==rec['sha256']
            err=float(abs(x-b.ev.load(b.P/rec['path'])).max());assert err<1e-8;maxpred=max(maxpred,err)
            pred[o]=x
        current=b.ev.evaluate(pred);target=b.ev.evaluate(pred,reference=b.TARGET)
        for name,report in [('current',current),('target',target)]:
            err=float(abs(np.array(report['ratios'])-np.array(row[name]['ratios'])).max());assert err<1e-12
            maxratio=max(maxratio,err)
        rr=np.array(current['ratios']);tr=np.array(target['ratios'])
        protected=[k for k in range(5) if k!=row['excluded']]
        bounded=abs(coef[-1])<=.005+1e-12 and (len(coef)==1 or 0<=coef[0]<=.6)
        feasible=bool(bounded and min((1.02-rr).min(),(1.02-tr).min(),(1-rr.mean(0)[protected]).min())>=-b.TOL)
        assert feasible==row['feasible']
        ok=bool(row['method'] in b.MAIN and not row['control'] and feasible and current['eligible'])
        assert ok==row['eligible_for_freeze'] and current['eligible']==row['actual_user_eligible']
        if ok:eligible.append(row)
        reports.append(dict(name=row['name'],current=current,target=target,feasible=feasible,eligible=ok))
    key=lambda x:(-(x['current']['metric_wins']==5),-round(x['target']['mean_gain_percent'],7),sum(z*z for z in x['coefficients']),x['name'])
    chosen=[]
    for row in sorted(eligible,key=key):
        if any(row['method']==x['method'] and np.allclose(row['coefficients'],x['coefficients'],rtol=1e-9,atol=1e-10) for x in chosen):continue
        chosen.append(row)
        if len(chosen)==2:break
    assert [x['name'] for x in chosen]==[x['name'] for x in f['selected']]
    bank_checks=[]
    for o in b.DEV:
        meta=b.read(b.ROOT/'runs/banks'/f'{o}.json');path=b.ROOT/'runs/banks'/f'{o}.npz'
        assert b.sha(path)==meta['bank_sha256'];a=np.load(path,allow_pickle=False)
        n=len(a['origins']);ids=a['indices'];np.testing.assert_array_equal(ids,b.banks(n,o))
        assert (a['origins']+289<=o).all() and all(len(np.unique(x))==60 for x in ids.reshape(-1,60))
        seedpoints=np.stack([b.ev.load(b.ROOT/'runs/seeds'/str(seed)/f'{o}.npy') for seed in b.SEEDS])
        np.testing.assert_array_equal(seedpoints.mean(0),b.ev.load(b.ROOT/'runs/experts/point_bag'/f'{o}.npy'))
        np.testing.assert_array_equal(b.ev.load(b.ROOT/'runs/experts/global_control'/f'{o}.npy'),
                                      b.ev.load(b.PIT/'runs/experts/global_mape'/f'{o}.npy'))
        # Independent selected-bank reconstruction for the prespecified low/mid/high cell indices.
        u,events,_,_=b.base.library(o,b.ev.Data().values);q=b.base.native(o);maxpoint=0.
        for c in [0,108,216]:
            joined=ids[:,c].reshape(-1);weight=np.empty((300,289))
            for h in range(289):
                _,ix,count=np.unique(events[joined,h],return_inverse=True,return_counts=True)
                weight[:,h]=1/count[ix]
            weight/=weight.sum(0)
            prior=np.column_stack([np.interp(np.linspace(.1,.9,99),np.arange(1,10)/10,q[:,c,h]) for h in range(289)])
            cal=np.column_stack([np.interp(u[joined,h],np.arange(1,10)/10,q[:,c,h]) for h in range(289)])
            values=np.maximum(np.concatenate([prior,cal]),1.)
            mass=np.concatenate([np.full_like(prior,.5/99),.5*weight])/values
            order=np.argsort(values,axis=0,kind='stable');v=np.take_along_axis(values,order,axis=0)
            w=np.take_along_axis(mass,order,axis=0);cum=np.cumsum(w,axis=0)
            reconstructed=np.array([v[np.searchsorted(cum[:,h],cum[-1,h]/2,side='left'),h] for h in range(289)])
            expected=b.ev.load(b.ROOT/'runs/experts/distribution_bag'/f'{o}.npy')[:,c]
            assert np.allclose(expected,reconstructed,rtol=1e-13,atol=0)
            maxpoint=max(maxpoint,float(abs(expected-reconstructed).max()))
        bank_checks.append(dict(origin=o,seed_banks_exact=True,all_labels_mature=True,point_average_exact=True,
            control_exact=True,pooled_independent_cells=[0,108,216],pooled_point_max_abs=maxpoint))
    b.write(b.ROOT/'runs/independent_audit.json',dict(passed=True,fit_rows=24,replayed_predictions=72,
        max_prediction_abs=maxpred,max_ratio_abs=maxratio,bank_checks=bank_checks,no_CONF_scores=True,
        selected=[x['name'] for x in chosen],frozen_sha256=b.sha(b.ROOT/'runs/frozen.json'),source_sha256=b.sha(Path(__file__))))
    # Fixed-coefficient seed substitution diagnostic; no seed choice, no refitting.
    diagnostic=chosen if chosen else sorted([x for x in dev['rows'] if x['method'] in b.MAIN],key=key)[:1]
    sensitivity=[]
    for row in diagnostic:
        seed_reports=[]
        for seed in b.SEEDS:
            pred={}
            for o in b.DEV:
                g=b.ev.load(b.G/f'{o}.npy');point=b.ev.load(b.ROOT/'runs/seeds'/str(seed)/f'{o}.npy')
                prior=b.ev.load(b.PIT/'runs/experts/prior_mape'/f'{o}.npy')
                delta=np.clip(g/(g+1e6)*(point-prior),-.5*g,.5*g)
                pred[o]=g+np.stack([delta,g],-1)@np.array(row['coefficients'])
            seed_reports.append(dict(seed=seed,current=b.ev.evaluate(pred),target=b.ev.evaluate(pred,reference=b.TARGET)))
        sensitivity.append(dict(recipe=row['name'],coefficients=row['coefficients'],seed_substitution_only=True,seeds=seed_reports))
    b.write(b.ROOT/'runs/seed_sensitivity.json',dict(recipes=sensitivity,diagnostic_only=True,
        not_used_for_selection=True,no_CONF_scores=True,frozen_sha256=b.sha(b.ROOT/'runs/frozen.json')))
    print('BAG_AUDIT_PASS',len(chosen),maxpred,maxratio,flush=True)

if __name__=='__main__':main()
