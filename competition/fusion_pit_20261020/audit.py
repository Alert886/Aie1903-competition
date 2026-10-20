"""Independent frozen formula, empirical-mass, and DEV-only arithmetic review."""
from pathlib import Path
import numpy as np
import pit_core as p

def weighted_lower(values,mass,mape):
    if mape:mass=mass/values
    idx=np.argsort(values,axis=0,kind='stable')
    vv=np.take_along_axis(values,idx,axis=0);ww=np.take_along_axis(mass,idx,axis=0)
    c=np.cumsum(ww,axis=0)
    return np.array([vv[np.searchsorted(c[:,h],c[-1,h]/2,side='left'),h] for h in range(values.shape[1])])

def main():
    p.guard();d=p.read(p.ROOT/'runs/development.json');f=p.read(p.ROOT/'runs/frozen.json')
    assert p.sha(p.ROOT/'runs/development.json')==f['development_sha256']
    assert len(d['rows'])==36 and len(d['controls'])==6
    maxpred=maxmetric=0.;eligible=[]
    for row in d['rows']+d['controls']:
        pred={}
        for o in p.DEV:
            g=p.ev.load(p.G/f'{o}.npy');coef=np.array(row['coefficients'])
            if row['control']:z=g+coef[0]*g
            else:
                decision=row['method'].rsplit('_',1)[1]
                cal=p.ev.load(p.ROOT/'runs/experts'/row['method']/f'{o}.npy')
                prior=p.ev.load(p.ROOT/'runs/experts'/f'prior_{decision}'/f'{o}.npy')
                delta=np.clip(g/(g+1e6)*(cal-prior),-.5*g,.5*g)
                z=g+np.stack([delta,g],-1)@coef
            rec=row['predictions'][str(o)];assert p.sha(p.P/rec['path'])==rec['sha256']
            err=float(abs(z-p.ev.load(p.P/rec['path'])).max());assert err<1e-8;maxpred=max(maxpred,err)
            pred[o]=z
        report=p.ev.evaluate(pred);rr=np.array(report['ratios'])
        err=float(abs(rr-np.array(row['current']['ratios'])).max());assert err<1e-12;maxmetric=max(maxmetric,err)
        protected=[k for k in range(5) if k!=row['excluded']]
        bounded=abs(coef[-1])<=.005+1e-12 and (len(coef)==1 or 0<=coef[0]<=.6)
        feasible=bool(bounded and min((1.02-rr).min(),(1-rr.mean(0)[protected]).min())>=-p.TOL)
        assert feasible==row['feasible']
        ok=bool(row['method'] in p.MAIN and not row['control'] and feasible and report['eligible'])
        assert ok==row['eligible_for_freeze'] and report['eligible']==row['actual_user_eligible']
        if ok:eligible.append(row)
    key=lambda x:(-(x['current']['metric_wins']==5),-round(x['current']['mean_gain_percent'],7),sum(v*v for v in x['coefficients']),x['name'])
    chosen=[]
    for row in sorted(eligible,key=key):
        if any(row['method']==x['method'] and np.allclose(row['coefficients'],x['coefficients'],rtol=1e-9,atol=1e-10) for x in chosen):continue
        chosen.append(row)
        if len(chosen)==2:break
    assert [x['name'] for x in chosen]==[x['name'] for x in f['selected']]
    data=p.ev.Data();native={o:p.native(o) for o in sorted(set(p.DEV)|{m for o in p.DEV for m in p.memory_origins(o)})}
    maxmass=maxpit=maxpoint=0.;checked=0
    for o in p.DEV:
        trace=p.read(p.ROOT/'runs/calibration'/f'{o}.json')
        path=p.ROOT/'runs/calibration'/f'{o}.npz';assert p.sha(path)==trace['sample_sha256']
        arrays=np.load(path,allow_pickle=False);uu=arrays['pit'];ww=arrays['mass']
        assert uu.shape==ww.shape==(217,60,289)
        np.testing.assert_array_equal(uu[:,:,-1],uu[:,:,0]);np.testing.assert_array_equal(ww[:,:,-1],ww[:,:,0])
        for record in trace['records']:
            cell=record['cell'];mm=np.array(record['neighbor_origin']);cc=np.array(record['neighbor_cell'])
            assert np.all(mm+289<=o)
            hh=(o-mm[:,None]+np.arange(289))%288;tt=mm[:,None]+hh
            assert (tt<o).all()
            events=tt*217+cc[:,None];weight=np.empty_like(ww[cell])
            for h in range(289):
                _,ix,n=np.unique(events[:,h],return_inverse=True,return_counts=True)
                weight[:,h]=1/n[ix]
            weight/=weight.sum(0)
            err=float(abs(weight-ww[cell]).max());assert err<1e-14;maxmass=max(maxmass,err)
            for n,(m,c) in enumerate(zip(mm,cc)):
                for h in [0,72,144,216,288]:
                    iq=int(hh[n,h]);quant=native[int(m)][:,int(c),iq];y=data.values[int(tt[n,h]),int(c)]
                    eq=np.flatnonzero(quant==y);left=np.flatnonzero(quant<y);right=np.flatnonzero(quant>y)
                    if len(eq):u=float(np.mean((eq+1)/10))
                    elif not len(left):u=.1
                    elif not len(right):u=.9
                    else:
                        lo=int(left[-1]);hi=int(right[0]);u=(lo+1)/10+(y-quant[lo])/(quant[hi]-quant[lo])*(hi-lo)/10
                    err=float(abs(u-uu[cell,n,h]));assert err<1e-14;maxpit=max(maxpit,err);checked+=1
            q=native[o][:,cell];rank=np.linspace(.1,.9,99)
            prior=np.column_stack([np.interp(rank,np.arange(1,10)/10,q[:,h]) for h in range(289)])
            mapped=np.column_stack([np.interp(uu[cell,:,h],np.arange(1,10)/10,q[:,h]) for h in range(289)])
            prior=np.maximum(prior,1.);mapped=np.maximum(mapped,1.)
            values=np.concatenate([prior,mapped]);mass=np.concatenate([np.full_like(prior,.5/99),.5*ww[cell]])
            for name,mape in [('median',False),('mape',True)]:
                expected=weighted_lower(values,mass,mape)
                actual=p.ev.load(p.ROOT/'runs/experts'/f'local_{name}'/f'{o}.npy')[:,cell]
                err=float(abs(expected-actual).max())
                # Independent scalar np.interp may differ at last bits from vector arithmetic.
                assert np.allclose(expected,actual,rtol=1e-13,atol=0);maxpoint=max(maxpoint,err)
    report=dict(passed=True,fit_rows=42,replayed_predictions=126,max_prediction_abs=maxpred,max_ratio_abs=maxmetric,
        maturity_all_neighbors=True,per_h_event_inverse_multiplicity=True,maximum_mass_difference=maxmass,
        independent_PIT_values_checked=checked,max_PIT_difference=maxpit,
        independent_point_interpolation_max_abs=maxpoint,point_interpolation_rtol=1e-13,
        no_CONF_scores=True,selected=[x['name'] for x in chosen],
        eligible_diagnostic_controls=[x['name'] for x in d['rows'] if x['method'] not in p.MAIN and x['actual_user_eligible'] and x['feasible']],
        frozen_sha256=p.sha(p.ROOT/'runs/frozen.json'),source_sha256=p.sha(Path(__file__)))
    p.write(p.ROOT/'runs/independent_audit.json',report);print('PIT_AUDIT_PASS',report,flush=True)

if __name__=='__main__':main()
