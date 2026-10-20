"""Independent DEV-only audit of central-distribution decisions and fixed fitting."""
from pathlib import Path
import numpy as np
from scipy.special import huber
from scipy.optimize import minimize_scalar
import core as c

def main():
    c.guard()
    registration=c.read(c.ROOT/'analysis_source_registration.json')
    assert c.sha(c.ROOT/'fit_fixed.py')==registration['fixed_source_sha256']
    assert c.sha(c.ROOT/'fit.py')==registration['original_source_sha256']
    development=c.read(c.ROOT/'runs/development.json');frozen=c.read(c.ROOT/'runs/frozen.json')
    assert development['total_fits']==24 and len(development['rows'])==18 and len(development['controls'])==6
    assert c.sha(c.ROOT/'runs/development.json')==frozen['development_sha256']
    checked=[];maxratio=maxpred=0.
    for row in development['rows']+development['controls']:
        predictions={};coef=np.array(row['coefficients'])
        for o in c.DEV:
            g=c.ev.load(c.G/f'{o}.npy')
            if row['control']:pred=g+coef[0]*g
            else:
                d=np.load(c.ROOT/'runs/directions'/row['method']/f'{o}.npy',allow_pickle=False)
                pred=g+np.stack([d,g],-1)@coef
            entry=row['predictions'][str(o)];assert c.sha(c.P/entry['path'])==entry['sha256']
            saved=c.ev.load(c.P/entry['path']);np.testing.assert_array_equal(pred,saved)
            predictions[o]=pred;maxpred=max(maxpred,float(abs(pred-saved).max()))
        current=c.ev.evaluate(predictions)
        target=c.ev.evaluate(predictions,reference=c.TARGET)
        for name,value in [('current',current),('target',target)]:
            diff=float(abs(np.array(value['ratios'])-np.array(row[name]['ratios'])).max())
            assert diff<1e-12;maxratio=max(maxratio,diff)
        protected=[k for k in range(5) if k!=row['excluded']]
        rr=np.array(current['ratios']);tt=np.array(target['ratios'])
        bounded=bool(abs(coef[-1])<=.005+1e-12 and (len(coef)==1 or 0<=coef[0]<=1))
        slack=min((1.02-rr).min(),(1.02-tt).min(),(1-rr.mean(0)[protected]).min())
        feasible=bool(bounded and slack>=-c.TOL)
        preliminary=bool(row['method'] in c.MAIN and not row['control'] and feasible and current['eligible'])
        assert feasible==row['feasible'] and preliminary==row['preliminary_eligible']
        if not row['control']:
            control=next(x for x in development['controls'] if x['excluded']==row['excluded'])
            beats=current['mean_gain_percent']>control['current']['mean_gain_percent']+1e-6
            eligible=bool(preliminary and target['eligible'] and beats)
            assert eligible==row['eligible_for_freeze'] and beats==row['beats_matched_calibration']
        else:eligible=False
        checked.append(dict(name=row['name'],feasible=feasible,eligible=eligible,current=current,target=target))
    key=lambda row:(-(row['current']['metric_wins']==5),-round(row['current']['mean_gain_percent'],7),
                    sum(x*x for x in row['coefficients']),row['name'])
    selected=[]
    for row in sorted([x for x in development['rows'] if x['eligible_for_freeze']],key=key):
        if any(x['method']==row['method'] and np.allclose(x['coefficients'],row['coefficients'],rtol=1e-9,atol=1e-10) for x in selected):continue
        selected.append(row)
        if len(selected)==2:break
    assert [x['name'] for x in selected]==[x['name'] for x in frozen['selected']]
    numerical=[];directions=[]
    for o in c.DEV:
        raw,_=c.native(o);q=np.sort(np.maximum(raw,0.),axis=1)
        med=np.maximum(raw[:,4],0.)
        q25=(q[:,1]+q[:,2])/2;q75=(q[:,6]+q[:,7])/2
        k=float(np.median((q75-q25)/(q[:,4]+1.)))
        for method in c.METHODS:
            saved=np.load(c.ROOT/'runs/centers'/method/f'{o}.npy',allow_pickle=False)
            worst=0.
            if method=='central_mean':
                central=(q[:,0]+q[:,-1])/16+q[:,1:-1].sum(1)/8
                np.testing.assert_allclose(central,saved,rtol=1e-14,atol=1e-8)
                worst=float(abs(central-saved).max())
            else:
                for model in range(4):
                    for h,cell in [(0,0),(143,108),(288,216)]:
                        knots=q[model,:,h,cell]
                        samples=np.interp(np.linspace(.1,.9,81),np.arange(1,10)/10,knots)
                        weights=np.r_[.5,np.ones(79),.5]/80
                        delta=max(.5*(q75-q25)[model,h,cell],1.) if method==c.MAIN[0] else max(.5*k*knots[4],1.)
                        score=lambda a:float(np.sum(weights*huber(delta,samples-a)))
                        optimum=minimize_scalar(score,bounds=(samples.min(),samples.max()),method='bounded',options={'xatol':1e-8})
                        relative_gap=(score(saved[model,h,cell])-optimum.fun)/max(1.,abs(optimum.fun))
                        assert relative_gap<=1e-10
                        gradient=float(np.sum(weights*np.clip(saved[model,h,cell]-samples,-delta,delta)))
                        assert abs(gradient)<=max(delta,1.)*1e-10
                        worst=max(worst,max(0.,relative_gap))
            numerical.append(dict(origin=o,method=method,independent_check_max=worst,
                                  check='trapezoid integral' if method=='central_mean' else 'SciPy Huber objective and clipped-score stationarity'))
            old=c.ev.load(c.B/f'{o}.npy');g=c.ev.load(c.G/f'{o}.npy')
            prior=np.clip(old/(old+1e6)*(med[:3].mean(0)-med[3]),-.5*old,.5*old)
            upgraded=np.clip(old/(old+1e6)*(saved[:3].mean(0)-saved[3]),-.5*old,.5*old)
            d=np.clip(.6*(upgraded-prior),-.5*g,.5*g)
            np.testing.assert_array_equal(d,np.load(c.ROOT/'runs/directions'/method/f'{o}.npy',allow_pickle=False))
            directions.append(dict(origin=o,method=method,exact_direction=True,final_guard_points=int(np.count_nonzero(d!=.6*(upgraded-prior)))))
    c.write(c.ROOT/'runs/independent_audit.json',dict(passed=True,fit_rows=24,predictions=72,
        max_prediction_abs=maxpred,max_ratio_abs=maxratio,rows=checked,numerical_decisions=numerical,
        directions=directions,selected=[x['name'] for x in selected],no_CONF_read=True,
        audit_source_sha256=c.sha(__file__),analysis_registration_sha256=c.sha(c.ROOT/'analysis_source_registration.json'),
        frozen_sha256=c.sha(c.ROOT/'runs/frozen.json')))
    print('HUBER_AUDIT_PASS',len(selected),maxpred,maxratio,flush=True)

if __name__=='__main__':main()
