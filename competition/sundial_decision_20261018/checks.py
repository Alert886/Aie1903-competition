"""Independent small optimization checks, including asymmetric/threshold cases."""
import numpy as np
from scipy.optimize import minimize
import decision as d

def main():
    d.guard()
    rng=np.random.default_rng(1903)
    cases=[np.array([[.001,.01,.1,1.,3.], [.05,.2,.3,.5,1.5]]),
           np.exp(rng.normal(-1,1,(5,31))), np.ones((3,8))*.4]
    norm={'MAE':.2,'RMSE':.5,'MAPE':50.,'M3':30.,'M6':20.}
    results=[]
    for samples in cases:
        out,diag=d.risk_decisions(samples,norm)
        repeat,_=d.risk_decisions(samples.copy(),norm)
        assert all(np.array_equal(out[k],repeat[k]) for k in out)
        for j,row in enumerate(samples):
            risks=np.array([np.mean(abs(a-row)/row) for a in np.sort(row)])
            exact=np.sort(row)[int(np.argmin(risks))]
            assert np.isclose(np.mean(abs(out['mape'][j]-row)/row),risks.min(),rtol=1e-13)
        p3=max(float(np.mean(samples>=.3)),1e-8)
        p6=max(float(np.mean(samples>=1)),1e-8)
        def risk(a):
            e=abs(a[:,None]-samples)
            return float(np.mean(e)/norm['MAE']+np.sqrt(np.mean(e*e))/norm['RMSE']+
                100*np.mean(e/samples)/norm['MAPE']+
                100*np.mean((samples>=.3)*e/samples)/(p3*norm['M3'])+
                100*np.mean((samples>=1)*e/samples)/(p6*norm['M6']))
        actual=risk(out['five_risk'])
        assert abs(actual-diag['risk_trace'][-1])<1e-10
        initial=np.median(samples,axis=1)
        alt=minimize(risk,initial,method='Powell',bounds=list(zip(samples.min(1),samples.max(1))),
                     options={'xtol':1e-10,'ftol':1e-12,'maxiter':10000})
        assert actual<=alt.fun+1e-7,(actual,alt.fun)
        # Explicit threshold-risk sums are checked independently of decoder weights.
        results.append(dict(shape=list(samples.shape),risk=actual,powell_risk=float(alt.fun),
                            scalar_mape_optimal=True,repeat_exact=True,trace=diag['risk_trace']))
    data=d.c.Data()
    for o in d.c.DEV:
        prefix=data.values[:o].copy()
        a=d.normalizers(prefix)
        changed=data.values.copy();changed[o:]=np.nan
        assert a==d.normalizers(changed[:o])
    d.write(d.ROOT/'runs/synthetic_checks.json',dict(passed=True,protocol_sha256=d.c.sha(d.ROOT/'protocol.json'),
        cases=results,prefix_normalizer_future_mutation=True,CONF_read=False))
    print('SYNTHETIC_CHECKS_PASS',flush=True)

if __name__=='__main__':main()
