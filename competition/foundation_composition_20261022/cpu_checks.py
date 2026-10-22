"""Causal features and bounded-simplex checks, no DEV prediction scoring."""
import numpy as np
import composition as r

def run():
    values=r.ev.Data().values;checks=[]
    for o in r.DEV+[576,1439,1728]:
        for method in r.MAIN:
            x,info=r.inputs(values,o,method);poison=values.copy();poison[o:]=1e12
            xx,ii=r.inputs(poison,o,method);xt,it=r.inputs(values[:o],o,method)
            assert np.array_equal(x,xx) and np.array_equal(x,xt) and info==ii==it
            assert info['last_forecast_index']==o+288 and info['last_history_index']==o-1
            checks.append(dict(origin=o,method=method,exact_future_poison_and_truncation=True))
    rng=np.random.default_rng(42);g=rng.lognormal(12,2,(289,217));s=rng.lognormal(0,4,(289,217));s/=s.sum(1,keepdims=True)
    q=r.bounded_restore(g,s)
    assert (q>=.5*g).all() and (q<=1.5*g).all()
    np.testing.assert_allclose(q.sum(1),g.sum(1),rtol=2e-14,atol=1e-8)
    ident=r.bounded_restore(g,g/g.sum(1,keepdims=True))
    np.testing.assert_allclose(ident,g,rtol=2e-14,atol=1e-8)
    # Unclamped components keep the requested share ratios (KL projection KKT).
    free=(q>.5*g+1e-8)&(q<1.5*g-1e-8)
    ratios=q/np.maximum(s,1e-12)
    err=max(float(np.ptp(ratios[i,free[i]])/max(ratios[i,free[i]].mean(),1.)) for i in range(len(g)))
    assert err<1e-12
    for a in [0.,.3,1.]:
        for cal in [-.005,0.,.005]:
            p=g+a*(q-g)+cal*g
            assert (p>=.495*g-1e-8).all()
            np.testing.assert_allclose(p.sum(1),(1+cal)*g.sum(1),rtol=2e-14,atol=1e-8)
    z=np.log(s)-np.log(s).mean(1,keepdims=True)
    native=np.tile(z.T[None],(9,1,1));back=r.shares_from_native(native,'clr_share')
    np.testing.assert_allclose(back,s,rtol=1e-13,atol=1e-16)
    r.write(r.ROOT/'runs/cpu_checks.json',dict(passed=True,checks=checks,
        mass_conservation=True,bounded_nonnegative=True,identity_restore=True,KL_stationarity_relative_max=err,
        clr_roundtrip=True,no_scores_read=True,shape=[289,217]))

if __name__=='__main__':run()
