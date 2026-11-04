"""Checks for the changed fusion path, including reconstruction of Toto's delta."""
from round09_gate import *
from quantile_risk_round import correction
from distribution_decision_round import decision,prefix_scales

def main():
    d=Data();checks=[]
    for o in ALL:
        a=load(o);old=np.load(OUT/'cache/reference_recovery_20261101'/f'latest_{o}.npy');q=a['q']
        scales,freq=prefix_scales(d.values[:o]);risk=decision(q,scales,freq)
        reliability=1/(1+np.maximum(q[6]-q[2],0)/np.maximum(old,1e4))
        risk_p=np.maximum(old+.25*reliability*np.clip(risk-old,-.25*old,.25*old),0)
        quantile_p=np.maximum(old+2.5*correction(old,q,'uncertainty_shrink'),0)
        rebuilt=.5*(risk_p+quantile_p)-old
        np.testing.assert_allclose(rebuilt,a['delta'],rtol=1e-11,atol=1e-8)
        # Future values are deliberately changed; features only accept prefix.
        modified=d.values.copy();modified[o:]=123456789.
        np.testing.assert_array_equal(a['x'],feature(modified[:o],o,a['b'],q,a['p'],a['m'],d.clock))
        # The 289th target shares the origin's phase, but cannot use that origin.
        ix=np.arange(o,-1,-288);ix=ix[ix<o]
        expected=np.expm1(np.log1p(d.values[ix]).mean(0))
        np.testing.assert_allclose(seasonal(d.values[:o],o)[288],expected,rtol=1e-12,atol=1e-8)
        checks.append(dict(origin=o,toto_delta_rebuilt=True,toto_max_difference=float(abs(rebuilt-a['delta']).max()),
            future_feature_invariance=True,step289_seasonal_causal=True))
    # Exact zero/threshold boundary examples for the official Grid metric masks.
    y=np.array([[0.,1.,9999.,10000.,100000.]]);p=np.array([[2.,2.,9998.,10002.,99995.]])
    r=metrics(y,p);assert r['MAPE_n']==4 and r[KEYS[3]+'_n']==2 and r[KEYS[4]+'_n']==1
    np.testing.assert_allclose(r['MAPE'],100*(1+1/9999+2/10000+5/100000)/4)
    write(OUT/'checks.json',dict(rows=checks,metric_mask_boundary=True,source=sha(__file__)))
    print('CHECKS09 passed',len(checks),'origins',flush=True)

if __name__=='__main__':main()
