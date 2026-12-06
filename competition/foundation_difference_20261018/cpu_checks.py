"""Synthetic inverse, seasonal-boundary, endpoint and prefix-isolation checks."""
from pathlib import Path
import numpy as np
import runtime as r
def main():
    data=r.c.Data();rows=[]
    for cfg in r.configs():
        for o in [576,720,864,1008,1152,1439,1728]:
            a=r.inputs(data.values,o,cfg);changed=data.values.copy();changed[o:]=-1e20;b=r.inputs(changed,o,cfg)
            assert all(np.array_equal(x,y) for x,y in zip(a,b))
            assert a[0].shape[1]%32==0 and 32<=a[0].shape[1]<=cfg['context']
            z=np.zeros((289,217));p=r.restore(z,a[1],a[2],cfg['transform'])
            naive=np.concatenate([a[1],a[1][:1]])
            assert np.allclose(p,naive,rtol=1e-14,atol=0)
            rows.append(dict(config=cfg['name'],origin=o,prefix_exact=True,context=a[0].shape[1],zero_innovation_max_error=float(abs(p-naive).max())))
    t=np.arange(2000)[:,None];j=np.arange(217)[None,:]
    fake=100+2*t+3*j+5*np.sin(t/50)
    for transform in ['difference','logratio','asinh_difference']:
        o=720;scale=np.maximum(fake[:o].mean(0),1);truth=fake[o:o+289];prev=fake[o-288:o+1]
        latent=truth-prev
        if transform=='logratio':latent=np.log1p(truth)-np.log1p(prev)
        if transform=='asinh_difference':latent=np.arcsinh(latent/scale)
        reconstructed=r.restore(latent,fake[o-288:o],scale,transform)
        assert np.allclose(reconstructed,truth,rtol=1e-12,atol=0)
        zeros=r.restore(np.zeros((289,217)),np.zeros((288,217)),np.ones(217),transform);assert not zeros.any()
    z=np.zeros((289,217));z[0]=10;z[-1]=20;p=r.restore(z,np.full((288,217),100.),np.ones(217),'difference')
    assert np.array_equal(p[0],np.full(217,110.)) and np.array_equal(p[-1],np.full(217,130.))
    try:r.restore(np.full((289,217),10000.),np.ones((288,217)),np.ones(217),'logratio')
    except FloatingPointError:overflow=True
    else:raise AssertionError('overflow must not be silently clipped')
    # Synthetic convex mixture endpoint/nonnegative checks, no real targets used.
    rng=np.random.default_rng(42);base=rng.uniform(0,2e6,(289,217));old=rng.uniform(0,2e6,base.shape);new=rng.uniform(0,2e6,base.shape)
    w=.5434514105979565;cal=.003213100078256729;pub=(1+cal)*base+w*base/(base+1e6)*(old-base)
    direction=w*base/(base+1e6)*(new-old);swap=(1+cal)*base+w*base/(base+1e6)*(new-base)
    assert np.allclose(pub+direction,swap,rtol=1e-12,atol=1e-7)
    for a,k in [(0,-.005),(.995,-.005),(1,0),(1,.005)]:assert ((1+k)*pub+a*direction>=0).all()
    r.write(r.ROOT/'runs/cpu_checks.json',dict(passed=True,source_sha256=r.c.sha(Path(__file__)),runtime_sha256=r.c.sha(r.ROOT/'runtime.py'),
        prefix_checks=rows,synthetic_inverse=True,zero_level=True,step289_recursive_exact=True,overflow_rejected=overflow,component_endpoints=True,DEV_scores_read=False))
    print('CPU_DIFFERENCE_PASS',len(rows),flush=True)
if __name__=='__main__':main()
