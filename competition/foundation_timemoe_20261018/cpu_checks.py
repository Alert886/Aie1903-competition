"""Input/normalization/289 mapping checks without any future target scoring."""
import sys
sys.dont_write_bytecode=True
import run_timemoe as r
import numpy as np
def main():
    p=r.read(r.ROOT/'protocol.json');data=r.c.Data();checks=[]
    for cfg in p['configs']:
        for o in r.c.DEV:
            normal,mean,scale=r.inputs(data.values,o,cfg);changed=data.values.copy();changed[o:]=1e12
            assert all(np.array_equal(a,b) for a,b in zip((normal,mean,scale),r.inputs(changed,o,cfg)))
            assert normal.dtype==np.float32 and mean.shape==scale.shape==(217,1)
            raw=np.zeros((217,289),np.float32);q=r.restore(raw,mean,scale,cfg['transform']);assert q.shape==(289,217) and np.isfinite(q).all() and (q>=0).all()
            checks.append(dict(config=cfg['name'],origin=o,prefix_exact=True,normalization_ddof=1,shape=list(normal.shape)))
    fixed=np.ones_like(data.values);x,m,s=r.inputs(fixed,720,p['configs'][0]);assert np.all(x==0) and np.all(s==1e-8)
    try:r.restore(np.full((217,289),1000,dtype=np.float32),np.zeros((217,1)),np.ones((217,1)),'log1p')
    except FloatingPointError:pass
    else:raise AssertionError('overflow not detected')
    r.write(r.ROOT/'runs/pre_inference_audit.json',dict(passed=True,checks=checks,constant_series_scale_floor=1e-8,overflow_fails=True,CONF_read=False))
    print('CPU_INPUT_CHECK_PASS',flush=True)
if __name__=='__main__':main()
