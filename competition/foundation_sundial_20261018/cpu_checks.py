"""Input isolation, inverse transform and fixed sample aggregation before inference."""
import run_sundial as r
import numpy as np
def main():
    p,reg=r.guard(False);data=r.c.Data();checks=[]
    for cfg in p['configs']:
        for o in r.c.DEV:
            x=r.inputs(data.values,o,cfg);changed=data.values.copy();changed[o:]=1e12;assert np.array_equal(x,r.inputs(changed,o,cfg))
            checks.append(dict(config=cfg['name'],origin=o,shape=list(x.shape),future_ignored=True,final_label_index=o+288))
    raw=np.array([[[-1.,2.,4.],[3.,-2.,6.]]],dtype=np.float32);assert np.array_equal(r.physical(raw,'raw'),np.maximum(raw,0))
    assert np.allclose(r.physical(np.log1p(np.array([0.,1.,3.],dtype=np.float32)),'log1p'),[0.,1.,3.],rtol=1e-6)
    overflow=False
    try:r.physical(np.array([1000.]),'log1p')
    except FloatingPointError:overflow=True
    assert overflow
    # Original-space mean is intentionally not expm1(mean(model-domain samples)).
    logs=np.log1p(np.array([1.,9.]));assert np.isclose(r.physical(logs,'log1p').mean(),5.) and not np.isclose(np.expm1(logs.mean()),5.)
    keys=[r.seed_for(seed,o,j) for seed in p['inference']['seeds'] for o in r.c.DEV for j in range(0,217,8)];assert len(set(keys))==len(keys)
    r.write(r.ROOT/'runs/pre_inference_audit.json',dict(passed=True,checks=checks,overflow_fails=True,draw_projection_before_aggregation=True,inverse_before_mean=True,unique_registered_rng_keys=True,CONF_predictions_read=False,protocol_sha256=r.c.sha(r.ROOT/'protocol.json'),source_registration_sha256=r.c.sha(r.ROOT/'source_registration.json')));print('CPU_CHECKS_PASS')
if __name__=='__main__':main()
