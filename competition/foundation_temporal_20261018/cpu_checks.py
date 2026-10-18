"""Finite CPU boundary/identity/gradient checks, not a candidate score search."""
import sys, importlib.metadata as metadata
sys.dont_write_bytecode=True
import numpy as np
import temporal as t

def main():
    t.guard();data=t.c.Data();rows=[]
    origins=t.c.ALL+[1728]
    ramp=np.arange(1728,dtype=np.float64)[:,None]+np.arange(217,dtype=np.float64)[None,:]*10000
    rng=np.random.default_rng(42)
    synthetic=rng.uniform(1,1e6,size=(289,217));synthetic[:12,0]=0
    for cfg in t.configs():
        k=cfg['block'];horizon=288//k
        for origin in origins:
            x,scale,index=t.inputs(data.values,origin,cfg)
            altered=data.values.copy();altered[origin:]=1e12
            xx,ss,ii=t.inputs(altered,origin,cfg)
            np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(scale,ss);assert index==ii
            xr,sr,ir=t.inputs(ramp,origin,dict(cfg,transform='raw'))
            expected=np.array([ramp[a:a+k].mean(0) for a in range(ir['first_visible_index'],origin,k)])
            np.testing.assert_array_equal(xr,expected.T.astype(np.float32))
            assert ir['last_visible_index']==origin-1 and ir['first_visible_index']>=0
            assert len(expected)%32==0 and ir['coarse_horizon']*k==288
            assert np.array_equal(ramp[origin-k:origin].mean(0).astype(np.float32),xr[:,-1])
            rows.append(dict(config=cfg['name'],**index,prefix_mutation_max_error=0.,explicit_block_indexing=True))
        means=synthetic[:288].reshape(horizon,k,217).mean(1)
        np.testing.assert_array_equal(t.direction(synthetic,means,k),np.zeros_like(synthetic))
        q=np.maximum(means*1.1,0)
        d=t.direction(synthetic,q,k)
        np.testing.assert_array_equal(d[288],np.zeros(217))
        corrected=(synthetic+d)[:288].reshape(horizon,k,217)
        np.testing.assert_allclose(corrected.mean(1),q,rtol=1e-14,atol=1e-8)
        for multiplier in [0,10]:
            bounded=t.direction(synthetic,means*multiplier,k)
            assert np.all(bounded>=-.5*synthetic-1e-8) and np.all(bounded<=.5*synthetic+1e-8)
            for alpha in [0,1]:
                for cal in [-.005,.005]:
                    p=(1+cal)*synthetic+alpha*bounded
                    assert (p>=.495*synthetic-1e-8).all()
                    np.testing.assert_array_equal(p[288],(1+cal)*synthetic[288])
        scale=np.maximum(data.values[:720].mean(0),1)
        latent=q if cfg['transform']=='raw' else np.arcsinh(q/scale)
        native=np.repeat(latent.T[None],9,axis=0)
        np.testing.assert_allclose(t.restore_median(native,scale,cfg),q,rtol=1e-14,atol=1e-8)
    # Future output rank/cell mapping: q index4 only, no flatten/transposition ambiguity.
    cfg=t.configs()[0];native=np.arange(9*217*96,dtype=np.float64).reshape(9,217,96)
    np.testing.assert_array_equal(t.restore_median(native,np.ones(217),cfg),native[4].T)
    try:
        t.restore_median(np.full((9,217,96),1e4),np.ones(217),dict(cfg,transform='asinh'))
    except FloatingPointError:
        pass
    else:
        raise AssertionError('Asinh inverse overflow must fail, never silently clip.')
    from fit import verification
    gradients=verification(synthetic=True)
    t.write(t.ROOT/'runs/cpu_verification.json',dict(passed=True,inputs=rows,case_count=len(rows),
        explicit_partial_final_step=True,zero_direction_identity=True,zero_block_safe=True,
        nonnegative_bound=True,median_index_and_cell_mapping=True,transform_inverse=True,
        canonical_five_metric_consistency=True,gradients=gradients,
        synthetic_gradient_not_candidate_score=True,CONF_scores_read=False,GPU_used=False,
        protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json'),
        environment=dict(python=sys.version,versions={n:metadata.version(n) for n in ['numpy','pandas','scipy']},threads=4)))
    print('CPU_PASS',len(rows),'inputcases; gradientsmax',max(v['max_error'] for v in gradients),flush=True)

if __name__=='__main__':main()
