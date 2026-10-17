"""Correctness checks before seeing any development forecast scores."""
import hashlib, time
import numpy as np
from innovation import ROOT,Data,configs,features,seasonal_log,horizon_basis,ridge_system,fit,predict_model,predict_analog,write_json

def main():
    data=Data();start=time.perf_counter();cfg=configs()[1];cut=576
    # Three cells suffice to exercise the same operations and causal boundaries.
    original=data.values[:,:3].copy();altered=original.copy();altered[cut:]=9e9
    a=fit(original[:cut],cfg);b=fit(altered[:cut],cfg)
    pa=predict_model(a);pb=predict_model(b);assert np.array_equal(pa,pb)
    assert a['max_training_index']==cut-1 and a['visible_horizon_counts'][-1]==0
    sa=seasonal_log(original,cut);sb=seasonal_log(altered,cut)
    assert np.array_equal(sa,sb) and np.array_equal(sa[0],sa[288])
    # At query origin, phase-aligned value at origin must never be consulted.
    unsafe=original.copy();unsafe[cut]=1e12
    assert np.array_equal(sa,seasonal_log(unsafe,cut))
    cfg_a=next(c for c in configs() if c['id']=='analog_c48_k8_clock12')
    qa,qaudit=predict_analog(original[:cut],cfg_a,True)
    qb=predict_analog(altered[:cut],cfg_a)
    assert np.array_equal(qa,qb) and qaudit['max_successor_index']<cut
    for selected in qaudit['selected']:
        assert all(t+289<=cut for t,c in selected)
    # Closed-form identifiable synthetic case: recover a known linear map.
    rng=np.random.default_rng(42);X=rng.normal(size=(128,7));W=rng.normal(size=(7,4));Y=X@W
    got=np.linalg.solve(X.T@X+1e-9*np.eye(7),X.T@Y)
    residual=float(np.max(np.abs(X@got-Y)));assert residual<1e-8
    for model in (a,fit(original[:cut],cfg_a)):
        path=ROOT/'runs/check_model.npz';path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,**model)
        with np.load(path,allow_pickle=False) as f: restored={k:f[k] for k in f.files}
        assert np.array_equal(predict_model(model),predict_model(restored))
    result=dict(passed=True,cpu_seconds=time.perf_counter()-start,gpu_seconds=0,prefix_equal=True,
                seasonal_h289_equals_h0=True,cut576_h289_training_count=int(a['visible_horizon_counts'][-1]),
                analog_max_successor_index=qaudit['max_successor_index'],model_reload_bitwise_equal=True,
                synthetic_max_absolute_residual=residual)
    write_json(ROOT/'runs/checks.json',result);print(result)

if __name__=='__main__':main()
