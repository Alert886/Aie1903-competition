"""Audit extra raw caches for the parent joint study, without scoring targets."""
from pathlib import Path
import sys,json,hashlib
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent;P=R.parent;J=P/'temporal_round_20261018'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    reg=read(R/'joint_runtime_registration.json');global_frozen=read(J/'global_frozen.json')
    assert reg['source_sha256']==sha(R/'runtime_joint.py')
    assert global_frozen['confirmation_authorized'] is True
    assert global_frozen['joint_frozen_sha256']==sha(J/'joint_frozen.json')==reg['joint_frozen_sha256']
    for name,digest in global_frozen['files'].items():assert sha(P/name)==digest,name
    assert read(R/'runs/frozen.json')['selected']==[],'Original temporal branch must remain empty-frozen.'
    assert read(R/'runs/model_verification_joint_confirmation.json')['passed']
    data=pd.read_csv(P/'lstm_scratch/data/cell_217_train.csv').iloc[:,1:].to_numpy(dtype=np.float64)
    checks=[]
    for cfg in reg['configurations']:
        name=cfg['name'];k=cfg['block']
        for o in reg['origins']:
            path=R/'runs/forecasts'/name/f'{o}.npy';meta=read(path.with_suffix('.json'))
            proof=read(R/'runs/joint_provenance'/name/f'{o}.json')
            assert meta['sha256']==sha(path) and meta['native_sha256']==sha(P/meta['native_path'])
            assert meta['protocol_sha256']==sha(R/'protocol.json')
            assert meta['source_registration_sha256']==sha(R/'source_registration.json')
            assert proof['global_frozen_sha256']==sha(J/'global_frozen.json')
            assert proof['source_sha256']==sha(R/'runtime_joint.py')
            assert proof['source_registration_sha256']==sha(R/'joint_runtime_registration.json')
            assert proof['joint_frozen_sha256']==sha(J/'joint_frozen.json')
            assert proof['original_forecast_meta_sha256']==sha(path.with_suffix('.json'))
            assert proof['scored'] is False
            n=o//k//32*32;past=data[:o];scale=np.maximum(past.mean(0),1.)
            coarse=np.stack([past[a:a+k].mean(0) for a in range(o-n*k,o,k)])
            transformed=coarse if cfg['transform']=='raw' else np.arcsinh(coarse/scale)
            x=np.ascontiguousarray(transformed.T,dtype=np.float32)
            assert hashlib.sha256(x.tobytes()).hexdigest()==meta['input_sha256']
            assert hashlib.sha256(scale.tobytes()).hexdigest()==meta['scale_sha256']
            assert meta['first_visible_index']==o-n*k and meta['last_visible_index']==o-1
            native=np.load(P/meta['native_path'],allow_pickle=False)
            assert native.shape==(9,217,288//k) and np.isfinite(native).all()
            rebuilt=native[4].T.astype(np.float64)
            if cfg['transform']=='asinh':rebuilt=np.sinh(rebuilt)*scale
            rebuilt=np.maximum(rebuilt,0)
            saved=np.load(path,allow_pickle=False)
            assert saved.shape==(288//k,217) and np.isfinite(saved).all() and (saved>=0).all()
            if cfg['transform']=='raw':np.testing.assert_array_equal(rebuilt,saved)
            else:np.testing.assert_allclose(rebuilt,saved,rtol=1e-14,atol=0)
            checks.append(dict(config=name,origin=o,max_abs=float(abs(rebuilt-saved).max()),
                max_relative=float((abs(rebuilt-saved)/np.maximum(abs(saved),1e-30)).max()),
                input_sha_verified=True,provenance_verified=True))
    output=R/'runs/independent_joint_cache_audit.json';assert not output.exists()
    output.write_text(json.dumps(dict(passed=True,checks=checks,cases=len(checks),no_target_scoring=True,
        source_sha256=sha(__file__),joint_runtime_registration_sha256=sha(R/'joint_runtime_registration.json'),
        global_frozen_sha256=sha(J/'global_frozen.json'),original_emptyfreeze_unchanged=True,
        CUDA_repeat_requirement='exact0',inverse_cross_platform_tolerance=dict(rtol=1e-14,atol=0)),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('JOINT_CACHE_AUDIT_PASS',len(checks),flush=True)

if __name__=='__main__':main()
