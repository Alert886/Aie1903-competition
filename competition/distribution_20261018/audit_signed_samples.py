"""Independently restore all new signed-Sundial point forecasts from raw draws."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;S=P/'signed_sundial_20261018'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    reg=read(S/'future_registration.json');fv=read(S/'runs/future_verification.json')
    assert reg['seeds']==[42,1903,2026] and reg['samples_per_seed']==128
    assert fv['passed'] and fv['reload_max_error']==0 and fv['future_registration_sha256']==sha(S/'future_registration.json')
    assert all(v['prefix_mutation_max_error']==v['step289_max_error']==0 for v in fv['checks'])
    for path,h in reg['source_sha256'].items():assert sha(P/path)==h,path
    checks=[]
    for o in [576,1152,1439,1728]:
        pooled=[];seed_errors=[]
        for seed in reg['seeds']:
            f=S/f'runs/samples/log1p_c576/{o}/seed{seed}.npy';m=read(f.with_suffix('.json'))
            assert m['future_registration_sha256']==sha(S/'future_registration.json')
            assert m['native_protocol_sha256']==sha(P/'foundation_sundial_20261018/protocol.json')
            assert m['sha256']==sha(f)
            raw=np.load(f,allow_pickle=False);assert raw.shape==(217,128,289) and np.isfinite(raw).all()
            values=np.maximum(np.expm1(raw.astype(np.float64)),0)
            assert np.isfinite(values).all()
            expected=np.load(S/f'runs/forecasts/log1p_c576_median_seed{seed}/{o}.npy',allow_pickle=False)
            restored=np.median(values,axis=1).T
            # Linux/Windows float64 expm1 may differ by a few ulps. This is
            # numerical restoration tolerance, separate from the1e-8 score rule.
            assert np.allclose(restored,expected,rtol=1e-14,atol=0)
            seed_errors.append(float(abs(restored-expected).max()))
            pooled.append(values)
        q=np.median(np.concatenate(pooled,axis=1),axis=1).T
        point=S/f'runs/forecasts/log1p_c576_median/{o}.npy';meta=read(point.with_suffix('.json'))
        assert meta['sha256']==sha(point) and meta['pooled_samples']==384
        expected=np.load(point,allow_pickle=False)
        assert np.allclose(q,expected,rtol=1e-14,atol=0)
        checks.append(dict(origin=o,pooled_max_abs_difference=float(abs(q-expected).max()),
            seed_max_abs_differences=seed_errors,point_sha256=sha(point)))
        print('SIGNED_SAMPLE_RESTORE_PASS',o,flush=True)
    for o in [720,864,1008]:
        for ext in ['.npy','.json']:
            relative=f'runs/forecasts/log1p_c576_median/{o}{ext}'
            assert sha(S/relative)==sha(P/'foundation_sundial_20261018'/relative)
    out=dict(passed=True,source_sha256=sha(Path(__file__)),future_registration_sha256=sha(S/'future_registration.json'),
        raw_draw_files=12,pooled_point_checks=checks,DEV_copy_byte_identical=True,
        future_and_reload_checks_reverified_from_bound_record=True,reran_GPU=False,
        restoration_relative_tolerance=1e-14,restoration_absolute_tolerance=0,
        numerical_note='Initial exact cross-OS expm1 assertion differed by1.862645149230957e-9 at approximately10.19million. No predictions, protocol, recipe or scoring tolerance changed.')
    (ROOT/'signed_samples_independent_audit.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
