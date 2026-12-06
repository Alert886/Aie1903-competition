"""Independent raw-draw reconstruction; no calls to native inverse/aggregation helpers."""
from pathlib import Path
import sys,json,hashlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'innovation_20261018'))
import common as c
import numpy as np

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main():
    data=c.Data();future=read(ROOT/'future_registration.json');old=P/'foundation_sundial_20261018';rows=[]
    for path,digest in future['source_sha256'].items():assert c.sha(P/path)==digest,path
    for o in c.ALL+[1728]:
        source=old if o in c.DEV else ROOT;parts=[];records=[]
        x=np.log1p(data.values[o-576:o].T.copy().astype(np.float64)).astype(np.float32)
        changed=data.values.copy();changed[o:]=1e12
        xchanged=np.log1p(changed[o-576:o].T.copy().astype(np.float64)).astype(np.float32)
        assert np.array_equal(x,xchanged);inputsha=hashlib.sha256(x.tobytes()).hexdigest()
        for seed in [42,1903,2026]:
            path=source/'runs/samples/log1p_c576'/str(o)/f'seed{seed}.npy';meta=read(path.with_suffix('.json'))
            assert c.sha(path)==meta['sha256'];assert meta['input_sha256']==inputsha
            assert meta['batch_rng_seeds']==[seed+1000003*o+1009*j for j in range(0,217,8)]
            if source==ROOT:
                assert meta['future_registration_sha256']==c.sha(ROOT/'future_registration.json')
                assert meta['native_protocol_sha256']==c.sha(old/'protocol.json')
                assert meta['native_source_registration_sha256']==c.sha(old/'source_registration.json')
            else:
                assert meta['protocol_sha256']==c.sha(old/'protocol.json')
                assert meta['source_registration_sha256']==c.sha(old/'source_registration.json')
            raw=np.load(path,allow_pickle=False);assert raw.dtype==np.float32 and raw.shape==(217,128,289) and np.isfinite(raw).all()
            with np.errstate(over='raise',invalid='raise'):physical=np.maximum(np.expm1(raw.astype(np.float64)),0)
            assert np.isfinite(physical).all();parts.append(physical)
            single=np.median(physical,axis=1).T;saved=np.load(ROOT/'runs/forecasts'/f'log1p_c576_median_seed{seed}'/f'{o}.npy',allow_pickle=False)
            error=float(abs(single-saved).max());assert np.allclose(single,saved,rtol=1e-14,atol=0)
            records.append(dict(seed=seed,path=path.relative_to(P).as_posix(),sha256=c.sha(path),metadata_sha256=c.sha(path.with_suffix('.json')),single_seed_max_abs=error,negative_draw_count=int((raw<0).sum()),max_physical_draw=float(physical.max())))
        pooled=np.concatenate(parts,axis=1);assert pooled.shape==(217,384,289)
        q=np.median(pooled,axis=1).T;point=ROOT/'runs/forecasts/log1p_c576_median'/f'{o}.npy';saved=np.load(point,allow_pickle=False)
        assert np.allclose(q,saved,rtol=1e-14,atol=0);assert saved.shape==(289,217) and np.isfinite(saved).all() and (saved>=0).all()
        meta=read(point.with_suffix('.json'));assert meta['sha256']==c.sha(point)
        if o in c.DEV:
            assert c.sha(point)==c.sha(old/'runs/forecasts/log1p_c576_median'/f'{o}.npy')
            assert c.sha(point.with_suffix('.json'))==c.sha((old/'runs/forecasts/log1p_c576_median'/f'{o}.json'))
        else:
            assert meta['protocol_sha256']==c.sha(ROOT/'protocol.json') and meta['frozen_sha256']==c.sha(ROOT/'runs/frozen.json')
            for e in meta['input_records']:
                p=P/e['path'];assert c.sha(p)==e['sha256'] and c.sha(p.with_suffix('.json'))==e['metadata_sha256']
        rows.append(dict(origin=o,input_float32_sha256=inputsha,samples=records,pooled_median_max_abs=float(abs(q-saved).max()),pooled_median_max_relative=float(np.max(abs(q-saved)/np.maximum(abs(saved),1))),saved_point_sha256=c.sha(point),prefix_input_exact=True,step289_included=True))
    verification=read(ROOT/'runs/future_verification.json');assert verification['passed'] and verification['reload_max_error']==0
    assert all(r['prefix_mutation_max_error']==0 and r['step289_max_error']==0 for r in verification['checks'])
    c.write_json(ROOT/'runs/sample_audit.json',dict(passed=True,source_sha256=c.sha(Path(__file__)),future_registration_sha256=c.sha(ROOT/'future_registration.json'),rows=rows,
        median_definition='NumPy median: average of middle two after pooling384; never average seed medians',inverse='float64 expm1, then floor0 on each draw; overflow is failure',
        cross_platform_inverse_tolerance=dict(rtol=1e-14,atol=0,reason='Previously observed Windows/Linux expm1 final-bit differences; model repeat/reload and all input/sample/source hashes remain exact.'),GPU_repeat_and_reload_max_abs=0))
    print('RAW_SAMPLE_AUDIT_PASS',len(rows),flush=True)
if __name__=='__main__':main()
