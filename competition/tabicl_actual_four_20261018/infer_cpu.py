"""One shared LightGBM raw_c576 expert, CPU only, after global freeze."""
import sys,time,hashlib,importlib.metadata as metadata
sys.dont_write_bytecode=True
import actual_four as a
import run_tabicl as r
import numpy as np

def main():
    p,_=a.guard();global_path=a.P/'structure_round_20261018/global_frozen.json';global_frozen=a.read(global_path)
    assert any(x['folder']==a.R.name and x['name']==p['proposal']['name'] for x in global_frozen['ordered_candidates'])
    assert not (a.R/'runs/model_verification.json').exists();r.guard(False)
    cfg=next(c for c in r.read(r.ROOT/'protocol.json')['inputs'] if c['name']=='raw_c576');data=a.c.Data();checks=[]
    for o in a.c.CONF+[1728]:
        tables=[r.table(data.values,data.timestamps,o,j,cfg) for j in range(217)];changed=data.values.copy();changed[o:]=1e12
        for j,parts in enumerate(tables):assert r.feature_hash(parts)==r.feature_hash(r.table(changed,data.timestamps,o,j,cfg))
        start=time.perf_counter();raw=np.stack([r.estimate(*parts[:3],'lightgbm','cpu') for parts in tables],axis=1);out=r.inverse(raw,'raw')
        again=r.estimate(*tables[0][:3],'lightgbm','cpu');assert np.array_equal(again,raw[:,0])
        dest=a.OLD/'runs/forecasts/lightgbm_raw_c576'/f'{o}.npy';assert not dest.exists();dest.parent.mkdir(parents=True,exist_ok=True);np.save(dest,out)
        meta=dict(config=cfg,family='lightgbm',origin=o,seed=42,sha256=a.c.sha(dest),shape=list(out.shape),seconds=time.perf_counter()-start,peak_bytes=None,feature_sha256=[r.feature_hash(parts) for parts in tables],protocol_sha256=a.c.sha(a.OLD/'protocol.json'),source_registration_sha256=a.c.sha(a.OLD/'source_registration.json'),reload_first_cell_max_error=0,future_mutation_all217_features_exact=True,inference_entrypoint='tabicl_actual_four_20261018/infer_cpu.py',entrypoint_sha256=a.c.sha(__file__),entrypoint_protocol_sha256=a.c.sha(a.R/'protocol.json'),global_frozen_sha256=a.c.sha(global_path))
        a.write(dest.with_suffix('.json'),meta);checks.append(meta);print('SHARED_CPU_FORECAST',o,meta['seconds'],flush=True)
    import torch
    assert not torch.cuda.is_initialized()
    a.write(a.R/'runs/model_verification.json',dict(passed=True,checks=checks,CPU_only=True,CUDA_initialized=False,protocol_sha256=a.c.sha(a.R/'protocol.json'),global_frozen_sha256=a.c.sha(global_path),versions={n:metadata.version(n) for n in ['tabicl','lightgbm','numpy','pandas','scikit-learn']},no_foundation_inference=True))
    print('SHARED_CPU_INFERENCE_DONE',flush=True)

if __name__=='__main__':main()
