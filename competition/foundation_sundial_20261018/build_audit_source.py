"""Create independent forecast/formula/metric checks for pooled Sundial draws."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
source=(PROJECT/'foundation_t0_20261018/audit_t0.py').read_text(encoding='utf-8').replace('import fit_t0_fixed as f','import fit_sundial as f')
source=source.replace("native=np.load(f.ROOT/'runs/forecasts'/row['structure']/f'{o}.npy',allow_pickle=False);q=native[:,10,:].T","q=np.load(f.ROOT/'runs/forecasts'/row['structure']/f'{o}.npy',allow_pickle=False)")
source=source.replace('f.median(structure,o)','f.expert(structure,o)').replace('all30_DEV','all54_DEV')
source=source.replace("frozen=f.frozen();data=f.c.Data();dev=f.read(f.ROOT/'runs/development.json');checks=[]","frozen=f.frozen();data=f.c.Data();dev=f.read(f.ROOT/'runs/development.json');checks=[];aggregation=check_aggregation(f.c.DEV,data)")
source=source.replace('passed=True,all54_DEV=checks','passed=True,sample_aggregation=aggregation,all54_DEV=checks')
extra='''def check_aggregation(origins,data):
    records=[];p=f.read(f.ROOT/'protocol.json')
    for cfg in p['configs']:
        for o in origins:
            samples=[]
            for seed in [42,1903,2026]:
                path=f.ROOT/'runs/samples'/cfg['name']/str(o)/f'seed{seed}.npy';meta=f.read(path.with_suffix('.json'))
                assert meta['sha256']==f.c.sha(path) and meta['protocol_sha256']==f.c.sha(f.ROOT/'protocol.json') and meta['source_registration_sha256']==f.c.sha(f.ROOT/'source_registration.json')
                import hashlib
                x=f.runtime.inputs(data.values,o,cfg);assert hashlib.sha256(x.tobytes()).hexdigest()==meta['input_sha256']
                raw=np.load(path,allow_pickle=False);assert raw.shape==(217,128,289) and raw.dtype==np.float32
                restored=raw.astype(np.float64)
                with np.errstate(over='raise',invalid='raise'):
                    if cfg['transform']=='log1p':restored=np.expm1(restored)
                restored=np.maximum(restored,0);assert np.isfinite(restored).all();samples.append(restored)
                for decision in ['mean','median']:
                    q=(restored.mean(1) if decision=='mean' else np.median(restored,axis=1)).T
                    saved=np.load(f.ROOT/'runs/forecasts'/f"{cfg['name']}_{decision}_seed{seed}"/f'{o}.npy',allow_pickle=False);assert np.allclose(q,saved,rtol=1e-12,atol=1e-8)
            combined=np.concatenate(samples,axis=1);assert combined.shape==(217,384,289)
            errors={}
            for decision in ['mean','median']:
                q=(combined.mean(1) if decision=='mean' else np.median(combined,axis=1)).T;saved=f.expert(cfg['name']+'_'+decision,o)
                assert np.allclose(q,saved,rtol=1e-12,atol=1e-8);errors[decision]=float(abs(q-saved).max())
            records.append(dict(config=cfg['name'],origin=o,pooled_draws=384,errors=errors,median_definition='NumPy even-count midpoint average; concatenate seeds first'))
    return records

'''
source=source.replace('def main():',extra+'def main():')
compile(source,'audit_sundial.py','exec');assert not (ROOT/'audit_sundial.py').exists();(ROOT/'audit_sundial.py').write_text(source,encoding='utf-8');print('AUDIT_SOURCE_CREATED')
