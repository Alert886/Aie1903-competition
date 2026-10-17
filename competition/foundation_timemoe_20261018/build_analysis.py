"""Generate new experiment-local analysis from audited fixed predecessor; never edits it."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
text=(P/'foundation_sundial_20261018/fit_sundial.py').read_text(encoding='utf-8')
text=text.replace('Eight fixed Sundial sampling experts','Eight fixed Time-MoE point experts').replace('import run_sundial as runtime','import run_timemoe as runtime')
text=text.replace("STRUCTURES=[r['name']+'_'+decision for r in read(ROOT/'protocol.json')['configs'] for decision in ['mean','median']]","STRUCTURES=[r['name'] for r in read(ROOT/'protocol.json')['configs']]")
start=text.index('def expert(');end=text.index('\ndef direction',start)
text=text[:start]+'''def expert(structure,o):
    path=ROOT/'runs/forecasts'/structure/f'{o}.npy';meta=read(path.with_suffix('.json'))
    assert meta['sha256']==c.sha(path) and meta['protocol_sha256']==c.sha(ROOT/'protocol.json') and meta['source_registration_sha256']==c.sha(ROOT/'source_registration.json') and meta['prefix_only']
    assert c.sha(PROJECT/meta['native_path'])==meta['native_sha256']
    result=np.load(path,allow_pickle=False);assert result.shape==(289,217) and np.isfinite(result).all() and (result>=0).all();return result
''' +text[end:]
dest=ROOT/'fit_timemoe.py';assert not dest.exists();compile(text,str(dest),'exec');dest.write_text(text,encoding='utf-8')
audit=(P/'foundation_sundial_20261018/audit_sundial.py').read_text(encoding='utf-8').replace('import fit_sundial as f','import fit_timemoe as f')
start=audit.index('def check_aggregation(');end=audit.index('\ndef main()',start)
audit=audit[:start]+'''def check_restoration(origins,data):
    records=[];p=f.read(f.ROOT/'protocol.json')
    for cfg in p['configs']:
        for o in origins:
            path=f.ROOT/'runs/forecasts'/cfg['name']/f'{o}.npy';meta=f.read(path.with_suffix('.json'))
            raw=np.load(f.PROJECT/meta['native_path'],allow_pickle=False);assert raw.shape==(217,289) and raw.dtype==np.float32 and f.c.sha(f.PROJECT/meta['native_path'])==meta['native_sha256']
            x=np.array(data.values[o-cfg['context']:o].T,dtype=np.float64,copy=True)
            if cfg['transform']=='log1p':x=np.log1p(x)
            mean=x.mean(-1,keepdims=True);scale=np.maximum(x.std(-1,keepdims=True,ddof=1),1e-8);norm=((x-mean)/scale).astype(np.float32)
            for arr,key in [(norm,'normalized_input_sha256'),(mean,'mean_sha256'),(scale,'scale_sha256')]:assert f.runtime.array_sha(arr)==meta[key]
            point=raw.astype(np.float64)*scale+mean
            with np.errstate(over='raise',invalid='raise'):
                if cfg['transform']=='log1p':point=np.expm1(point)
            point=np.maximum(point,0).T;saved=f.expert(cfg['name'],o);assert np.allclose(point,saved,rtol=1e-14,atol=0)
            records.append(dict(config=cfg['name'],origin=o,max_restore_error=float(abs(point-saved).max()),native_shape=list(raw.shape),input_hash_verified=True))
    return records
''' +audit[end:]
audit=audit.replace('aggregation=check_aggregation(f.c.DEV,data)','aggregation=check_restoration(f.c.DEV,data)').replace('sample_aggregation=aggregation','point_restoration=aggregation')
dest=ROOT/'audit_timemoe.py';assert not dest.exists();compile(audit,str(dest),'exec');dest.write_text(audit,encoding='utf-8')
print('ANALYSIS_GENERATED')
