"""Pinned t0-gamma, fixed uni/joint and known-time covariates only."""
from pathlib import Path
import sys,os,json,time,argparse,importlib.metadata as metadata
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'))
import common as c
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):c.write_json(p,x)
def guard(checkpoint=True):
    p=read(ROOT/'protocol.json');reg=read(ROOT/'source_registration.json')
    assert p['data']==c.Data().fingerprint and reg['protocol_sha256']==c.sha(ROOT/'protocol.json')
    for group in ['source_sha256','development_input_sha256']:
        for path,h in reg[group].items():assert c.sha(PROJECT/path)==h,path
    if checkpoint:
        for name,info in p['checkpoint']['files'].items():
            path=ROOT/'checkpoint'/name;assert path.stat().st_size==info['bytes'] and c.sha(path)==info['sha256']
    return p,reg
def inputs(values,timestamps,o,cfg):
    assert o>=576 and len(timestamps)>=o+289
    x=values[o-576:o].T.copy().astype(np.float32);assert x.shape==(217,576)
    stamp=timestamps[o-576:o+289]
    assert len(stamp)==865 and all(np.diff(stamp.values)==np.timedelta64(5,'m'))
    minute=np.asarray(stamp.hour*60+stamp.minute,dtype=np.float64)
    calendar=np.stack([np.sin(2*np.pi*minute/1440),np.cos(2*np.pi*minute/1440)]).astype(np.float32)
    return x,calendar if cfg['calendar'] else None
def forward(model,x,calendar,cfg,p):
    import torch
    opts={k:p['inference'][k] for k in ['trim_leading_missing','symmetric_averaging','clip_nonnegative','snap_integers']}
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic();chunks=[]
    with torch.inference_mode(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        batch=p['inference']['uni_batch'] if cfg['group']=='uni' else 217
        for j in range(0,217,batch):
            v=x[j:j+batch];target=v[:,None,:] if cfg['group']=='uni' else v[None,:,:]
            cov=None if calendar is None else np.broadcast_to(calendar,(target.shape[0],2,865)).copy()
            result=model.predict(torch.as_tensor(target,device='cuda'),horizon=289,quantile_levels=p['inference']['quantiles'],future_covariates=None if cov is None else torch.as_tensor(cov,device='cuda'),**opts)
            raw=result.quantiles
            if hasattr(raw,'detach'):raw=raw.detach().cpu().numpy()
            raw=np.asarray(raw);assert raw.shape==(*target.shape[:2],289,21),raw.shape
            chunks.append(raw.reshape(-1,289,21).transpose(0,2,1).astype(np.float64))
    torch.cuda.synchronize();result=np.concatenate(chunks,axis=0)
    assert result.shape==(217,21,289) and np.isfinite(result).all() and (result>=0).all()
    return result,dict(inference_seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),native_shape=list(result.shape))
def save(o,cfg,result,stats,p,parameters):
    folder=ROOT/'runs/forecasts'/cfg['name'];folder.mkdir(parents=True,exist_ok=True);path=folder/f'{o}.npy';assert not path.exists();np.save(path,result)
    write(path.with_suffix('.json'),dict(origin=o,config=cfg,quantiles=p['inference']['quantiles'],sha256=c.sha(path),protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json'),prefix_mutation=True,known_calendar_only=True,parameters=parameters,**stats))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['dev','confirmation']);a=ap.parse_args();p,reg=guard()
    if a.mode=='confirmation':
        frozen=read(ROOT/'runs/frozen.json');assert frozen['selected'] and frozen['source_registration_sha256']==c.sha(ROOT/'source_registration.json')
        names={r['structure'] for r in frozen['selected']};cfgs=[r for r in p['configs'] if r['name'] in names];origins=c.CONF+[1728]
    else:cfgs=p['configs'];origins=c.DEV
    import torch,gc,t0
    from t0 import T0Forecaster
    assert metadata.version('tfc-t0')=='0.6.0';assert metadata.version('rotary-embedding-torch')=='0.8.9'
    torch.manual_seed(42);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.monotonic();model=T0Forecaster.from_pretrained(str(ROOT/'checkpoint'),local_files_only=True,token=False).to('cuda').eval();torch.cuda.synchronize();load_seconds=time.monotonic()-start
    parameters=sum(v.numel() for v in model.parameters());assert next(model.parameters()).dtype==torch.float32
    installed=Path(t0.__file__).parent
    installed_hashes={path.relative_to(installed).as_posix():c.sha(path) for path in installed.rglob('*.py')}
    if a.mode=='dev':
        write(ROOT/'environment_runtime.json',dict(python=sys.version,versions={n:metadata.version(n) for n in ['torch','numpy','tfc-t0','rotary-embedding-torch','einops','huggingface-hub','safetensors']},parameters=parameters,dtype=str(next(model.parameters()).dtype),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),load_seconds=load_seconds,installed_t0_source_sha256=installed_hashes))
    else:assert installed_hashes==read(ROOT/'environment_runtime.json')['installed_t0_source_sha256']
    data=c.Data();checks=[];references={}
    for cfg in cfgs:
        for o in origins:
            path=ROOT/'runs/forecasts'/cfg['name']/f'{o}.npy'
            if path.exists():
                meta=read(path.with_suffix('.json'));assert meta['sha256']==c.sha(path) and meta['protocol_sha256']==c.sha(ROOT/'protocol.json') and meta['source_registration_sha256']==c.sha(ROOT/'source_registration.json');continue
            x,cal=inputs(data.values,data.timestamps,o,cfg);altered=data.values.copy();altered[o:]=1e12
            changed,changedcal=inputs(altered,data.timestamps,o,cfg);assert np.array_equal(x,changed) and (cal is None or np.array_equal(cal,changedcal))
            result,stats=forward(model,x,cal,cfg,p);save(o,cfg,result,stats,p,parameters)
            if o==720:
                again,_=forward(model,changed,changedcal,cfg,p);assert np.array_equal(again,result)
                checks.append(dict(config=cfg['name'],origin=o,actual_future_mutation_max_error=float(abs(again-result).max()),step289_max_error=float(abs(again[:,:,-1]-result[:,:,-1]).max()),calendar_values_unchanged=True));references[cfg['name']]=result
            print('FORECAST',cfg['name'],o,stats,flush=True)
    if a.mode=='dev':
        del model;gc.collect();torch.cuda.empty_cache()
        model=T0Forecaster.from_pretrained(str(ROOT/'checkpoint'),local_files_only=True,token=False).to('cuda').eval();reloads=[]
        for cfg in cfgs:
            reference=references.get(cfg['name'])
            if reference is None:reference=np.load(ROOT/'runs/forecasts'/cfg['name']/'720.npy',allow_pickle=False)
            x,cal=inputs(data.values,data.timestamps,720,cfg);again,_=forward(model,x,cal,cfg,p);assert np.array_equal(again,reference)
            reloads.append(dict(config=cfg['name'],checkpoint_reload_max_error=float(abs(again-reference).max()),step289_max_error=float(abs(again[:,:,-1]-reference[:,:,-1]).max())))
        write(ROOT/'runs/model_verification.json',dict(passed=True,prefix_mutation_checks=checks,reloads=reloads,native_quantile_count=21,checkpoint_sha256=p['checkpoint']['files']['model.safetensors']['sha256'],protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json')))
    print('DONE',a.mode,flush=True)
if __name__=='__main__':main()
