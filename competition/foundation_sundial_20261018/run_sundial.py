"""Fixed Sundial sampling; all seeds pooled before point-decision selection."""
from pathlib import Path
import os,sys,json,time,hashlib,argparse,importlib.metadata as metadata
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4');sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'))
import common as c
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):c.write_json(p,x)
def guard(checkpoint=True):
    p=read(ROOT/'protocol.json');reg=read(ROOT/'source_registration.json');assert p['data']==c.Data().fingerprint and reg['protocol_sha256']==c.sha(ROOT/'protocol.json')
    for group in ['source_sha256','development_input_sha256']:
        for path,h in reg[group].items():assert c.sha(PROJECT/path)==h,path
    if checkpoint:
        m=p['model'];path=ROOT/'checkpoint/model.safetensors';assert path.stat().st_size==m['bytes'] and c.sha(path)==m['sha256']
        for name,digest in m['reviewed_source_sha256'].items():assert c.sha(ROOT/'checkpoint'/name)==digest,name
    return p,reg
def inputs(values,o,cfg):
    assert o>=cfg['context'];x=values[o-cfg['context']:o].T.copy().astype(np.float64)
    if cfg['transform']=='log1p':x=np.log1p(x)
    assert x.shape==(217,cfg['context']) and np.isfinite(x).all();return x.astype(np.float32)
def seed_for(seed,origin,start_cell):return int(seed+1000003*origin+1009*start_cell)
def physical(samples,transform):
    a=samples.astype(np.float64)
    with np.errstate(over='raise',invalid='raise'):
        if transform=='log1p':a=np.expm1(a)
        elif transform!='raw':raise ValueError(transform)
    assert np.isfinite(a).all(),'Nonfinite inverse transform; configuration must fail, never upper-clip'
    return np.maximum(a,0)
def settings():
    import torch
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def model_load(device):
    import torch
    from transformers import AutoModelForCausalLM
    assert metadata.version('transformers')=='4.40.1' and metadata.version('huggingface-hub')=='0.24.7' and metadata.version('tokenizers')=='0.19.1'
    model=AutoModelForCausalLM.from_pretrained(str(ROOT/'checkpoint'),local_files_only=True,trust_remote_code=True,use_safetensors=True).to(device).eval()
    assert next(model.parameters()).dtype==torch.float32 and model.config.num_sampling_steps==50 and model.config.output_token_lens==[720]
    return model
def forward(model,x,seed,o,p,device='cuda',smoke=False):
    import torch
    from deterministic_median import DeterministicMedian
    settings();chunks=[];batch=p['inference']['batch_size'];ns=2 if smoke else p['inference']['samples_per_seed']
    n=1 if smoke else 217
    if device=='cuda':torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    start=time.monotonic()
    with torch.inference_mode(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),DeterministicMedian():
        for j in range(0,n,batch):
            key=seed_for(seed,o,j);torch.manual_seed(key)
            if device=='cuda':torch.cuda.manual_seed_all(key)
            target=torch.as_tensor(x[j:min(j+batch,n)],device=device)
            result=model.generate(target,max_new_tokens=289,num_samples=ns,revin=True,use_cache=True)
            a=result.detach().cpu().numpy();assert a.shape==(target.shape[0],ns,289),a.shape
            assert a.dtype==np.float32 and np.isfinite(a).all();chunks.append(a)
    if device=='cuda':torch.cuda.synchronize()
    raw=np.concatenate(chunks,0);assert raw.shape==(n,ns,289)
    return raw,dict(inference_seconds=time.monotonic()-start,peak_bytes=None if device=='cpu' else torch.cuda.max_memory_allocated(),sample_shape=list(raw.shape),fixed_batch_size=batch)
def sample_path(cfg,o,seed):return ROOT/'runs/samples'/cfg['name']/str(o)/f'seed{seed}.npy'
def save_samples(cfg,o,seed,raw,stats):
    path=sample_path(cfg,o,seed);path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists();np.save(path,raw)
    write(path.with_suffix('.json'),dict(origin=o,config=cfg,seed=seed,sha256=c.sha(path),protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json'),**stats))
def pooled(cfg,o,p):
    draws=[];sample_records=[]
    for seed in p['inference']['seeds']:
        path=sample_path(cfg,o,seed);meta=read(path.with_suffix('.json'));assert meta['sha256']==c.sha(path) and meta['protocol_sha256']==c.sha(ROOT/'protocol.json') and meta['source_registration_sha256']==c.sha(ROOT/'source_registration.json')
        raw=np.load(path,allow_pickle=False);assert raw.shape==(217,128,289);values=physical(raw,cfg['transform']);draws.append(values)
        sample_records.append(dict(path=path.relative_to(PROJECT).as_posix(),sha256=c.sha(path),metadata_sha256=c.sha(path.with_suffix('.json')),input_sha256=meta['input_sha256'],seed=seed,negative_raw_draws=int((raw<0).sum()),max_inverse_draw=float(values.max())))
        for decision in ['mean','median']:
            point=(values.mean(1) if decision=='mean' else np.median(values,axis=1)).T
            folder=ROOT/'runs/forecasts'/f"{cfg['name']}_{decision}_seed{seed}";folder.mkdir(parents=True,exist_ok=True);np.save(folder/f'{o}.npy',point)
    values=np.concatenate(draws,axis=1);assert values.shape==(217,384,289)
    for decision in ['mean','median']:
        point=(values.mean(1) if decision=='mean' else np.median(values,axis=1)).T;assert point.shape==(289,217) and np.isfinite(point).all() and (point>=0).all()
        folder=ROOT/'runs/forecasts'/f"{cfg['name']}_{decision}";folder.mkdir(parents=True,exist_ok=True);path=folder/f'{o}.npy';assert not path.exists();np.save(path,point)
        write(path.with_suffix('.json'),dict(origin=o,config=cfg,decision=decision,sha256=c.sha(path),protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json'),seeds=p['inference']['seeds'],pooled_samples=384,project_draws_before_aggregation=True,input_records=sample_records,prefix_mutation=True))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['smoke','dev','confirmation']);a=ap.parse_args();p,reg=guard();settings()
    if a.mode=='smoke':
        model=model_load('cpu');cfg=p['configs'][0];data=c.Data();x=inputs(data.values,720,cfg)
        raw,stats=forward(model,x,42,720,p,'cpu',True);again,_=forward(model,x,42,720,p,'cpu',True);assert np.array_equal(raw,again)
        write(ROOT/'runs/cpu_smoke.json',dict(passed=True,shape=list(raw.shape),max_repeat_error=float(abs(raw-again).max()),parameters=sum(t.numel() for t in model.parameters()),protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json'),**stats));print('CPU_SMOKE_PASS',raw.shape,flush=True);return
    assert read(ROOT/'runs/cpu_smoke.json')['passed']
    if a.mode=='confirmation':
        frozen=read(ROOT/'runs/frozen.json');assert frozen['selected'] and frozen['source_registration_sha256']==c.sha(ROOT/'source_registration.json')
        names={row['structure'].rsplit('_',1)[0] for row in frozen['selected']};cfgs=[cfg for cfg in p['configs'] if cfg['name'] in names];origins=c.CONF+[1728]
    else:cfgs=p['configs'];origins=c.DEV
    import torch,gc
    start=time.monotonic();model=model_load('cuda');torch.cuda.synchronize();loadseconds=time.monotonic()-start
    if a.mode=='dev':write(ROOT/'environment_runtime.json',dict(python=sys.version,versions={n:metadata.version(n) for n in ['torch','numpy','transformers','huggingface-hub','tokenizers','safetensors']},parameters=sum(v.numel() for v in model.parameters()),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),load_seconds=loadseconds,dtype='float32'))
    data=c.Data();checks=[]
    for cfg in cfgs:
        for o in origins:
            x=inputs(data.values,o,cfg);changed=data.values.copy();changed[o:]=1e12;x2=inputs(changed,o,cfg);assert np.array_equal(x,x2)
            for seed in p['inference']['seeds']:
                path=sample_path(cfg,o,seed)
                if path.exists():
                    meta=read(path.with_suffix('.json'));assert meta['sha256']==c.sha(path) and meta['protocol_sha256']==c.sha(ROOT/'protocol.json') and meta['source_registration_sha256']==c.sha(ROOT/'source_registration.json');continue
                raw,stats=forward(model,x,seed,o,p);physical(raw,cfg['transform']);stats['input_sha256']=hashlib.sha256(x.tobytes()).hexdigest();stats['batch_rng_seeds']=[seed_for(seed,o,j) for j in range(0,217,p['inference']['batch_size'])];save_samples(cfg,o,seed,raw,stats)
                if o==720 and seed==42:
                    again,_=forward(model,x2,seed,o,p);assert np.array_equal(raw,again)
                    checks.append(dict(config=cfg['name'],origin=o,seed=seed,future_mutation_max_error=float(abs(raw-again).max()),step289_max_error=float(abs(raw[:,:,-1]-again[:,:,-1]).max())))
                print('SAMPLES',cfg['name'],o,seed,stats,flush=True)
            pooled(cfg,o,p)
    if a.mode=='dev':
        del model;gc.collect();torch.cuda.empty_cache();model=model_load('cuda');reloads=[]
        for cfg in cfgs:
            x=inputs(data.values,720,cfg);again,_=forward(model,x,42,720,p);saved=np.load(sample_path(cfg,720,42),allow_pickle=False);assert np.array_equal(saved,again)
            reloads.append(dict(config=cfg['name'],checkpoint_reload_max_error=float(abs(again-saved).max()),step289_max_error=float(abs(again[:,:,-1]-saved[:,:,-1]).max())))
        write(ROOT/'runs/model_verification.json',dict(passed=True,prefix_mutation_checks=checks,reloads=reloads,three_seeds_pooled_before_selection=True,source_registration_sha256=c.sha(ROOT/'source_registration.json'),protocol_sha256=c.sha(ROOT/'protocol.json')))
    print('DONE',a.mode,flush=True)
if __name__=='__main__':main()
