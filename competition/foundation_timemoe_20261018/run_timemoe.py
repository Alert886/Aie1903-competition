"""Pinned official deterministic Time-MoE point forecasts with prefix-only scaling."""
from pathlib import Path
import sys,os,json,time,hashlib,argparse,importlib.metadata as metadata
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4');sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'));import common as c
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):c.write_json(p,v)
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def guard(checkpoint=True):
    p=read(ROOT/'protocol.json');r=read(ROOT/'source_registration.json');assert p['data']==c.Data().fingerprint and r['protocol_sha256']==c.sha(ROOT/'protocol.json')
    for key in ['source_sha256','development_input_sha256']:
        for path,h in r[key].items():assert c.sha(PROJECT/path)==h,path
    if checkpoint:
        for size,m in p['models'].items():
            path=ROOT/'checkpoint'/size/'model.safetensors';assert path.stat().st_size==m['bytes'] and c.sha(path)==m['sha256']
            for n,h in m['source_sha256'].items():assert c.sha(ROOT/'checkpoint'/size/n)==h,n
    return p,r
def inputs(values,o,cfg):
    assert o>=cfg['context'];x=np.array(values[o-cfg['context']:o].T,dtype=np.float64,copy=True,order='C')
    if cfg['transform']=='log1p':x=np.log1p(x)
    mean=x.mean(-1,keepdims=True);scale=np.maximum(x.std(-1,keepdims=True,ddof=1),1e-8);norm=((x-mean)/scale).astype(np.float32)
    assert norm.shape==(217,cfg['context']) and np.isfinite(norm).all();return norm,mean,scale
def restore(raw,mean,scale,transform):
    a=raw.astype(np.float64)*scale+mean
    with np.errstate(over='raise',invalid='raise'):
        if transform=='log1p':a=np.expm1(a)
        elif transform!='raw':raise ValueError(transform)
    assert np.isfinite(a).all(),'inverse overflow: configuration fails, no hidden upper clamp'
    return np.maximum(a,0).T
def settings():
    import torch
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.manual_seed(42)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(42)
def model_load(size,device):
    import torch
    from transformers import AutoModelForCausalLM
    assert metadata.version('transformers')=='4.40.1'
    model=AutoModelForCausalLM.from_pretrained(str(ROOT/'checkpoint'/size),local_files_only=True,trust_remote_code=True,use_safetensors=True,torch_dtype=torch.float32,attn_implementation='eager').to(device).eval()
    assert next(model.parameters()).dtype==torch.float32 and model.config.horizon_lengths==[1,8,32,64] and model.config._attn_implementation=='eager';return model
def forward(model,x,p,device='cuda',smoke=False):
    import torch
    settings();n=1 if smoke else 217;batch=p['inference']['batch_size'];before=x.copy();out=[];shapes=[]
    if device=='cuda':torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    start=time.monotonic()
    with torch.inference_mode():
        for j in range(0,n,batch):
            t=torch.as_tensor(x[j:min(j+batch,n)],device=device);y=model.generate(t,max_new_tokens=289,do_sample=False,use_cache=True)
            a=y.detach().cpu().numpy();assert a.shape==(t.shape[0],x.shape[1]+289) and a.dtype==np.float32 and np.isfinite(a).all(),a.shape
            assert np.array_equal(a[:,:x.shape[1]],x[j:min(j+batch,n)]);out.append(a[:,-289:].copy());shapes.append(list(a.shape))
    if device=='cuda':torch.cuda.synchronize()
    assert np.array_equal(before,x);raw=np.concatenate(out);assert raw.shape==(n,289)
    return raw,dict(inference_seconds=time.monotonic()-start,peak_bytes=None if device=='cpu' else torch.cuda.max_memory_allocated(),full_output_shapes=shapes,prefix_output_exact=True,input_unchanged=True)
def raw_path(cfg,o):return ROOT/'runs/native'/cfg['name']/f'{o}.npy'
def save(cfg,o,raw,mean,scale,x,stats):
    path=raw_path(cfg,o);path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists();np.save(path,raw)
    point=restore(raw,mean,scale,cfg['transform']);dest=ROOT/'runs/forecasts'/cfg['name']/f'{o}.npy';dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();np.save(dest,point)
    meta=dict(config=cfg,origin=o,protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json'),normalized_input_sha256=array_sha(x),mean_sha256=array_sha(mean),scale_sha256=array_sha(scale),native_path=path.relative_to(PROJECT).as_posix(),native_sha256=c.sha(path),sha256=c.sha(dest),normalized_output_shape=list(raw.shape),point_shape=list(point.shape),prefix_only=True,**stats)
    write(dest.with_suffix('.json'),meta);return meta
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['smoke','dev','confirmation']);a=ap.parse_args();p,_=guard();settings();data=c.Data();checks=[];env=[]
    if a.mode=='confirmation':
        frozen=read(ROOT/'runs/frozen.json');assert frozen['selected'] and frozen['source_registration_sha256']==c.sha(ROOT/'source_registration.json');names={r['structure'] for r in frozen['selected']};cfgs=[r for r in p['configs'] if r['name'] in names];origins=c.CONF+[1728]
    else:cfgs=p['configs'];origins=c.DEV
    import torch,gc
    if a.mode=='smoke':
        for size in p['models']:
            model=model_load(size,'cpu');cfg=next(r for r in cfgs if r['model']==size);x,_,_=inputs(data.values,720,cfg)
            y,stats=forward(model,x,p,'cpu',True);repeat,_=forward(model,x,p,'cpu',True);assert np.array_equal(y,repeat)
            checks.append(dict(model=size,shape=list(y.shape),repeat_max_error=float(abs(y-repeat).max()),parameters=sum(v.numel() for v in model.parameters()),**stats));del model;gc.collect()
        write(ROOT/'runs/cpu_smoke.json',dict(passed=True,models=checks,protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json')));print('CPU_SMOKE_PASS',flush=True);return
    assert read(ROOT/'runs/cpu_smoke.json')['passed']
    for size in sorted({r['model'] for r in cfgs}):
        start=time.monotonic();model=model_load(size,'cuda');torch.cuda.synchronize();env.append(dict(model=size,parameters=sum(v.numel() for v in model.parameters()),load_seconds=time.monotonic()-start))
        selected=[r for r in cfgs if r['model']==size]
        for cfg in selected:
            for o in origins:
                x,mean,scale=inputs(data.values,o,cfg);changed=data.values.copy();changed[o:]=1e12;x2,m2,s2=inputs(changed,o,cfg);assert all(np.array_equal(a,b) for a,b in [(x,x2),(mean,m2),(scale,s2)])
                raw,stats=forward(model,x,p);meta=save(cfg,o,raw,mean,scale,x,stats)
                if a.mode=='dev' and o==720:
                    again,_=forward(model,x2,p);assert np.array_equal(raw,again);checks.append(dict(config=cfg['name'],future_mutation_max_error=float(abs(raw-again).max()),step289_max_error=float(abs(raw[:,-1]-again[:,-1]).max())))
                print('FORECAST',cfg['name'],o,stats['inference_seconds'],stats['peak_bytes'],flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
        if a.mode=='dev':
            model=model_load(size,'cuda')
            for cfg in selected:
                x,_,_=inputs(data.values,720,cfg);again,_=forward(model,x,p);old=np.load(raw_path(cfg,720),allow_pickle=False);assert np.array_equal(old,again)
                next(r for r in checks if r['config']==cfg['name']).update(reload_max_error=float(abs(old-again).max()),reload_step289_max_error=float(abs(old[:,-1]-again[:,-1]).max()))
            del model;gc.collect();torch.cuda.empty_cache()
    if a.mode=='dev':
        write(ROOT/'runs/model_verification.json',dict(passed=True,checks=checks,source_registration_sha256=c.sha(ROOT/'source_registration.json'),protocol_sha256=c.sha(ROOT/'protocol.json')))
        write(ROOT/'environment_runtime.json',dict(python=sys.version,versions={n:metadata.version(n) for n in ['torch','numpy','scipy','transformers','huggingface-hub','tokenizers']},cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),models=env,dtype='float32',shared_environment_modified=False))
    print('DONE',a.mode,flush=True)
if __name__=='__main__':main()
