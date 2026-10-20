"""Pinned Toto1B at the original clock; deterministic raw causal MA histories."""
import os,sys,time,argparse,gc,importlib.metadata as metadata
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
sys.dont_write_bytecode=True
import numpy as np
import smoothclock as t
def forward(model,x):
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    target=torch.as_tensor(x[None],device='cuda')
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
        p=model.forecast(dict(target=target,target_mask=torch.ones_like(target,dtype=torch.bool),
            series_ids=torch.zeros(target.shape[:2],dtype=torch.long,device='cuda')),
            horizon=289,decode_block_size=None,has_missing_values=False)
        p=p.float().cpu().numpy()
    torch.cuda.synchronize()
    assert p.shape==(9,1,217,289) and np.isfinite(p).all()
    return np.ascontiguousarray(p[:,0]),dict(inference_seconds=time.monotonic()-start,
        peak_bytes=torch.cuda.max_memory_allocated())
def load():
    from toto2 import Toto2Model
    return Toto2Model.from_pretrained(t.P/'foundation_toto_20261018/checkpoint',
        local_files_only=True,token=False).to('cuda').eval()
def save(origin,cfg,native,index,stats):
    nativepath=t.ROOT/'runs/native'/cfg['name']/f'{origin}.npy'
    path=t.ROOT/'runs/forecasts'/cfg['name']/f'{origin}.npy';q=t.point(native)
    for p,a in [(nativepath,native),(path,q)]:
        assert not p.exists();p.parent.mkdir(parents=True,exist_ok=True);np.save(p,a)
    t.write(path.with_suffix('.json'),dict(config=cfg,**index,**stats,sha256=t.c.sha(path),shape=list(q.shape),
        native_path=nativepath.relative_to(t.P).as_posix(),native_sha256=t.c.sha(nativepath),
        native_shape=list(native.shape),native_quantiles=[.1,.2,.3,.4,.5,.6,.7,.8,.9],median_index=4,
        protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json')))
def run(stage):
    t.guard(checkpoint=True);assert t.read(t.ROOT/'runs/cpu_verification.json')['passed']
    assert not (t.ROOT/f'runs/model_verification_{stage}.json').exists()
    cfgs=t.configs();origins=t.c.DEV
    if stage=='confirmation':
        frozen=t.release();wanted={r['structure'] for r in frozen['selected']}
        cfgs=[cfg for cfg in cfgs if cfg['name'] in wanted];origins=t.c.CONF+[1728]
    import torch
    assert metadata.version('toto-2')=='2.0.0'
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);np.random.seed(42);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    start=time.monotonic();model=load();torch.cuda.synchronize()
    t.write(t.ROOT/f'environment_{stage}.json',dict(python=sys.version,
        versions={n:metadata.version(n) for n in ['torch','toto-2','numpy','pandas','scipy']},
        gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
        parameters=sum(p.numel() for p in model.parameters()),load_seconds=time.monotonic()-start,
        deterministic_algorithms=True,SDPA='MATH',TF32=False,seed=42,
        CUBLAS_WORKSPACE_CONFIG=os.environ['CUBLAS_WORKSPACE_CONFIG'],host='10.27.126.1:31706',
        protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json')))
    data=t.c.Data();checks=[]
    if stage=='dev':
        x,index=t.inputs(data.values,1728,cfgs[0]);a,stats=forward(model,x)
        t.write(t.ROOT/'runs/memory_preflight.json',dict(**index,**stats,passed=True,scored=False,
            forecasts_saved=False,labels_read=False,shape=list(a.shape)))
        del a;print('SMOOTH_PREFLIGHT',stats,flush=True)
    for cfg in cfgs:
        for o in origins:
            x,index=t.inputs(data.values,o,cfg)
            alt=data.values.copy();alt[o:]=1e12
            xx,ii=t.inputs(alt,o,cfg);short,si=t.inputs(data.values[:o].copy(),o,cfg)
            assert np.array_equal(x,xx) and np.array_equal(x,short) and index==ii==si
            native,stats=forward(model,x);save(o,cfg,native,index,stats)
            if o==origins[0]:
                rep,_=forward(model,x);mut,_=forward(model,xx);trunc,_=forward(model,short)
                assert np.array_equal(native,rep) and np.array_equal(native,mut) and np.array_equal(native,trunc)
                checks.append(dict(config=cfg['name'],origin=o,repeat_max_error=0.,future_mutation_max_error=0.,
                    prefix_truncation_max_error=0.,input_sha256=index['input_sha256']))
            print('SMOOTH_FORECAST',cfg['name'],o,stats,flush=True)
    del model;gc.collect();torch.cuda.empty_cache();model=load()
    for cfg in cfgs:
        o=origins[0];x,_=t.inputs(data.values,o,cfg);again,_=forward(model,x)
        np.testing.assert_array_equal(again,np.load(t.ROOT/'runs/native'/cfg['name']/f'{o}.npy',allow_pickle=False))
    del model;gc.collect();torch.cuda.empty_cache()
    t.write(t.ROOT/f'runs/model_verification_{stage}.json',dict(passed=True,checks=checks,
        reload_configs=[cfg['name'] for cfg in cfgs],reload_max_error=0.,
        protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json')))
    print('SMOOTH_DONE',stage,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['dev','confirmation']);run(p.parse_args().stage)
