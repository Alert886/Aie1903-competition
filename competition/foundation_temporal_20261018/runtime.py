"""Pinned zero-shot Toto at registered temporal resolutions; serial CUDA only."""
import os, sys, time, argparse, gc, importlib.metadata as metadata
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
sys.dont_write_bytecode=True
import numpy as np
import temporal as t

def forward(model,x,horizon):
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    target=torch.as_tensor(x[None],device='cuda')
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
        p=model.forecast(dict(target=target,target_mask=torch.ones_like(target,dtype=torch.bool),
            series_ids=torch.zeros(target.shape[:2],dtype=torch.long,device='cuda')),
            horizon=horizon,decode_block_size=None,has_missing_values=False)
        p=p.float().cpu().numpy()
    torch.cuda.synchronize()
    assert p.shape==(9,1,217,horizon) and np.isfinite(p).all()
    return np.ascontiguousarray(p[:,0]),dict(inference_seconds=time.monotonic()-start,
        peak_bytes=torch.cuda.max_memory_allocated())

def model_load():
    import torch
    from toto2 import Toto2Model
    checkpoint=t.P/'foundation_toto_20261018/checkpoint'
    return Toto2Model.from_pretrained(checkpoint,local_files_only=True,token=False).to('cuda').eval()

def save(origin,config,native,point,index,stats):
    pointpath=t.ROOT/'runs/forecasts'/config['name']/f'{origin}.npy'
    nativepath=t.ROOT/'runs/native'/config['name']/f'{origin}.npy'
    for path,a in [(pointpath,point),(nativepath,native)]:
        assert not path.exists(),str(path);path.parent.mkdir(parents=True,exist_ok=True);np.save(path,a)
    t.write(pointpath.with_suffix('.json'),dict(config=config,
        shape=list(point.shape),sha256=t.c.sha(pointpath),native_path=nativepath.relative_to(t.P).as_posix(),
        native_sha256=t.c.sha(nativepath),native_shape=list(native.shape),native_quantiles=[.1,.2,.3,.4,.5,.6,.7,.8,.9],
        median_index=4,**index,**stats,prefix_mutation=True,
        protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json')))

def run(stage):
    protocol,reg=t.guard(checkpoint=True)
    assert t.read(t.ROOT/'runs/cpu_verification.json')['passed']
    assert not (t.ROOT/f'runs/model_verification_{stage}.json').exists()
    cfgs=t.configs();origins=t.c.DEV
    if stage=='confirmation':
        frozen=t.release();wanted={r['structure'] for r in frozen['selected']}
        cfgs=[cfg for cfg in cfgs if cfg['name'] in wanted];origins=t.c.CONF+[1728]
    import torch
    assert metadata.version('toto-2')=='2.0.0'
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);np.random.seed(42);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    start=time.monotonic();model=model_load();torch.cuda.synchronize()
    env=dict(python=sys.version,versions={n:metadata.version(n) for n in ['torch','toto-2','numpy','pandas','scipy']},
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in model.parameters()),
        load_seconds=time.monotonic()-start,deterministic_algorithms=True,SDPA='MATH',TF32=False,
        CUBLAS_WORKSPACE_CONFIG=os.environ['CUBLAS_WORKSPACE_CONFIG'],host='10.27.126.1:31706',
        protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json'))
    t.write(t.ROOT/f'environment_{stage}.json',env)
    data=t.c.Data();checks=[]
    if stage=='dev':
        # Largest input memory check before any scoredDEV inference. No prediction retained or scored.
        cfg=next(v for v in t.configs() if v['name']=='raw_fullprefix_control')
        x,scale,index=t.inputs(data.values,1728,cfg)
        native,stats=forward(model,x,index['coarse_horizon'])
        t.write(t.ROOT/'runs/memory_preflight.json',dict(**index,**stats,output_shape=list(native.shape),
            passed=True,scored=False,forecasts_saved=False,labels_read=False,
            protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json')))
        del native
        print('TEMPORAL_PREFLIGHT',stats,flush=True)
    for cfg in cfgs:
        for origin in origins:
            x,scale,index=t.inputs(data.values,origin,cfg)
            altered=data.values.copy();altered[origin:]=1e12
            xx,ss,ii=t.inputs(altered,origin,cfg)
            assert np.array_equal(x,xx) and np.array_equal(scale,ss) and index==ii
            native,stats=forward(model,x,index['coarse_horizon'])
            point=t.restore_median(native,scale,cfg)
            save(origin,cfg,native,point,index,stats)
            if origin==origins[0]:
                second,_=forward(model,xx,index['coarse_horizon'])
                assert np.array_equal(native,second)
                assert np.array_equal(point,t.restore_median(second,ss,cfg))
                checks.append(dict(config=cfg['name'],origin=origin,prefix_mutation_max_error=0.,repeat_max_error=0.,
                    input_sha256=index['input_sha256']))
            print('TEMPORAL_FORECAST',cfg['name'],origin,stats,flush=True)
    del model;gc.collect();torch.cuda.empty_cache()
    if cfgs:
        model=model_load()
        for cfg in cfgs:
            origin=origins[0];x,scale,index=t.inputs(data.values,origin,cfg)
            again,_=forward(model,x,index['coarse_horizon'])
            np.testing.assert_array_equal(again,np.load(t.ROOT/'runs/native'/cfg['name']/f'{origin}.npy',allow_pickle=False))
        del model;gc.collect();torch.cuda.empty_cache()
    t.write(t.ROOT/f'runs/model_verification_{stage}.json',dict(passed=True,checks=checks,
        reload_configs=[cfg['name'] for cfg in cfgs],reload_max_error=0.,
        protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json')))
    print('TEMPORAL_DONE',stage,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['dev','confirmation']);args=p.parse_args();run(args.stage)
