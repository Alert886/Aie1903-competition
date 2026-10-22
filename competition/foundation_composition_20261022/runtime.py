"""Only the two registered share-input experts; DEV inference, no fitting."""
import os,sys,time,argparse,gc,importlib.metadata as metadata
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
sys.dont_write_bytecode=True
import numpy as np
import composition as r

def model_load():
    from toto2 import Toto2Model
    return Toto2Model.from_pretrained(r.P/'foundation_toto_20261018/checkpoint',local_files_only=True,token=False).to('cuda').eval()

def forward(model,x):
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    target=torch.as_tensor(x[None],device='cuda')
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
        out=model.forecast(dict(target=target,target_mask=torch.ones_like(target,dtype=torch.bool),
            series_ids=torch.zeros(target.shape[:2],dtype=torch.long,device='cuda')),
            horizon=r.H,decode_block_size=None,has_missing_values=False)
        out=out.float().cpu().numpy()
    torch.cuda.synchronize();assert out.shape==(9,1,217,r.H) and np.isfinite(out).all()
    return np.ascontiguousarray(out[:,0]),dict(seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())

def run():
    protocol=r.guard(checkpoint=True);assert r.read(r.ROOT/'runs/cpu_checks.json')['passed']
    import torch
    assert metadata.version('toto-2')=='2.0.0'
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);np.random.seed(42);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    start=time.monotonic();model=model_load();torch.cuda.synchronize()
    r.write(r.ROOT/'environment_dev.json',dict(python=sys.version,versions={k:metadata.version(k) for k in ['torch','numpy','toto-2']},
        gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,model_load_seconds=time.monotonic()-start,
        parameters=sum(p.numel() for p in model.parameters()),SDPA='MATH',TF32=False,seed=42,deterministic=True))
    values=r.ev.Data().values;checks=[]
    for method in r.MAIN:
        for origin in r.DEV:
            x,info=r.inputs(values,origin,method)
            poisoned=values.copy();poisoned[origin:]=1e12
            xx,ii=r.inputs(poisoned,origin,method);xt,it=r.inputs(values[:origin],origin,method)
            assert np.array_equal(x,xx) and np.array_equal(x,xt) and info==ii==it
            native,stats=forward(model,x)
            path=r.native_path(method,origin);assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);np.save(path,native)
            r.write(path.with_suffix('.json'),dict(**info,**stats,sha256=r.sha(path),native_shape=list(native.shape),
                source_registration_sha256=r.sha(r.ROOT/'source_registration.json'),protocol_sha256=r.sha(r.ROOT/'protocol.json')))
            if origin==r.DEV[0]:
                again,_=forward(model,xx);np.testing.assert_array_equal(native,again)
                checks.append(dict(method=method,origin=origin,repeat_max_error=0.,future_poison_max_error=0.,prefix_truncation_exact=True))
            print('COMPOSITION_NATIVE',method,origin,stats,flush=True)
    del model;gc.collect();torch.cuda.empty_cache();model=model_load()
    for method in r.MAIN:
        x,_=r.inputs(values,r.DEV[0],method);again,_=forward(model,x)
        np.testing.assert_array_equal(again,np.load(r.native_path(method,r.DEV[0]),allow_pickle=False))
    del model;gc.collect();torch.cuda.empty_cache()
    r.write(r.ROOT/'runs/model_verification_dev.json',dict(passed=True,checks=checks,reload_max_error=0.,
        native_count=6,source_registration_sha256=r.sha(r.ROOT/'source_registration.json'),CONF_not_read=True))
    print('COMPOSITION_DEV_DONE_GPU_RELEASED',flush=True)

if __name__=='__main__':run()
