"""Frozen Toto in invertible coordinates; serial deterministic FP32 inference."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['HF_HUB_OFFLINE']='1'
import sys,time,gc,inspect,hashlib
import importlib.metadata as md
sys.dont_write_bytecode=True
import numpy as np
import common as c

def main():
    spec=c.guard()
    assert c.read(c.ROOT/'cpu_checks.json')['passed']
    cp=c.P/'foundation_toto_20261018/checkpoint'
    for n,h in spec['checkpoint']['files'].items():assert c.sha(cp/n)==h
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from toto2 import Toto2Model
    assert md.version('toto-2')=='2.0.0'
    assert c.sha(inspect.getfile(Toto2Model))==spec['model_source_sha256']
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    start=time.monotonic()
    model=Toto2Model.from_pretrained(cp,local_files_only=True,token=False).to('cuda').eval()
    c.write(c.ROOT/'environment_gpu.json',dict(python=sys.version,versions={n:md.version(n) for n in ['torch','numpy','toto-2','scipy','pandas']},gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,load_seconds=time.monotonic()-start))
    def forward(x):
        t=torch.as_tensor(x[None],device='cuda')
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();begin=time.monotonic()
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
            a=model.forecast(dict(target=t,target_mask=torch.ones_like(t,dtype=torch.bool),series_ids=torch.zeros((1,217),device='cuda',dtype=torch.long)),horizon=289,decode_block_size=None,has_missing_values=False).float().cpu().numpy()[:,0]
        torch.cuda.synchronize()
        assert a.shape==(9,217,289) and np.isfinite(a).all()
        return np.ascontiguousarray(a),dict(seconds=time.monotonic()-begin,peak_bytes=torch.cuda.max_memory_allocated())
    checks=[]
    data=c.ev.Data()
    for o in c.DEV:
        for m in c.METHODS:
            sp=c.ROOT/f'runs/transforms/{m}/{o}.npz'
            with np.load(sp,allow_pickle=False) as s:x=s['x']
            a,stats=forward(x)
            path=c.ROOT/f'runs/native/{m}/{o}.npy';path.parent.mkdir(parents=True,exist_ok=True)
            assert not path.exists();np.save(path,a)
            c.write(path.with_suffix('.json'),dict(origin=o,method=m,sha256=c.sha(path),transform_sha256=c.sha(sp),input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),source_registration_sha256=c.sha(c.ROOT/'source_registration.json'),**stats))
            if o==c.DEV[0]:
                poison=data.values.copy();poison[o:]=1e15
                # Recompute on this platform; compare it to the persisted CPU input with explicit tolerance.
                xp,_=c.transform(poison,o,m);xf,_=c.transform(data.values[:o],o,m)
                np.testing.assert_array_equal(xp,xf)
                # LAPACK differences may change PCA near-degenerate axes: saved basis is the deployment contract.
                with np.load(sp,allow_pickle=False) as s:
                    for values in [poison,data.values[:o]]:
                        safe=np.ascontiguousarray((((values[o-576:o]-s['mean'])/s['scale'])@s['basis']).T,dtype=np.float32)
                        np.testing.assert_allclose(safe,x,rtol=2e-5,atol=2e-6)
                b,_=forward(x);np.testing.assert_array_equal(a,b)
                checks.append(dict(method=m,repeated_forward_equal=True,future_prefix_transforms_equal=True))
            print('COORDINATE_NATIVE',o,m,stats,flush=True)
    del model;gc.collect();torch.cuda.empty_cache()
    model=Toto2Model.from_pretrained(cp,local_files_only=True,token=False).to('cuda').eval()
    for m in c.METHODS:
        with np.load(c.ROOT/f'runs/transforms/{m}/{c.DEV[0]}.npz',allow_pickle=False) as s:x=s['x']
        b,_=forward(x)
        np.testing.assert_array_equal(b,np.load(c.ROOT/f'runs/native/{m}/{c.DEV[0]}.npy',allow_pickle=False))
    c.write(c.ROOT/'runs/native_verification.json',dict(passed=True,checks=checks,reload_max_abs=0,CONF_read=False))
    print('COORDINATE_GPU_RELEASED',flush=True)

if __name__=='__main__':main()
