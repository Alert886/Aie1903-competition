"""Same pinned Toto1B, same256 context, same289 horizon for query and memory."""
import os,sys,time,gc,importlib.metadata as md
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
sys.dont_write_bytecode=True
import numpy as np
import race_core as r
def main():
    protocol,reg=r.guard();assert r.read(r.ROOT/'cpu_verification.json')['passed']
    cp=r.P/'foundation_toto_20261018/checkpoint'
    for name,digest in protocol['checkpoint']['files'].items():assert r.sha(cp/name)==digest
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from toto2 import Toto2Model
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);np.random.seed(42);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    assert md.version('toto-2')=='2.0.0'
    start=time.monotonic();model=Toto2Model.from_pretrained(cp,local_files_only=True,token=False).to('cuda').eval()
    def forward(x):
        t=torch.as_tensor(x[None],device='cuda');torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();beg=time.monotonic()
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
            z=model.forecast(dict(target=t,target_mask=torch.ones_like(t,dtype=torch.bool),
                series_ids=torch.zeros(t.shape[:2],dtype=torch.long,device='cuda')),
                horizon=r.H,decode_block_size=None,has_missing_values=False).float().cpu().numpy()[:,0]
        torch.cuda.synchronize();assert z.shape==(9,217,r.H) and np.isfinite(z).all()
        return np.ascontiguousarray(z),dict(seconds=time.monotonic()-beg,peak_bytes=torch.cuda.max_memory_allocated())
    r.write(r.ROOT/'environment_dev.json',dict(python=sys.version,executable=sys.executable,
        versions={n:md.version(n) for n in ['torch','numpy','scipy','pandas','toto-2']},cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),parameters=sum(v.numel() for v in model.parameters()),
        load_seconds=time.monotonic()-start,SDPA='MATH',dtype='float32',TF32=False,seed=42,
        source_registration_sha256=r.sha(r.ROOT/'source_registration.json')))
    data=r.ev.Data();checks=[];origins=r.needed(r.DEV)
    for o in origins:
        x=r.inputs(data.values,o);poison=data.values.copy();poison[o:]=1e12
        xx=r.inputs(poison,o);short=r.inputs(data.values[:o],o)
        assert np.array_equal(x,xx) and np.array_equal(x,short)
        native,stats=forward(x)
        p=r.ROOT/'runs/native'/f'{o}.npy';p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists();np.save(p,native)
        r.write(p.with_suffix('.json'),dict(origin=o,context=256,horizon=289,input_sha256=__import__('hashlib').sha256(x.tobytes()).hexdigest(),
            sha256=r.sha(p),shape=list(native.shape),**stats,protocol_sha256=r.sha(r.ROOT/'protocol.json'),
            source_registration_sha256=r.sha(r.ROOT/'source_registration.json'),future_input_invariant=True))
        if o in [origins[0],r.DEV[0]]:
            rep,_=forward(xx);trunc,_=forward(short)
            assert np.array_equal(native,rep) and np.array_equal(native,trunc)
            checks.append(dict(origin=o,repeat_future_poison_max_abs=0.,truncated_prefix_max_abs=0.))
        print('RACE_NATIVE',o,stats,flush=True)
    del model;gc.collect();torch.cuda.empty_cache()
    model=Toto2Model.from_pretrained(cp,local_files_only=True,token=False).to('cuda').eval()
    for o in [origins[0],r.DEV[0]]:
        again,_=forward(r.inputs(data.values,o));np.testing.assert_array_equal(again,np.load(r.ROOT/'runs/native'/f'{o}.npy',allow_pickle=False))
    del model;gc.collect();torch.cuda.empty_cache()
    r.write(r.ROOT/'runs/native_verification.json',dict(passed=True,origins=origins,checks=checks,
        reload_max_abs=0.,CONF_query_experts_generated=False,memory_only_origins=[o for o in origins if o not in r.DEV],source_registration_sha256=r.sha(r.ROOT/'source_registration.json')))
    print('RACE_NATIVE_COMPLETE',len(origins),flush=True)
if __name__=='__main__':main()
