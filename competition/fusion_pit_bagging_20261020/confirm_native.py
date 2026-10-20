"""Only released CONF/final native cache completion; no accuracy evaluation."""
import os,sys,gc,time,hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
sys.dont_write_bytecode=True
import numpy as np
import bag_core as b
from confirm import release

def main():
    rel,_=release();data=b.ev.Data();protocol=b.read(b.ROOT/'protocol.json');assert data.fingerprint==protocol['data']
    origins=sorted(set(b.CONF+[1728])|{m for o in b.CONF+[1728] for m in b.base.memory_origins(o)})
    existing=[o for o in origins if (b.base.OLD/'runs/native'/f'{o}.npy').exists()]
    for o in existing:b.base.native(o)
    needed=[o for o in origins if o not in existing]
    cp=b.P/'foundation_toto_20261018/checkpoint'
    for name,digest in b.read(b.base.OLD/'protocol.json')['checkpoint']['files'].items():assert b.sha(cp/name)==digest
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from toto2 import Toto2Model
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    model=Toto2Model.from_pretrained(cp,local_files_only=True,token=False).to('cuda').eval()
    def inputs(v,o):return np.ascontiguousarray(v[o-256:o].T,dtype=np.float32)
    def forward(x):
        t=torch.as_tensor(x[None],device='cuda');torch.cuda.synchronize();start=time.monotonic()
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
            z=model.forecast(dict(target=t,target_mask=torch.ones_like(t,dtype=torch.bool),
                series_ids=torch.zeros(t.shape[:2],dtype=torch.long,device='cuda')),horizon=289,
                decode_block_size=None,has_missing_values=False).float().cpu().numpy()[:,0]
        torch.cuda.synchronize();assert z.shape==(9,217,289) and np.isfinite(z).all()
        return np.ascontiguousarray(z),time.monotonic()-start
    checked=[needed[0],1439]
    for o in needed:
        x=inputs(data.values,o);poison=data.values.copy();poison[o:]=1e12
        np.testing.assert_array_equal(x,inputs(poison,o));np.testing.assert_array_equal(x,inputs(data.values[:o],o))
        z,seconds=forward(x);path=b.ROOT/'runs/future_native'/f'{o}.npy';path.parent.mkdir(parents=True,exist_ok=True)
        assert not path.exists();np.save(path,z)
        b.write(path.with_suffix('.json'),dict(origin=o,context=256,horizon=289,shape=list(z.shape),
            sha256=b.sha(path),input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),seconds=seconds,
            protocol_sha256=b.sha(b.ROOT/'protocol.json'),native_source_sha256=b.sha(__file__),release=rel))
        if o in checked:
            again,_=forward(inputs(poison,o));np.testing.assert_array_equal(z,again)
        print('BAG_NATIVE',o,seconds,flush=True)
    del model;gc.collect();torch.cuda.empty_cache()
    model=Toto2Model.from_pretrained(cp,local_files_only=True,token=False).to('cuda').eval()
    for o in checked:
        z,_=forward(inputs(data.values,o));np.testing.assert_array_equal(z,np.load(b.ROOT/'runs/future_native'/f'{o}.npy',allow_pickle=False))
    del model;gc.collect();torch.cuda.empty_cache()
    b.write(b.ROOT/'runs/future_native_verification.json',dict(passed=True,new_origins=needed,reused_origins=existing,
        checked=checked,repeat_future_poison_max_abs=0.,reload_max_abs=0.,prefix_inputs_exact=True,no_accuracy_scores=True,
        native_source_sha256=b.sha(__file__),release=rel,torch=torch.__version__,gpu=torch.cuda.get_device_name()))
    print('BAG_NATIVE_DONE',len(needed),flush=True)

if __name__=='__main__':main()
